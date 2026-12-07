# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for WUSH FP4 MoE: the grouped FP4 ops, `WushConfig` routing, expert
loading with transform de-duplication, TP / EP equivalence and backends.
"""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.nn import functional as F

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.quantization.test_wush import (
    _FORMAT_NAMES,
    _FORMATS,
    _make_checkpoint,
    _RankGroup,
    _ref_block_transform,
    _ref_quant_codes,
    _ref_quant_dequant,
    _unpack,
)
from tests.single_rank_group import override_parallel_groups
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import wush_moe_experts
from vllm.model_executor.layers.quantization.utils import wush_moe_triton_ops as ops
from vllm.model_executor.layers.quantization.utils.wush_triton_ops import (
    unswizzle_fp4_scales_torch,
    wush_dequantize_fp4_torch,
)
from vllm.model_executor.layers.quantization.wush import (
    WushConfig,
    WushLinearMethod,
)
from vllm.model_executor.layers.quantization.wush_moe import (
    WushFusedMoEMethod,
    _pack,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skip_global_cleanup

_ACT_DTYPES = [torch.bfloat16, torch.float16]
_is_cuda = current_platform.is_cuda()
_is_blackwell = _is_cuda and current_platform.has_device_capability(100)
requires_cuda = pytest.mark.skipif(not _is_cuda, reason="needs a CUDA GPU")
requires_triton = pytest.mark.skipif(
    not (_is_cuda and HAS_TRITON), reason="needs a CUDA GPU with Triton"
)
requires_blackwell = pytest.mark.skipif(
    not _is_blackwell, reason="needs compute capability >= 100"
)
_DEVICE = "cuda" if _is_cuda else "cpu"
_PREFIX = "model.layers.0.ffn.experts"
_SHARDS = (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj"))


@pytest.fixture(autouse=True)
def _current_vllm_config(default_vllm_config):
    """Real layers resolve their quant method against a VllmConfig."""


@pytest.fixture(autouse=True)
def _moe_workspace(workspace_init):
    """The modular MoE kernel allocates its workspaces via the workspace manager."""


def _randn(shape, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=gen) * 0.25).to(dtype)


def _scales(shape, scale_dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    return (0.5 + 1.5 * torch.rand(shape, generator=gen)).to(scale_dtype)


def _offsets(counts):
    """`(expert_offsets, blockscale_offsets)` of the per-expert row counts."""
    expert, block = [0], [0]
    for count in counts:
        expert.append(expert[-1] + count)
        block.append(block[-1] + round_up(count, 128))
    return torch.tensor(expert, dtype=torch.int32), torch.tensor(
        block, dtype=torch.int32
    )


def _bytes(t):
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


@contextmanager
def _garbage_scratch():
    """Fresh CUDA tensors start as all-ones bits (0xFF bytes, NaN floats), so
    any scratch byte a kernel leaves unwritten shows up in the output instead
    of passing by luck."""
    empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        t = empty(*args, **kwargs)
        if t.is_cuda:
            if t.is_floating_point():
                t.fill_(float("nan"))
            else:
                t.fill_(-1)
        return t

    with mock.patch.object(torch, "empty", poisoned_empty):
        yield


def _to_device(*tensors):
    return tuple(t.to(_DEVICE) for t in tensors)


def _assert_quantized(actual, desired, rows):
    """Codes and the first `rows` swizzled scale rows agree byte for byte."""
    q, s = (t.cpu() for t in actual)
    q_ref, s_ref = (t.cpu() for t in desired)
    assert q.shape == q_ref.shape and s.dtype == s_ref.dtype
    assert torch.equal(q, q_ref)
    assert torch.equal(_bytes(s[:rows]), _bytes(s_ref[:rows]))
    assert not _bytes(s[rows:]).any()


def _dequantized(q, s, start, end, sf, group, global_scale):
    scales = unswizzle_fp4_scales_torch(
        s[sf : sf + 128], end - start, q.size(1) * 2 // group
    )
    return wush_dequantize_fp4_torch(q[start:end], scales, global_scale, torch.float32)


# --------------------------------------------------------------- grouped ops


@pytest.mark.parametrize("blocks", [4, 16])
@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize(
    ("fmt", "scale_u8"), [("mxfp4", False), ("mxfp4", True), ("nvfp4", False)]
)
def test_moe_gather_fp4_and_swizzle(fmt, scale_u8, drop, blocks):
    """Gathered codes and swizzled scales match the torch reference exactly.

    `blocks == 16` spans several 64-byte code chunks, so the scale columns of
    the later chunks land past the first four swizzled columns.
    """
    f = _FORMATS[fmt]
    m, k, counts = 37, blocks * f["group_size"], [5, 0, 20]
    packed = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8)
    scales = _scales((m, k // f["group_size"]), f["scale_dtype"], 0)
    a_map = torch.randperm(m, generator=torch.Generator().manual_seed(1))[
        : sum(counts)
    ].to(torch.int32)
    if drop:
        a_map[-3:] = -1
    expert_offsets, blockscale_offsets = _offsets(counts)
    if scale_u8:
        scales = scales.view(torch.uint8)
    packed, scales, a_map, expert_offsets, blockscale_offsets = _to_device(
        packed, scales, a_map, expert_offsets, blockscale_offsets
    )

    with _garbage_scratch():
        got = ops.wush_moe_gather_fp4_and_swizzle(
            packed,
            scales,
            a_map,
            expert_offsets,
            blockscale_offsets,
            f["group_size"],
            fmt == "mxfp4",
        )
    ref = ops.wush_moe_gather_fp4_and_swizzle_torch(
        packed, scales, a_map, expert_offsets, blockscale_offsets
    )

    assert got[1].dtype == (torch.uint8 if scale_u8 else f["scale_dtype"])
    _assert_quantized(got, ref, int(blockscale_offsets[-1]))
    assert got[1].shape == (
        ops.compute_max_sf_rows(a_map.numel(), 3),
        round_up(k // f["group_size"], 4),
    )


# Per-expert row counts of `test_grouped_transform_quantize_all_forms`.
_FORM_COUNTS = [0, 9, 0, 23, 1]

# name -> (K // G, transform builder taking `(group, k, num_experts)`)
_TRANSFORM_FORMS = {
    "none": (16, lambda g, k, e: None),
    "2d": (16, lambda g, k, e: _randn((g, g), torch.bfloat16, 2)),
    "blocks": (16, lambda g, k, e: _randn((k // g, g, g), torch.bfloat16, 2)),
    # `(E, G, G)` is unambiguous while `E != K // G`.
    "per_expert": (16, lambda g, k, e: _randn((e, g, g), torch.bfloat16, 2)),
    "per_expert_blocks": (
        16,
        lambda g, k, e: _randn((e, k // g, g, g), torch.bfloat16, 2),
    ),
    # `E == K // G`: the 4-D `(E, 1, G, G)` form is per expert.
    "per_expert_single_block": (
        len(_FORM_COUNTS),
        lambda g, k, e: _randn((e, 1, g, g), torch.bfloat16, 2),
    ),
    # ... while the 3-D `(K // G, G, G)` shape is the expert-shared form.
    "ambiguous_blocks": (
        len(_FORM_COUNTS),
        lambda g, k, e: _randn((k // g, g, g), torch.bfloat16, 2),
    ),
}


@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("form", sorted(_TRANSFORM_FORMS))
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_grouped_transform_quantize_all_forms(fmt, form, dtype):
    """Every transform form routes each expert to its own block matrices."""
    f = _FORMATS[fmt]
    blocks, build = _TRANSFORM_FORMS[form]
    k = blocks * f["group_size"]
    counts = _FORM_COUNTS
    e = len(counts)
    x = _randn((sum(counts) + 5, k), dtype, 1).to(_DEVICE)
    transform = build(f["group_size"], k, e)
    transform = None if transform is None else transform.to(dtype).to(_DEVICE)
    ss = torch.linspace(3.0, 5.0, e).to(_DEVICE)
    gs = torch.linspace(0.2, 0.4, e).to(_DEVICE)
    expert_offsets, blockscale_offsets = _to_device(*_offsets(counts))

    got = ops.wush_grouped_transform_quantize_fp4(
        x,
        transform,
        expert_offsets,
        blockscale_offsets,
        f["group_size"],
        fmt == "mxfp4",
        ss,
        gs,
    )
    ref = ops.wush_grouped_transform_quantize_fp4_torch(
        x,
        transform,
        expert_offsets,
        blockscale_offsets,
        f["group_size"],
        fmt == "mxfp4",
        ss,
        gs,
    )
    _assert_quantized(got, ref, int(blockscale_offsets[-1]))

    for expert in range(e):
        start, end = int(expert_offsets[expert]), int(expert_offsets[expert + 1])
        if start == end:
            continue
        per_expert = (
            transform is not None
            and transform.ndim >= 3
            and (
                transform.ndim == 4
                or transform.size(0) == e
                and form != "ambiguous_blocks"
            )
        )
        if form in ("none", "2d", "blocks", "ambiguous_blocks"):
            per_expert = False
        t_e = None
        if transform is not None:
            t_e = transform[expert] if per_expert else transform
            if t_e.ndim == 3 and t_e.size(0) == 1:
                t_e = t_e[0]
        # The reference helpers of `test_wush.py` only run on CPU.
        expected = _ref_quant_dequant(
            _ref_block_transform(x[start:end].cpu(), t_e.cpu())
            if t_e is not None
            else x[start:end].cpu(),
            f["group_size"],
            f["scale_dtype"],
            float(ss[expert]),
            float(gs[expert]),
        )
        torch.testing.assert_close(
            _dequantized(
                got[0],
                got[1],
                start,
                end,
                int(blockscale_offsets[expert]),
                f["group_size"],
                float(gs[expert]),
            ).cpu(),
            expected,
            rtol=1e-5,
            atol=1e-5,
        )


# MXFP4 folds the per-expert epilogue gain `alpha1` into the quantize; NVFP4
# applies it in the CUTLASS epilogue and always passes `None`.
_ALPHA_CASES = [
    pytest.param("mxfp4", "scalar", id="mxfp4-scalar"),
    pytest.param("mxfp4", "vector", id="mxfp4-vector"),
    pytest.param("mxfp4", None, id="mxfp4-none"),
    pytest.param("nvfp4", None, id="nvfp4-none"),
]


@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize(("fmt", "alpha"), _ALPHA_CASES)
def test_moe_silu_mul_transform_quantize(fmt, alpha, dtype):
    """`alpha1` scales gate and up before the fused SiLU * mul."""
    f = _FORMATS[fmt]
    k = 4 * f["group_size"]
    counts = [9, 0, 21]
    e = len(counts)
    c1 = _randn((sum(counts), 2 * k), dtype, 3).to(_DEVICE)
    transform = _randn(
        (k // f["group_size"], f["group_size"], f["group_size"]), dtype, 2
    ).to(_DEVICE)
    ss = torch.linspace(3.0, 5.0, e).to(_DEVICE)
    gs = torch.linspace(0.2, 0.4, e).to(_DEVICE)
    alpha1 = None
    if alpha == "scalar":
        alpha1 = torch.tensor(1 / 9).to(_DEVICE)
    elif alpha == "vector":
        alpha1 = torch.full((e,), 1 / 9).to(_DEVICE)
    expert_offsets, blockscale_offsets = _to_device(*_offsets(counts))

    got = ops.wush_moe_silu_mul_transform_quantize_fp4(
        c1,
        transform,
        expert_offsets,
        blockscale_offsets,
        f["group_size"],
        fmt == "mxfp4",
        ss,
        gs,
        alpha1,
    )
    ref = ops.wush_moe_silu_mul_transform_quantize_fp4_torch(
        c1,
        transform,
        expert_offsets,
        blockscale_offsets,
        f["group_size"],
        fmt == "mxfp4",
        ss,
        gs,
        alpha1,
    )
    _assert_quantized(got, ref, int(blockscale_offsets[-1]))

    manual = torch.zeros_like(c1[:, :k])
    for expert in range(e):
        start, end = int(expert_offsets[expert]), int(expert_offsets[expert + 1])
        if start == end:
            continue
        gate, up = c1[start:end, :k], c1[start:end, k:]
        if alpha1 is not None:
            a1 = alpha1 if alpha1.numel() == 1 else alpha1[expert]
            gate = gate.float() * a1
            up = (up.float() * a1).to(dtype)
        # SiLU * mul is computed in fp32 and rounded to `dtype`, as in the kernel.
        manual[start:end] = F.silu(gate.float()).to(dtype) * up
    manual_ref = ops.wush_grouped_transform_quantize_fp4(
        manual,
        transform,
        expert_offsets,
        blockscale_offsets,
        f["group_size"],
        fmt == "mxfp4",
        ss,
        gs,
    )
    _assert_quantized(got, manual_ref, int(blockscale_offsets[-1]))


@pytest.mark.parametrize("with_alpha", [False, True])
@pytest.mark.parametrize("scale_u8", [False, True])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_grouped_fp4_gemm_emulation(fmt, scale_u8, with_alpha):
    """The emulated GEMM equals per-expert dequantize + fp32 matmul."""
    f = _FORMATS[fmt]
    k, n = 4 * f["group_size"], 64
    counts = [7, 0, 18]
    e = len(counts)
    a = torch.randint(0, 256, (sum(counts), k // 2), dtype=torch.uint8)
    b = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8)
    cols = round_up(k // f["group_size"], 4)
    a_s = _scales((ops.compute_max_sf_rows(a.size(0), e), cols), f["scale_dtype"], 4)
    b_s = _scales((e, 128, cols), f["scale_dtype"], 5)
    alphas = _randn((e,), torch.float32, 6) + 1.0 if with_alpha else None
    expert_offsets, blockscale_offsets = _offsets(counts)

    def deq(codes, scales):
        return (
            _unpack(codes).unflatten(-1, (-1, f["group_size"]))
            * scales.float()[..., None]
        ).flatten(start_dim=-2)

    # The reference is computed on CPU: `_unpack` only runs there.
    expected = torch.zeros(sum(counts), n)
    for expert in range(e):
        start, end = int(expert_offsets[expert]), int(expert_offsets[expert + 1])
        if start == end:
            continue
        act = deq(
            a[start:end],
            unswizzle_fp4_scales_torch(
                a_s[int(blockscale_offsets[expert]) :][:128],
                end - start,
                k // f["group_size"],
            ),
        )
        weight = deq(
            b[expert], unswizzle_fp4_scales_torch(b_s[expert], n, k // f["group_size"])
        )
        y = act @ weight.t()
        expected[start:end] = y if alphas is None else y * alphas[expert]

    if scale_u8:
        a_s, b_s = a_s.view(torch.uint8), b_s.view(torch.uint8)
    a, b, a_s, b_s, expert_offsets, blockscale_offsets = _to_device(
        a, b, a_s, b_s, expert_offsets, blockscale_offsets
    )
    out = ops.wush_grouped_fp4_gemm_emulation(
        a,
        b,
        a_s,
        b_s,
        expert_offsets,
        blockscale_offsets,
        fmt == "mxfp4",
        torch.float32,
        None if alphas is None else alphas.to(_DEVICE),
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------- routing


def test_wush_config_moe_routing():
    config = WushConfig()
    layer = _build_layer(config, _moe_config(4, 128, 128, torch.bfloat16))
    assert isinstance(config.get_quant_method(layer, _PREFIX), WushFusedMoEMethod)
    assert isinstance(layer.quant_method, WushFusedMoEMethod)
    for prefix in ("ffn.gate", "ffn.router", "ffn.shared_expert_gate"):
        assert isinstance(
            config.get_quant_method(SimpleNamespace(), f"model.layers.0.{prefix}"),
            UnquantizedLinearMethod,
        )
    with (
        override_parallel_groups(_RankGroup(0, 1)),
        set_default_torch_dtype(torch.bfloat16),
    ):
        gate = GateLinear(128, 4, params_dtype=torch.bfloat16, quant_config=config)
        shared = LinearBase(
            128, 128, quant_config=config, prefix="model.layers.0.shared_expert"
        )
    assert isinstance(
        config.get_quant_method(gate, "model.layers.0.ffn.gate"),
        UnquantizedLinearMethod,
    )
    assert isinstance(gate.quant_method, UnquantizedLinearMethod)
    assert isinstance(
        config.get_quant_method(shared, "model.layers.0.shared_expert"),
        WushLinearMethod,
    )
    assert isinstance(shared.quant_method, WushLinearMethod)

    ignored = WushConfig(ignored_layers=[_PREFIX])
    skipped = _build_layer(ignored, _moe_config(4, 128, 128, torch.bfloat16))
    assert isinstance(
        ignored.get_quant_method(skipped, _PREFIX), UnquantizedFusedMoEMethod
    )
    assert isinstance(skipped.quant_method, UnquantizedFusedMoEMethod)


# --------------------------------------------------------- transform packing

_PACK_GROUP = 32
_PACK_BLOCKS = 4


def _t3d(seed):
    return _randn((_PACK_BLOCKS, _PACK_GROUP, _PACK_GROUP), torch.float32, seed)


def _t2d(seed):
    return _randn((_PACK_GROUP, _PACK_GROUP), torch.float32, seed)


def test_pack_missing_experts_get_identity_blocks_even_if_shared():
    warm = _t3d(1)
    packed = _pack([None, warm, None], shared=True)
    eye = torch.eye(_PACK_GROUP)
    assert packed.shape == (3, _PACK_BLOCKS, _PACK_GROUP, _PACK_GROUP)
    torch.testing.assert_close(packed[0], eye.expand_as(packed[0]))
    torch.testing.assert_close(packed[1], warm)
    torch.testing.assert_close(packed[2], eye.expand_as(packed[2]))


def test_pack_missing_experts_with_shared_matrix_transform_get_identity():
    warm = _t2d(2)
    packed = _pack([warm, None], shared=True)
    assert packed.shape == (2, 1, _PACK_GROUP, _PACK_GROUP)
    torch.testing.assert_close(packed[0, 0], warm)
    torch.testing.assert_close(packed[1, 0], torch.eye(_PACK_GROUP))


def test_pack_mixed_block_and_matrix_transforms_broadcast_matrices():
    block, matrix = _t3d(3), _t2d(4)
    packed = _pack([matrix, block, matrix], shared=False)
    assert packed.shape == (3, _PACK_BLOCKS, _PACK_GROUP, _PACK_GROUP)
    torch.testing.assert_close(packed[0], matrix.expand_as(packed[0]))
    torch.testing.assert_close(packed[1], block)
    torch.testing.assert_close(packed[2], matrix.expand_as(packed[2]))


@pytest.mark.parametrize("shared", [False, True])
def test_pack_all_missing_returns_none(shared):
    assert _pack([None, None, None], shared) is None


# ------------------------------------------------- checkpoint and reference

# E2M1 codes with scales in `[0.5, 2)` have an rms of about 3.9: this global
# scale gives Kaiming-like weights, so the expert inputs and outputs are of
# order one and `atol = 2e-2` is a few percent of a typical output.
_W_GLOBAL_SCALE = 1 / 16


def _make_experts(fmt, hidden, inter, dtype, t1_form="shared"):
    """Random per-expert `w1` / `w3` / `w2` checkpoints in HF layout."""
    f = _FORMATS[fmt]
    experts = []
    for e in range(4):
        expert = {}
        for name, rows, cols in (
            ("w1", inter, hidden),
            ("w3", inter, hidden),
            ("w2", hidden, inter),
        ):
            ckpt = _make_checkpoint(
                fmt,
                rows,
                dtype,
                k=cols,
                transform=None,
                seed=10 * e + len(expert),
                weight_global_scale=_W_GLOBAL_SCALE,
            )
            # `x` is only pre-quantized once for all experts when they share
            # the w13 transform and the activation scales.
            ckpt["activation_global_scale"] = (
                f["global_scale"]
                if t1_form == "shared" and name != "w2"
                else f["global_scale"] * (1.0 + 0.05 * e)
            )
            ckpt["activation_scale_scale"] = f["scale_scale"]
            expert[name] = ckpt
        expert["w2"]["transform"] = _randn(
            (inter // f["group_size"], f["group_size"], f["group_size"]), dtype, e
        )
        blocks = hidden // f["group_size"]
        if t1_form == "shared":
            t1 = _randn((blocks, f["group_size"], f["group_size"]), dtype, 100)
        elif t1_form == "per_expert":
            t1 = _randn((blocks, f["group_size"], f["group_size"]), dtype, 100 + e)
        else:  # per-expert 2-D matrices, ambiguous with the shared form
            t1 = _randn((f["group_size"], f["group_size"]), dtype, 100 + e)
        expert["w1"]["transform"] = t1.clone()
        expert["w3"]["transform"] = t1.clone()
        if t1_form == "split":
            expert["w3"]["transform"] = _randn(
                (blocks, f["group_size"], f["group_size"]), dtype, 200 + e
            )
            expert["w3"]["activation_global_scale"] = f["global_scale"] * (
                1.1 + 0.03 * e
            )
        experts.append(expert)
    return experts


def _quant_raw(x, ckpt, fmt):
    """Quantized activation as `code * scale`, the operand the GEMM gets.

    The activation global scale is applied after the GEMM, so leaving it out
    keeps the operand (and with it the fp32 reference matmul) exact.
    """
    transform = ckpt["transform"]
    if transform is not None:
        x = _ref_block_transform(x, transform)
    code, scale = _ref_quant_codes(
        x,
        _FORMATS[fmt]["group_size"],
        _FORMATS[fmt]["scale_dtype"],
        ckpt["activation_scale_scale"],
        ckpt["activation_global_scale"],
    )
    return (code * scale).flatten(start_dim=-2)


def _weights(ckpt, fmt):
    """Quantized weight rows as `code * scale_quant`, exact in fp32."""
    group = _FORMATS[fmt]["group_size"]
    w = _unpack(ckpt["e2m1"]).unflatten(-1, (-1, group))
    return (w * ckpt["scale_quant"].float()[..., None]).flatten(start_dim=-2)


def _alpha(ckpt):
    """The fp32 gain `activation_global_scale * weight_global_scale`."""
    scale = torch.tensor(ckpt["activation_global_scale"], dtype=torch.float32)
    return float(scale * ckpt["weight_global_scale"])


def _gemm(a, w, alpha, dtype):
    """`(alpha * (a @ w.T))` rounded to `dtype`, as a GEMM epilogue."""
    return ((a @ w.t()) * alpha).to(dtype)


def _expert_forward(x, expert, fmt, fold_alpha):
    """One expert forward with the kernels' data flow, in fp32.

    GEMM outputs and the activation are rounded to `x.dtype`, as the kernels
    do. The NVFP4 GEMM epilogue applies `alpha`. The MXFP4 GEMMs have no
    epilogue: `alpha1` scales gate and up before the activation when
    `fold_alpha`, and the bf16 GEMM outputs in place otherwise; the w2 alpha
    is left to the routing weights.

    Returns:
        `(c3, alpha2)`: the GEMM2 rows in `x.dtype` and the gain to fold
        into the routing weight (`1` for NVFP4).

    """
    dtype, is_mx = x.dtype, fmt == "mxfp4"
    a1_w1, a1_w3 = _quant_raw(x, expert["w1"], fmt), _quant_raw(x, expert["w3"], fmt)
    alpha1_w1, alpha1_w3 = _alpha(expert["w1"]), _alpha(expert["w3"])
    gate = _gemm(a1_w1, _weights(expert["w1"], fmt), 1.0 if is_mx else alpha1_w1, dtype)
    up = _gemm(a1_w3, _weights(expert["w3"], fmt), 1.0 if is_mx else alpha1_w3, dtype)
    if is_mx:
        if fold_alpha:
            gate = gate.float() * alpha1_w1
            up = (up.float() * alpha1_w3).to(dtype)
        else:
            gate = gate * torch.tensor(alpha1_w1, dtype=dtype)
            up = up * torch.tensor(alpha1_w3, dtype=dtype)
    act = F.silu(gate.float()).to(dtype) * up
    alpha2 = _alpha(expert["w2"])
    c3 = _gemm(
        _quant_raw(act, expert["w2"], fmt),
        _weights(expert["w2"], fmt),
        1.0 if is_mx else alpha2,
        dtype,
    )
    return c3, alpha2 if is_mx else 1.0


def _reference(experts, x, topk_ids, topk_weights, fmt, fold_alpha=True):
    """The MoE output: `_expert_forward` per route, weighted and summed in fp32.

    Args:
        experts: Per-expert checkpoints of `_make_experts`.
        x: `(M, hidden)` input.
        topk_ids: `(M, topk)` expert id per route.
        topk_weights: `(M, topk)` routing weights.
        fmt: `"mxfp4"` or `"nvfp4"`.
        fold_alpha: the layer folds `alpha1` into the SiLU * mul kernel;
            `False` when w1 and w3 have different alphas (a split layer).

    Returns:
        `(M, hidden)` output in `x.dtype`.

    """
    out = torch.zeros(x.size(0), x.size(1), dtype=torch.float32)
    for m in range(x.size(0)):
        for k in range(topk_ids.size(1)):
            expert = int(topk_ids[m, k])
            if expert < 0:
                continue
            c3, alpha2 = _expert_forward(x[m : m + 1], experts[expert], fmt, fold_alpha)
            out[m] += c3[0].float() * (topk_weights[m, k] * alpha2)
    return out.to(x.dtype)


def _moe_config(num_experts, hidden, inter, dtype, tp=1, tp_rank=0, ep=1, ep_rank=0):
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(),
        tp_size=tp,
        tp_rank=tp_rank,
        ep_size=ep,
        ep_rank=ep_rank,
        use_ep=ep > 1,
    )
    cfg = replace(
        make_dummy_moe_config(
            num_experts=num_experts,
            num_local_experts=num_experts // ep,
            experts_per_token=2,
            hidden_dim=hidden,
            intermediate_size=inter,
            in_dtype=dtype,
        ),
        moe_parallel_config=parallel,
    )
    cfg.intermediate_size_per_partition = inter // tp
    cfg.intermediate_size_per_partition_unpadded = inter // tp
    return cfg


def _build_layer(config, cfg, load=None):
    """A `RoutedExperts` layer; `load(layer)` fills its expert weights."""
    ep, ep_rank = cfg.moe_parallel_config.ep_size, cfg.moe_parallel_config.ep_rank
    per_rank = cfg.num_experts // ep
    expert_map = None
    if ep > 1:
        # `ExpertMapManager` keeps the map on the device.
        expert_map = torch.full(
            (cfg.num_experts,), -1, dtype=torch.int32, device=_DEVICE
        )
        expert_map[ep_rank * per_rank : (ep_rank + 1) * per_rank] = torch.arange(
            per_rank, device=_DEVICE
        )
    manager = SimpleNamespace(
        local_num_experts=per_rank,
        placement_strategy="linear",
        expert_map=expert_map,
        routing_tables=None,
        expert_mask=None,
        map_global_to_local=lambda i: i if expert_map is None else int(expert_map[i]),
    )
    parallel = cfg.moe_parallel_config
    with (
        override_parallel_groups(_RankGroup(parallel.tp_rank, parallel.tp_size)),
        torch.device(_DEVICE),
        set_default_torch_dtype(cfg.in_dtype),
    ):
        layer = RoutedExperts(
            _PREFIX, cfg.in_dtype, cfg, config, expert_map_manager=manager
        )
    if load is not None:
        load(layer)
        layer.quant_method.process_weights_after_loading(layer)
    return layer


_SCALARS = ("weight_global_scale", "activation_global_scale", "activation_scale_scale")


def _load_hf(layer, experts):
    """Load `experts.{e}.{gate,up,down}_proj.*` one expert at a time."""
    for e, expert in enumerate(experts):
        for name, proj in _SHARDS:
            for tensor, value in expert[name].items():
                # A `None` tensor is omitted from the checkpoint.
                if value is None:
                    continue
                param = getattr(layer, f"w{'13' if name != 'w2' else '2'}_{tensor}")
                if tensor in _SCALARS:
                    value = torch.tensor([value], dtype=torch.float32)
                param.weight_loader(
                    param, value.to(_DEVICE), f"experts.{e}.{proj}.{tensor}", name, e
                )


def _load_fused(layer, experts):
    """Load `experts.w13_*` / `experts.w2_*` tensors indexed by expert."""
    for name in ("w13", "w2"):
        for tensor in ("e2m1", "scale_quant", "transform", *_SCALARS):
            first = "w1" if name == "w13" else "w2"
            if tensor in _SCALARS:
                # `(E, 2)` holds the w1 and w3 value of every expert.
                values = (
                    [[ex[s][tensor] for s in ("w1", "w3")] for ex in experts]
                    if name == "w13"
                    else [ex["w2"][tensor] for ex in experts]
                )
                value = torch.tensor(values, dtype=torch.float32)
            else:
                values = [ex[first][tensor] for ex in experts]
                if tensor in ("e2m1", "scale_quant") and name == "w13":
                    values = [
                        torch.cat([ex["w1"][tensor], ex["w3"][tensor]])
                        for ex in experts
                    ]
                value = torch.stack(values)
            param = getattr(layer, f"{name}_{tensor}")
            param.weight_loader(
                param, value.to(_DEVICE), f"experts.{name}_{tensor}", name, -1
            )


def _routing(m, e, seed=0):
    topk_ids = torch.randint(
        0, e, (m, 2), generator=torch.Generator().manual_seed(seed)
    )
    topk_ids = topk_ids.to(torch.int32)
    topk_w = torch.softmax(_randn((m, 2), torch.float32, seed + 1) * 4, dim=-1)
    return topk_ids, topk_w


_LOAD_CASES = [
    *[
        (fmt, form, fused)
        for fmt in _FORMAT_NAMES
        for form in ("shared", "per_expert", "split")
        for fused in (False, True)
        if not (form == "split" and fused)
    ],
    *((fmt, "per_expert_2d", False) for fmt in _FORMAT_NAMES),
]


def _load_cases():
    return [
        pytest.param(fmt, form, fused, id=f"{fmt}-{form}-fused{fused}")
        for fmt, form, fused in _LOAD_CASES
    ]


@pytest.mark.parametrize(("fmt", "t1_form", "fused"), _load_cases())
def test_wush_moe_load_and_forward(fmt, t1_form, fused):
    hidden, inter, m = 128, 128, 7
    experts = _make_experts(fmt, hidden, inter, torch.bfloat16, t1_form)
    cfg = _moe_config(4, hidden, inter, torch.bfloat16)
    layer = _build_layer(
        WushConfig(),
        cfg,
        load=lambda mod: (_load_hf if not fused else _load_fused)(mod, experts),
    )
    assert layer.wush_format == fmt
    assert layer.wush_w13_shared_t == (t1_form == "shared")
    assert layer.wush_w13_split_shards == (t1_form == "split")
    group = _FORMATS[fmt]["group_size"]
    if t1_form == "shared":
        assert layer.w13_transform.shape == (hidden // group, group, group)
    elif t1_form == "per_expert_2d":
        assert layer.w13_transform.shape == (4, 1, group, group)
    else:
        # One `(G, G)` or `(K // G, G, G)` matrix set per expert.
        assert layer.w13_transform.shape[0] == 4
        assert layer.w13_transform.shape[-2:] == (group, group)

    x = _randn((m, hidden), torch.bfloat16, 7).to(_DEVICE)
    topk_ids, topk_w = _routing(m, 4, seed=3)
    topk_ids, topk_w = topk_ids.to(_DEVICE), topk_w.to(_DEVICE)
    topk_ids = torch.tensor(
        [[0, 1], [1, 3], [0, 3], [3, 0], [1, 0], [0, 1], [3, 1]],
        dtype=torch.int32,
        device=_DEVICE,
    )
    out = layer.quant_method.apply(layer, x, topk_w, topk_ids)
    assert out.shape == (x.size(0), hidden)
    # The GEMMs are exact in fp32 and the reference rounds where the kernels
    # do, so the outputs agree up to fp32 round-off inside `silu`.
    torch.testing.assert_close(
        out.cpu(),
        _reference(
            experts,
            x.cpu(),
            topk_ids.cpu(),
            topk_w.cpu(),
            fmt,
            fold_alpha=t1_form != "split",
        ),
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_wush_moe_load_cold_expert_gets_identity_transform(fmt):
    """An expert whose checkpoint omits the w13 transform runs with identity."""
    hidden, inter, m, cold = 128, 128, 7, 0
    experts = _make_experts(fmt, hidden, inter, torch.bfloat16, "per_expert")
    experts[cold]["w1"]["transform"] = None
    experts[cold]["w3"]["transform"] = None
    cfg = _moe_config(4, hidden, inter, torch.bfloat16)
    layer = _build_layer(WushConfig(), cfg, load=lambda mod: _load_hf(mod, experts))
    assert not layer.wush_w13_shared_t
    group = _FORMATS[fmt]["group_size"]
    blocks = hidden // group
    eye = torch.eye(group, dtype=layer.wush_params_dtype)
    assert layer.w13_transform.shape == (4, blocks, group, group)
    assert layer.w13_transform.dtype == layer.wush_params_dtype
    assert layer.w13_transform.is_cuda
    torch.testing.assert_close(
        layer.w13_transform[cold].cpu(),
        eye.expand(blocks, group, group),
        rtol=0,
        atol=0,
    )
    for warm in range(1, 4):
        torch.testing.assert_close(
            layer.w13_transform[warm].cpu().to(torch.bfloat16),
            experts[warm]["w1"]["transform"],
        )

    x = _randn((m, hidden), torch.bfloat16, 7).to(_DEVICE)
    topk_ids = torch.tensor(
        [[0, 1], [1, 3], [0, 3], [3, 0], [1, 0], [0, 1], [3, 1]],
        dtype=torch.int32,
        device=_DEVICE,
    )
    topk_w = _routing(m, 4, seed=3)[1].to(_DEVICE)
    out = layer.quant_method.apply(layer, x, topk_w, topk_ids)
    torch.testing.assert_close(
        out.cpu(),
        _reference(experts, x.cpu(), topk_ids.cpu(), topk_w.cpu(), fmt),
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
@requires_blackwell
def test_wush_moe_layer_wide_hidden(fmt):
    """The native backend matches the reference when hidden spans several
    code chunks (256) and the token counts fill only part of each expert's
    128-row scale block, as in a real decode batch."""
    hidden, inter, m = 256, 128, 37
    experts = _make_experts(fmt, hidden, inter, torch.bfloat16)
    cfg = _moe_config(4, hidden, inter, torch.bfloat16)
    layer = _build_layer(WushConfig(), cfg, lambda mod: _load_hf(mod, experts))
    assert layer.wush_backend != "emulation"
    x = _randn((m, hidden), torch.bfloat16, 7).to(_DEVICE)
    topk_ids, topk_w = _routing(m, 4, seed=3)
    topk_ids, topk_w = topk_ids.to(_DEVICE), topk_w.to(_DEVICE)

    with _garbage_scratch():
        out = layer.quant_method.apply(layer, x, topk_w, topk_ids)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(
        out.cpu(),
        _reference(experts, x.cpu(), topk_ids.cpu(), topk_w.cpu(), fmt),
        rtol=2e-2,
        atol=2e-2,
    )


# ------------------------------------------------------- TP and EP splitting


# `(hidden, I)`: `I=384` pads by one or two groups; `I=1408` is
# DeepSeek-V2-Lite, where `I_tp = 704` gives `2 * I_pad = 1408 / 1536 < hidden`
# so the GEMM1 workspace is wider than `c1`.
_TP_SHARD_SIZES = [(128, 384), (2048, 1408)]


@pytest.mark.parametrize(("hidden", "inter"), _TP_SHARD_SIZES)
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_wush_moe_tp_sharding(fmt, tp, hidden, inter):
    """`I_tp` is not 128-aligned; the rank outputs sum to `TP=1`."""
    m = 6
    experts = _make_experts(fmt, hidden, inter, torch.bfloat16)
    x = _randn((m, hidden), torch.bfloat16, 11).to(_DEVICE)
    topk_ids, topk_w = _routing(m, 4, seed=12)
    topk_w = topk_w.to(_DEVICE)
    topk_ids = torch.tensor(
        [[0, 1], [1, 2], [0, 3], [3, 0], [2, 0], [0, 1]], dtype=torch.int32
    ).to(_DEVICE)

    def run(cfg):
        layer = _build_layer(WushConfig(), cfg, lambda mod: _load_hf(mod, experts))
        return layer.quant_method.apply(layer, x, topk_w, topk_ids).float().cpu()

    full = run(_moe_config(4, hidden, inter, torch.bfloat16))
    assert inter // tp % 128 != 0
    if hidden == 2048:
        assert 2 * round_up(inter // tp, 128) < hidden
    total = torch.zeros_like(full)
    for rank in range(tp):
        cfg = _moe_config(4, hidden, inter, torch.bfloat16, tp=tp, tp_rank=rank)
        assert cfg.intermediate_size_per_partition == inter // tp
        part = run(cfg)
        assert torch.isfinite(part).all()
        total += part
    # Each rank rounds its GEMM2 output to bf16 before the routing weight
    # scales it, so the sum differs from `TP=1` by a few `2**-8` of the range.
    torch.testing.assert_close(
        total, full, rtol=2e-2, atol=tp * 2**-7 * full.abs().max()
    )


# Every rank's experts are hit / only expert 0 and 1 are hit.
_EP_MIXED = [[0, 1], [2, 3], [0, 2], [1, 3], [3, 0], [2, 1], [0, 3], [1, 2]]
_EP_FIRST_RANK_ONLY = [[0, 1], [1, 0]] * 4


@pytest.mark.parametrize("ep", [2, 4])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_wush_moe_ep_routing(fmt, ep):
    """Each rank computes only its local experts; ranks sum to the full output."""
    hidden, inter, m, num_experts = 128, 128, 8, 4
    experts = _make_experts(fmt, hidden, inter, torch.bfloat16)
    x = _randn((m, hidden), torch.bfloat16, 13).to(_DEVICE)
    topk_w = _routing(m, num_experts, seed=14)[1].to(_DEVICE)

    def run(cfg, topk_ids):
        layer = _build_layer(WushConfig(), cfg, lambda mod: _load_hf(mod, experts))
        return layer.quant_method.apply(layer, x, topk_w, topk_ids).float().cpu()

    local = num_experts // ep
    for routes in (_EP_MIXED, _EP_FIRST_RANK_ONLY):
        topk_ids = torch.tensor(routes, dtype=torch.int32, device=_DEVICE)
        full = run(_moe_config(num_experts, hidden, inter, torch.bfloat16), topk_ids)
        total = torch.zeros_like(full)
        for rank in range(ep):
            cfg = _moe_config(
                num_experts, hidden, inter, torch.bfloat16, ep=ep, ep_rank=rank
            )
            assert cfg.num_local_experts == local
            part = run(cfg, topk_ids)
            owned = range(rank * local, (rank + 1) * local)
            if set(owned).isdisjoint(sum(routes, [])):
                assert not part.any()
            total += part
        torch.testing.assert_close(total, full, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
@requires_blackwell
def test_wush_moe_blackwell_backend_parity(fmt):
    """The native grouped-GEMM backend matches the emulation backend."""
    hidden, inter, m = 128, 128, 9
    experts = _make_experts(fmt, hidden, inter, torch.bfloat16)
    x = _randn((m, hidden), torch.bfloat16, 15).to(_DEVICE)
    topk_ids, topk_w = _routing(m, 4, seed=16)
    topk_ids, topk_w = topk_ids.to(_DEVICE), topk_w.to(_DEVICE)

    outputs, backends = [], []
    for backend in ("auto", "emulation"):
        cfg = _moe_config(4, hidden, inter, torch.bfloat16)
        config = WushConfig(backend=backend)
        layer = _build_layer(config, cfg, lambda mod: _load_hf(mod, experts))
        backends.append(layer.wush_backend)
        outputs.append(
            layer.quant_method.apply(layer, x, topk_w, topk_ids).float().cpu()
        )
    assert backends[1] == "emulation" and backends[0] != backends[1]
    torch.testing.assert_close(outputs[0], outputs[1], rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
@requires_triton
def test_wush_moe_cuda_graph_and_compile(fmt):
    """Graph capture / replay and `torch.compile` keep the MoE numerics."""
    f = _FORMATS[fmt]
    is_mx = fmt == "mxfp4"
    group = f["group_size"]
    hidden, inter = 128, 128
    experts = _make_experts(fmt, hidden, inter, torch.bfloat16)
    cfg = _moe_config(4, hidden, inter, torch.bfloat16)
    layer = _build_layer(WushConfig(), cfg, lambda mod: _load_hf(mod, experts))

    # CUDA graph: one capture per token count, three replays each.
    for m in (5, 9):
        x = torch.zeros((m, hidden), dtype=torch.bfloat16, device=_DEVICE)
        topk_w = torch.zeros((m, 2), dtype=torch.float32, device=_DEVICE)
        topk_ids = torch.zeros((m, 2), dtype=torch.int32, device=_DEVICE)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer.quant_method.apply(layer, x, topk_w, topk_ids)
        for seed in (20, 21, 22):
            ids, weights = _routing(m, 4, seed=seed)
            x.copy_(_randn((m, hidden), torch.bfloat16, seed))
            topk_ids.copy_(ids)
            topk_w.copy_(weights)
            graph.replay()
            replayed = captured.clone()
            eager = layer.quant_method.apply(layer, x, topk_w, topk_ids)
            torch.testing.assert_close(replayed, eager, rtol=0, atol=0)

    # torch.compile(fullgraph, dynamic) over the grouped custom ops.
    torch._dynamo.reset()
    gather = torch.compile(
        ops.wush_moe_gather_fp4_and_swizzle, fullgraph=True, dynamic=True
    )
    silu_mul = torch.compile(
        ops.wush_moe_silu_mul_transform_quantize_fp4, fullgraph=True, dynamic=True
    )
    k = 4 * group
    counts = [9, 0, 21]
    e = len(counts)
    expert_offsets, blockscale_offsets = _offsets(counts)
    expert_offsets = expert_offsets.to(_DEVICE)
    blockscale_offsets = blockscale_offsets.to(_DEVICE)
    transform = _randn((k // group, group, group), torch.bfloat16, 2).to(_DEVICE)
    ss = torch.linspace(3.0, 5.0, e).to(_DEVICE)
    gs = torch.linspace(0.2, 0.4, e).to(_DEVICE)
    alpha1 = torch.full((e,), 1 / 9, device=_DEVICE) if is_mx else None
    for m in (30, 37):
        packed = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8).to(_DEVICE)
        scales = _scales((m, k // group), f["scale_dtype"], 0).to(_DEVICE)
        a_map = torch.arange(m, dtype=torch.int32, device=_DEVICE)[-sum(counts) :]
        got = gather(
            packed, scales, a_map, expert_offsets, blockscale_offsets, group, is_mx
        )
        ref = ops.wush_moe_gather_fp4_and_swizzle_torch(
            packed, scales, a_map, expert_offsets, blockscale_offsets
        )
        _assert_quantized(got, ref, int(blockscale_offsets[-1]))

        c1 = _randn((sum(counts), 2 * k), torch.bfloat16, m).to(_DEVICE)
        got = silu_mul(
            c1,
            transform,
            expert_offsets,
            blockscale_offsets,
            group,
            is_mx,
            ss,
            gs,
            alpha1,
        )
        ref = ops.wush_moe_silu_mul_transform_quantize_fp4_torch(
            c1,
            transform,
            expert_offsets,
            blockscale_offsets,
            group,
            is_mx,
            ss,
            gs,
            alpha1,
        )
        _assert_quantized(got, ref, int(blockscale_offsets[-1]))


# ------------------------------------------------- per-expert alpha scaling

# Row counts with empty experts at either end and in the middle.
_SCALE_COUNTS = {
    "empty-middle": [5, 0, 3],
    "empty-edges": [0, 6, 0, 2, 0],
    "empty-leading": [0, 0, 8],
}


def _scale_fn(half: bool):
    return (
        wush_moe_experts._scale_by_expert_half
        if half
        else wush_moe_experts._scale_by_expert
    )


def _ref_scale_by_expert(c1, counts, trailing, alphas, half):
    """The host-syncing loop the scaling replaced: routed rows get their
    expert's alpha, rows past the last expert are left untouched."""
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        if start != end:
            gains = alphas if half else alphas[:1]
            for shard, alpha in enumerate(gains):
                alpha = alpha[expert].cpu().to(c1.dtype)
                cols = slice(shard * 6, (shard + 1) * 6) if half else slice(None)
                c1[start:end, cols] *= alpha
        start = end
    assert start == sum(counts) and start + trailing == c1.size(0)


def _alphas(counts, half):
    return tuple(
        torch.linspace(lo, hi, len(counts)).to(_DEVICE)
        for lo, hi in ((0.3, 2.7), (1.1, 0.4))[: 2 if half else 1]
    )


@pytest.mark.parametrize("trailing", [0, 3], ids=["full", "trailing-unrouted"])
@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("half", [False, True], ids=["whole", "half"])
@pytest.mark.parametrize("counts", list(_SCALE_COUNTS.values()), ids=_SCALE_COUNTS)
def test_scale_by_expert_matches_reference_loop(counts, half, dtype, trailing):
    """`_scale_by_expert{,_half}` match a per-expert loop with empty experts
    and unrouted trailing rows, and leave the trailing rows untouched."""
    alphas = _alphas(counts, half)
    expert_offsets, _ = _to_device(*_offsets(counts))
    got = _randn((sum(counts) + trailing, 12), dtype, 40).to(_DEVICE)
    ref = got.clone()
    _ref_scale_by_expert(ref, counts, trailing, alphas, half)

    _scale_fn(half)(got, expert_offsets, *alphas)

    torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize("half", [False, True], ids=["whole", "half"])
@requires_cuda
def test_scale_by_expert_cuda_graph(half):
    """Both scaling helpers capture without a host sync and replay correctly."""
    counts, trailing = [0, 6, 0, 4], 3
    alphas = _alphas(counts, half)
    expert_offsets, _ = _to_device(*_offsets(counts))
    c1 = torch.zeros((sum(counts) + trailing, 12), dtype=torch.bfloat16, device=_DEVICE)

    def run():
        _scale_fn(half)(c1, expert_offsets, *alphas)

    # Warm up on a side stream, as required before capture.
    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(3):
            run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run()
    except RuntimeError as err:
        pytest.fail(f"CUDA graph capture failed: {err}")
    torch.cuda.synchronize()

    for seed in (50, 51, 52):
        c1.copy_(_randn(c1.shape, c1.dtype, seed))
        graph.replay()
        replayed = c1.clone()
        c1.copy_(_randn(c1.shape, c1.dtype, seed))
        run()
        eager = c1.clone()
        c1.copy_(_randn(c1.shape, c1.dtype, seed))
        _ref_scale_by_expert(c1, counts, trailing, alphas, half)
        torch.testing.assert_close(replayed, c1, rtol=0, atol=0)
        torch.testing.assert_close(eager, c1, rtol=0, atol=0)


@pytest.mark.parametrize("ep", [1, 2])
@requires_cuda
def test_wush_moe_split_shards_mxfp4_cuda_graph(ep):
    """A split-shard MXFP4 MoE (`_scale_by_expert_half` on the GEMM1 output)
    captures into a CUDA graph and replays the eager output exactly.

    Experts 2 and 3 receive no tokens; with `ep=2` the second rank owns them,
    so every row of its `c1` is an unrouted trailing row.
    """
    hidden, inter, m = 128, 128, 5
    experts = _make_experts("mxfp4", hidden, inter, torch.bfloat16, "split")
    topk_ids = torch.tensor(
        [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]], dtype=torch.int32, device=_DEVICE
    )
    # seed -> rank sums of the replayed and eager outputs.
    sums = {seed: [None, None] for seed in (60, 61, 62)}
    for rank in range(ep):
        cfg = _moe_config(4, hidden, inter, torch.bfloat16, ep=ep, ep_rank=rank)
        layer = _build_layer(WushConfig(), cfg, lambda mod: _load_hf(mod, experts))
        assert layer.wush_format == "mxfp4" and layer.wush_w13_split_shards
        x = torch.zeros((m, hidden), dtype=torch.bfloat16, device=_DEVICE)
        topk_w = torch.zeros((m, 2), dtype=torch.float32, device=_DEVICE)

        def run(layer=layer, x=x, topk_w=topk_w):
            return layer.quant_method.apply(layer, x, topk_w, topk_ids)

        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(3):
                run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with mock.patch.object(
            wush_moe_experts,
            "_scale_by_expert_half",
            wraps=wush_moe_experts._scale_by_expert_half,
        ) as scale_half:
            try:
                with torch.cuda.graph(graph):
                    captured = run()
            except RuntimeError as err:
                pytest.fail(f"CUDA graph capture failed: {err}")
        # The graph must contain the sync-free scaling, not the fused alpha.
        assert scale_half.call_count == 1
        torch.cuda.synchronize()

        for seed, (replayed_sum, eager_sum) in sums.items():
            x.copy_(_randn((m, hidden), torch.bfloat16, seed))
            topk_w.copy_(_routing(m, 4, seed=seed)[1])
            graph.replay()
            replayed = captured.clone()
            eager = run()
            torch.testing.assert_close(replayed, eager, rtol=0, atol=0)
            if ep == 2 and rank == 1:
                assert not replayed.any()
            add = lambda total, out: (
                out.float().cpu() if total is None else total + out.float().cpu()
            )
            sums[seed] = [add(replayed_sum, replayed), add(eager_sum, eager)]

    for seed, (replayed_sum, eager_sum) in sums.items():
        torch.testing.assert_close(replayed_sum, eager_sum, rtol=0, atol=0)
        ids, weights = _routing(m, 4, seed=seed)
        torch.testing.assert_close(
            eager_sum,
            _reference(
                experts,
                _randn((m, hidden), torch.bfloat16, seed),
                topk_ids.cpu(),
                weights,
                "mxfp4",
                fold_alpha=False,
            ).float(),
            rtol=2e-2,
            atol=ep * 2e-2,
        )
