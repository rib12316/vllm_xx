# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for WUSH FP4 MoE: the grouped FP4 ops, `WushConfig` routing, expert
loading with transform de-duplication, TP / EP equivalence and backends.
"""

from dataclasses import replace
from types import SimpleNamespace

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
from vllm.model_executor.layers.quantization.utils import wush_moe_triton_ops as ops
from vllm.model_executor.layers.quantization.utils.wush_triton_ops import (
    unswizzle_fp4_scales_torch,
    wush_dequantize_fp4_torch,
)
from vllm.model_executor.layers.quantization.wush import (
    WushConfig,
    WushLinearMethod,
)
from vllm.model_executor.layers.quantization.wush_moe import WushFusedMoEMethod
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


def _assert_quantized(actual, desired, rows):
    """Codes and the first `rows` swizzled scale rows agree byte for byte."""
    q, s = actual
    q_ref, s_ref = desired
    assert q.shape == q_ref.shape and s.dtype == s_ref.dtype
    assert torch.equal(q, q_ref)
    assert torch.equal(_bytes(s[:rows]), _bytes(s_ref[:rows]))
    assert not _bytes(s[rows:]).any()


def _dequantized(q, s, start, end, sf, group):
    scales = unswizzle_fp4_scales_torch(
        s[sf : sf + 128], end - start, q.size(1) * 2 // group
    )
    return wush_dequantize_fp4_torch(q[start:end], scales, 1.0, torch.float32)


# --------------------------------------------------------------- grouped ops


@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize(
    ("fmt", "scale_u8"), [("mxfp4", False), ("mxfp4", True), ("nvfp4", False)]
)
def test_moe_gather_fp4_and_swizzle(fmt, scale_u8, drop):
    """Gathered codes and swizzled scales match the torch reference exactly."""
    f = _FORMATS[fmt]
    m, k, counts = 37, 4 * f["group_size"], [5, 0, 20]
    packed = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8)
    scales = _scales((m, k // f["group_size"]), f["scale_dtype"], 0)
    a_map = torch.randperm(m, generator=torch.Generator().manual_seed(1))[
        : sum(counts)
    ].to(torch.int32)
    if drop:
        a_map[-3:] = -1
    expert_offsets, blockscale_offsets = _offsets(counts)

    got = ops.wush_moe_gather_fp4_and_swizzle(
        packed,
        scales.view(torch.uint8) if scale_u8 else scales,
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
    _assert_quantized(got, ref, blockscale_offsets[-1])
    assert got[1].shape == (
        ops.compute_max_sf_rows(m, 3),
        round_up(k // f["group_size"], 4),
    )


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
        4,
        lambda g, k, e: _randn((e, 1, g, g), torch.bfloat16, 2),
    ),
    # ... while the 3-D `(K // G, G, G)` shape is the expert-shared form.
    "ambiguous_blocks": (4, lambda g, k, e: _randn((k // g, g, g), torch.bfloat16, 2)),
}


@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("form", sorted(_TRANSFORM_FORMS))
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_grouped_transform_quantize_all_forms(fmt, form, dtype):
    """Every transform form routes each expert to its own block matrices."""
    f = _FORMATS[fmt]
    blocks, build = _TRANSFORM_FORMS[form]
    k = blocks * f["group_size"]
    counts = [0, 9, 0, 23, 1]
    e = len(counts)
    x = _randn((sum(counts) + 5, k), dtype, 1).to(_DEVICE)
    transform = build(f["group_size"], k, e).to(dtype).to(_DEVICE)
    ss = torch.linspace(3.0, 5.0, e).to(_DEVICE)
    gs = torch.linspace(0.2, 0.4, e).to(_DEVICE)
    expert_offsets, blockscale_offsets = _offsets(counts)
    expert_offsets, blockscale_offsets = (
        expert_offsets.to(_DEVICE),
        blockscale_offsets.to(_DEVICE),
    )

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
            if t_e.ndim == 3:
                t_e = t_e[0]
        expected = _ref_quant_dequant(
            _ref_block_transform(x[start:end], t_e)
            if t_e is not None
            else x[start:end],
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
            ),
            expected,
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("alpha", ["scalar", "vector", None])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_moe_silu_mul_transform_quantize(fmt, alpha, dtype):
    """`alpha1` scales gate and up before the fused SiLU * mul."""
    f = _FORMATS[fmt]
    if (alpha is not None) != (fmt == "mxfp4"):
        pytest.skip("only MXFP4 applies an epilogue alpha")
    k = 4 * f["group_size"]
    counts = [9, 0, 21]
    e = len(counts)
    c1 = _randn((sum(counts), 2 * k), dtype, 3).to(_DEVICE)
    transform = _randn(
        (k // f["group_size"], f["group_size"], f["group_size"]), dtype, 2
    )
    transform = transform.to(_DEVICE)
    ss = torch.linspace(3.0, 5.0, e).to(_DEVICE)
    gs = torch.linspace(0.2, 0.4, e).to(_DEVICE)
    alpha1 = None
    if alpha == "scalar":
        alpha1 = torch.tensor(1 / 9).to(_DEVICE)
    elif alpha == "vector":
        alpha1 = torch.full((e,), 1 / 9).to(_DEVICE)
    expert_offsets, blockscale_offsets = _offsets(counts)
    expert_offsets, blockscale_offsets = (
        expert_offsets.to(_DEVICE),
        blockscale_offsets.to(_DEVICE),
    )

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
            gate = gate.float() * alpha1.reshape(-1)[expert]
            up = (up.float() * alpha1.reshape(-1)[expert]).to(dtype)
        manual[start:end] = F.silu(gate.to(dtype)) * up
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
    a = torch.randint(0, 256, (sum(counts), k // 2), dtype=torch.uint8).to(_DEVICE)
    b = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8).to(_DEVICE)
    cols = round_up(k // f["group_size"], 4)
    a_s = _scales((ops.compute_max_sf_rows(a.size(0), e), cols), f["scale_dtype"], 4)
    b_s = _scales((e, 128, cols), f["scale_dtype"], 5)
    a_s, b_s = a_s.to(_DEVICE), b_s.to(_DEVICE)
    alphas = _randn((e,), torch.float32, 6) + 1.0 if with_alpha else None
    if alphas is not None:
        alphas = alphas.to(_DEVICE)
    expert_offsets, blockscale_offsets = _offsets(counts)
    expert_offsets, blockscale_offsets = (
        expert_offsets.to(_DEVICE),
        blockscale_offsets.to(_DEVICE),
    )

    def deq(codes, scales, rows):
        return (
            _unpack(codes).unflatten(-1, (-1, f["group_size"]))
            * scales.float()[..., None]
        ).flatten(start_dim=-2)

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

    out = ops.wush_grouped_fp4_gemm_emulation(
        a,
        b,
        a_s.view(torch.uint8) if scale_u8 else a_s,
        b_s.view(torch.uint8) if scale_u8 else b_s,
        expert_offsets,
        blockscale_offsets,
        fmt == "mxfp4",
        torch.float32,
        alphas,
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------- routing


def test_wush_config_moe_routing():
    config = WushConfig()
    layer = _build_layer(config, _moe_config(4, 128, 128, torch.bfloat16))[0]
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
    skipped = _build_layer(ignored, _moe_config(4, 128, 128, torch.bfloat16))[0]
    assert isinstance(
        ignored.get_quant_method(skipped, _PREFIX), UnquantizedFusedMoEMethod
    )
    assert isinstance(skipped.quant_method, UnquantizedFusedMoEMethod)


# ------------------------------------------------- checkpoint and reference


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
                fmt, rows, dtype, k=cols, transform=None, seed=10 * e + len(expert)
            )
            ckpt["activation_global_scale"] = f["global_scale"] * (1.0 + 0.05 * e)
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


def _act_quant(x, ckpt, fmt):
    transform = ckpt["transform"]
    if transform is not None:
        x = _ref_block_transform(x, transform)
    return _ref_quant_dequant(
        x,
        _FORMATS[fmt]["group_size"],
        _FORMATS[fmt]["scale_dtype"],
        ckpt["activation_scale_scale"],
        ckpt["activation_global_scale"],
    )


def _linear(x, ckpt, fmt):
    group = _FORMATS[fmt]["group_size"]
    scale = ckpt["scale_quant"].float()[..., None]
    w = _unpack(ckpt["e2m1"]).unflatten(-1, (-1, group))
    w = (w * (scale * ckpt["weight_global_scale"])).flatten(start_dim=-2)
    return (x @ w.t()).to(x.dtype)


def _expert_forward(x, expert, fmt):
    """Dequantized SwiGLU expert forward in fp32."""
    gate = _linear(_act_quant(x, expert["w1"], fmt), expert["w1"], fmt)
    up = _linear(_act_quant(x, expert["w3"], fmt), expert["w3"], fmt)
    act = F.silu(gate.float()).to(x.dtype) * up
    return _linear(_act_quant(act, expert["w2"], fmt), expert["w2"], fmt).float()


def _reference(experts, x, topk_ids, topk_weights, fmt, local_of=None):
    out = torch.zeros(x.size(0), x.size(1))
    for m in range(x.size(0)):
        for k in range(topk_ids.size(1)):
            expert = int(topk_ids[m, k])
            if local_of is not None:
                expert = local_of(expert)
            if expert < 0:
                continue
            y = _expert_forward(x[m : m + 1], experts[expert], fmt)
            out[m] += y[0] * topk_weights[m, k]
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
        expert_map = torch.full((cfg.num_experts,), -1, dtype=torch.int32)
        expert_map[ep_rank * per_rank : (ep_rank + 1) * per_rank] = torch.arange(
            per_rank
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


def _load_hf(layer, experts):
    for e, expert in enumerate(experts):
        for name, proj in _SHARDS:
            for tensor, value in expert[name].items():
                param = getattr(layer, f"w{'13' if name != 'w2' else '2'}_{tensor}")
                param.weight_loader(
                    param, value.to(_DEVICE), f"experts.{e}.{proj}.{tensor}", name, e
                )


def _load_fused(layer, experts):
    for name in ("w13", "w2"):
        keys = (
            "e2m1",
            "scale_quant",
            "transform",
            "weight_global_scale",
            "activation_global_scale",
            "activation_scale_scale",
        )
        for tensor in keys:
            values = [ex["w1" if name == "w13" else "w2"][tensor] for ex in experts]
            if tensor in ("e2m1", "scale_quant") and name == "w13":
                values = [
                    torch.cat([ex["w1"][tensor], ex["w3"][tensor]]) for ex in experts
                ]
            if tensor == "transform" and name == "w13":
                values = [ex["w1"][tensor] for ex in experts]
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
    ("mxfp4", "per_expert_2d", False),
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
    if t1_form == "shared":
        assert layer.w13_transform.ndim == 3
    elif t1_form == "per_expert_2d":
        assert layer.w13_transform.shape == (4, 1, 32, 32)
    elif t1_form != "per_expert":
        assert layer.w13_transform.ndim == 4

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
    torch.testing.assert_close(
        out.cpu(),
        _reference(experts, x.cpu(), topk_ids.cpu(), topk_w.cpu(), fmt),
        rtol=2e-2,
        atol=2e-2,
    )


# ------------------------------------------------------- TP and EP splitting


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_wush_moe_tp_sharding(fmt, tp):
    """`I_tp` is not 128-aligned for `TP=2`; the rank outputs sum to `TP=1`."""
    hidden, inter, m = 128, 384, 6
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
    assert inter // tp == (192 if tp == 2 else 96)
    total = torch.zeros_like(full)
    for rank in range(tp):
        cfg = _moe_config(4, hidden, inter, torch.bfloat16, tp=tp, tp_rank=rank)
        assert cfg.intermediate_size_per_partition == inter // tp
        total += run(cfg)
    torch.testing.assert_close(total, full, rtol=2e-2, atol=2e-2)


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
            if owned.isdisjoint(sum(routes, [])):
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
