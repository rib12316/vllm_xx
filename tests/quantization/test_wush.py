# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for WUSH FP4 (W4A4) quantization: the torch / Triton FP4 ops,
`WushConfig`, and `WushLinearMethod` loading, fusion, TP sharding and forward.
"""

import re

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.utils import wush_triton_ops
from vllm.model_executor.layers.quantization.wush import (
    WushConfig,
    WushLinearMethod,
    _backend_available,
    _shard_rank,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skip_global_cleanup

# format -> group size, scale dtype, activation scale_scale, activation global
# scale
_FORMATS = {
    "mxfp4": {
        "group_size": 32,
        "scale_dtype": torch.float8_e8m0fnu,
        "scale_scale": 4.0,
        "global_scale": 1.0 / 3.0,
    },
    "nvfp4": {
        "group_size": 16,
        "scale_dtype": torch.float8_e4m3fn,
        "scale_scale": 6.0,
        "global_scale": 0.1,
    },
}
_FORMAT_NAMES = sorted(_FORMATS)
_ACT_DTYPES = [torch.bfloat16, torch.float16]

_K = 64  # input size of the CPU layers: a multiple of both group sizes
_N = 16
_PREFIX = "model.layers.0.self_attn.proj"
_QKV_SHARD_IDS = ("q", "k", "v")

# (rtol, atol) for comparing a forward against the reference formula
_TOLERANCE = {
    torch.float32: (1e-5, 1e-5),
    torch.bfloat16: (1e-2, 5e-2),
    torch.float16: (1e-2, 5e-2),
}

# E2M1 value of each 4-bit code (`sign << 3 | magnitude`) and the codes whose
# value is even: the ones round-to-nearest-even picks on a tie.
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_EVEN_CODE = torch.tensor([code % 2 == 0 for code in range(16)])


@pytest.fixture(autouse=True)
def _current_vllm_config(default_vllm_config):
    """Real linear layers resolve their quant method against a VllmConfig."""


class _RankGroup(SingleRankGroup):
    """`SingleRankGroup` as seen by `rank` of a `world_size`-way TP group."""

    def __init__(self, rank: int, world_size: int) -> None:
        self.rank_in_group = rank
        self.world_size = world_size

    def rank(self) -> int:
        return self.rank_in_group

    def size(self) -> int:
        return self.world_size


def _view_u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _round_up(x: int, multiple: int) -> int:
    return (x + multiple - 1) // multiple * multiple


def _randn(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=gen) * 0.25).to(dtype)


# ------------------------------------------------------------------ reference


def _unpack(packed: torch.Tensor) -> torch.Tensor:
    """`(..., K // 2)` uint8 codes -> `(..., K)` fp32 values, low nibble first."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).to(torch.int64)
    return torch.tensor(_E2M1_VALUES)[codes.flatten(start_dim=-2)]


def _ref_block_transform(x: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """`Y = X @ T^T` per block in fp32, rounded back to `x.dtype`."""
    size = transform.shape[-1]
    blocks = x.float().unflatten(-1, (-1, size))
    if transform.ndim == 2:
        y = blocks @ transform.float().t()
    else:
        y = torch.einsum("...bi,bji->...bj", blocks, transform.float())
    return y.flatten(start_dim=-2).to(x.dtype)


def _ref_quant_codes(
    x: torch.Tensor,
    group_size: int,
    scale_dtype: torch.dtype,
    scale_scale: float,
    global_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group absmax FP4 quantization, round to nearest even.

    Returns:
        `(code, scale)`: the E2M1 value and the fp32 decoded storage scale,
        both `(..., K // G, 1)`.

    """
    groups = x.float().unflatten(-1, (-1, group_size))
    info = torch.finfo(scale_dtype)
    # fp32 scalars, as the kernels and the native reference hold them: a
    # double product lands on the other side of fp32 scale rounding ties.
    scale_scale = torch.tensor(scale_scale, dtype=torch.float32)
    global_scale = torch.tensor(global_scale, dtype=torch.float32)
    scale = groups.abs().amax(dim=-1, keepdim=True) / (scale_scale * global_scale)
    scale = scale.clamp(min=info.min, max=info.max).to(scale_dtype).float()
    q = groups / (scale * global_scale)
    values = torch.tensor(_E2M1_VALUES)
    distance = (q.unsqueeze(-1) - values).abs()
    tied = distance == distance.amin(dim=-1, keepdim=True)
    even_tied = tied & _EVEN_CODE
    winner = torch.where(even_tied.any(dim=-1, keepdim=True), even_tied, tied)
    idx = winner.to(torch.int64).argmax(dim=-1)
    return values[idx], scale


def _ref_quant_dequant(
    x: torch.Tensor,
    group_size: int,
    scale_dtype: torch.dtype,
    scale_scale: float,
    global_scale: float,
) -> torch.Tensor:
    """Per-group absmax FP4 quantize + dequantize, round to nearest even."""
    code, scale = _ref_quant_codes(
        x, group_size, scale_dtype, scale_scale, global_scale
    )
    return (code * (scale * global_scale)).flatten(start_dim=-2)


def _ref_forward(
    x: torch.Tensor, ckpt: dict, fmt: str, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """``deq(quant(T x)) @ deq(W).T + bias`` with every scale folded in."""
    f = _FORMATS[fmt]
    a = x
    if ckpt["transform"] is not None:
        a = _ref_block_transform(a, ckpt["transform"])
    a = _ref_quant_dequant(
        a,
        f["group_size"],
        f["scale_dtype"],
        ckpt["activation_scale_scale"],
        ckpt["activation_global_scale"],
    )
    scale = ckpt["scale_quant"].float()[..., None]
    w = _unpack(ckpt["e2m1"]).unflatten(-1, (-1, f["group_size"]))
    w = (w * (scale * ckpt["weight_global_scale"])).flatten(start_dim=-2)
    y = (a @ w.t()).to(x.dtype)
    return y if bias is None else y + bias


def _assert_close(actual: torch.Tensor, desired: torch.Tensor) -> None:
    rtol, atol = _TOLERANCE[actual.dtype]
    torch.testing.assert_close(actual, desired, rtol=rtol, atol=atol)


# ------------------------------------------------------------- checkpoints


def _make_checkpoint(
    fmt: str,
    n: int,
    dtype: torch.dtype,
    k: int = _K,
    transform: str | None = "3d",
    seed: int = 0,
    weight_global_scale: float = 0.5,
    scale_scale: float | None = None,
) -> dict:
    """Random WUSH tensors of one logical projection in checkpoint layout."""
    f = _FORMATS[fmt]
    g = f["group_size"]
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=gen)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen)

    ckpt = {
        "e2m1": torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8),
        "scale_quant": (0.5 + 1.5 * rand(n, k // g)).to(f["scale_dtype"]),
        "weight_global_scale": weight_global_scale,
        "activation_global_scale": f["global_scale"],
        "activation_scale_scale": f["scale_scale"]
        if scale_scale is None
        else scale_scale,
        "transform": None,
    }
    if transform == "3d":
        ckpt["transform"] = (randn(k // g, g, g) * 0.3).to(dtype)
    elif transform == "2d":
        ckpt["transform"] = (randn(g, g) * 0.3).to(dtype)
    elif transform is not None:
        raise ValueError(f"unknown transform kind {transform}")
    return ckpt


def _stacked_checkpoint(
    sizes: list[int],
    fmt: str,
    dtype: torch.dtype,
    transform: str | None,
    shared: bool,
    k: int = _K,
    seed: int = 0,
) -> list[dict]:
    """One checkpoint shard per logical projection.

    `shared` mimics `use_fused_layers=True`: every shard gets the same
    transform and scales. Otherwise the transforms and scales all differ.
    """
    f = _FORMATS[fmt]
    shards = [
        _make_checkpoint(
            fmt,
            n,
            dtype,
            k=k,
            transform=transform,
            seed=seed + i,
            weight_global_scale=0.5 if shared else 0.25 * (i + 1),
            scale_scale=None if shared else f["scale_scale"] + i,
        )
        for i, n in enumerate(sizes)
    ]
    if shared:
        for shard in shards[1:]:
            shard["transform"] = shards[0]["transform"]
    return shards


def _rows(ckpt: dict, start: int, size: int) -> dict:
    """The checkpoint restricted to output rows `[start, start + size)`."""
    return dict(
        ckpt,
        e2m1=ckpt["e2m1"][start : start + size],
        scale_quant=ckpt["scale_quant"][start : start + size],
    )


def _offsets(sizes: list[int]) -> list[tuple[int, int]]:
    """`(start, size)` of each logical projection in the stacked output."""
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    return list(zip(starts, sizes))


def _rank_rows(sizes: list[int], tp_rank: int, tp_size: int) -> list[tuple[int, int]]:
    """Rows of each logical projection held by `tp_rank` (within its shard)."""
    return [(tp_rank * size // tp_size, size // tp_size) for size in sizes]


_TENSOR_NAMES = ("e2m1", "scale_quant", "transform")
_SCALAR_NAMES = (
    "weight_global_scale",
    "activation_global_scale",
    "activation_scale_scale",
)


def _load(layer: torch.nn.Module, ckpt: dict, shard_id=None) -> None:
    """Load one checkpoint shard (`shard_id=None`: the layer's whole tensor)."""
    for name in _TENSOR_NAMES:
        if (tensor := ckpt.get(name)) is not None:
            param = getattr(layer, name)
            param.weight_loader(param, tensor.to(param.device), shard_id)
    for name in _SCALAR_NAMES:
        if name in ckpt:
            param = getattr(layer, name)
            value = torch.tensor([ckpt[name]], dtype=torch.float32)
            param.weight_loader(param, value.to(param.device), shard_id)


# -------------------------------------------------------------------- layers

_SINGLE_LAYERS = {
    "replicated": ReplicatedLinear,
    "column": ColumnParallelLinear,
    "row": RowParallelLinear,
}


def _build(
    kind: str,
    n: int,
    dtype: torch.dtype,
    *,
    k: int = _K,
    tp_rank: int = 0,
    tp_size: int = 1,
    config: WushConfig | None = None,
    device: str = "cpu",
    bias: bool = False,
) -> tuple[torch.nn.Module, WushLinearMethod]:
    with (
        override_parallel_groups(_RankGroup(tp_rank, tp_size)),
        torch.device(device),
        set_default_torch_dtype(dtype),
    ):
        layer = _SINGLE_LAYERS[kind](
            k, n, bias=bias, quant_config=config or WushConfig(), prefix=_PREFIX
        )
    return layer, layer.quant_method


def _build_stacked(
    kind: str,
    dtype: torch.dtype,
    *,
    k: int = _K,
    tp_rank: int = 0,
    tp_size: int = 1,
    config: WushConfig | None = None,
    device: str = "cpu",
) -> tuple[torch.nn.Module, WushLinearMethod]:
    """`gate_up`: `MergedColumnParallelLinear(k, [k // 8, k // 4])`.

    `qkv`: GQA with `k // 16` q heads and `k // 32` kv heads of size 8, so
    `k=64, tp_size=4` gives `num_kv_head_replicas=2`.
    """
    quant_config = config or WushConfig()
    with (
        override_parallel_groups(_RankGroup(tp_rank, tp_size)),
        torch.device(device),
        set_default_torch_dtype(dtype),
    ):
        if kind == "gate_up":
            layer = MergedColumnParallelLinear(
                k,
                [k // 8, k // 4],
                bias=False,
                quant_config=quant_config,
                prefix=_PREFIX,
            )
        elif kind == "qkv":
            layer = QKVParallelLinear(
                hidden_size=k,
                head_size=8,
                total_num_heads=k // 16,
                total_num_kv_heads=k // 32,
                bias=False,
                quant_config=quant_config,
                prefix=_PREFIX,
            )
        else:
            raise ValueError(f"unknown stacked kind {kind}")
    return layer, layer.quant_method


def _standalone_outputs(
    shards: list[dict],
    rows: list[tuple[int, int]],
    fmt: str,
    x: torch.Tensor,
    biases: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Concatenated outputs of stand-alone layers, one per logical projection,
    each loaded with rows `[start, start + size)` of its shard."""
    outputs = []
    for i, (ckpt, (start, size)) in enumerate(zip(shards, rows)):
        layer, method = _build("replicated", size, x.dtype)
        _load(layer, _rows(ckpt, start, size))
        method.process_weights_after_loading(layer)
        bias = None if biases is None else biases[i]
        outputs.append(method.apply(layer, x, bias))
    return torch.cat(outputs, dim=-1)


# ---------------------------------------------------------- ops: torch (CPU)


@pytest.mark.parametrize("dtype", [torch.float32, *_ACT_DTYPES])
@pytest.mark.parametrize("transform", ["3d", "2d"])
def test_block_transform_matches_reference(transform, dtype):
    g = _FORMATS["mxfp4"]["group_size"]
    t = _make_checkpoint("mxfp4", _N, dtype, transform=transform)["transform"]
    for shape in ((5, _K), (2, 3, _K)):
        x = _randn(shape, dtype, seed=3)
        y = wush_triton_ops.wush_block_transform_torch(x, t)
        assert y.shape == x.shape and y.dtype == dtype and y.is_contiguous()
        torch.testing.assert_close(y, _ref_block_transform(x, t))
    identity = torch.eye(g, dtype=dtype)
    if transform == "3d":
        identity = identity.repeat(_K // g, 1, 1)
    x = _randn((5, _K), dtype, seed=4)
    assert torch.equal(wush_triton_ops.wush_block_transform_torch(x, identity), x)


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
@pytest.mark.parametrize("m", [0, 1, 7, 16, 129])
def test_quantize_fp4_torch_round_to_nearest_even(fmt, m):
    f = _FORMATS[fmt]
    x = torch.randn(m, _K, generator=torch.Generator().manual_seed(m)) * 0.5
    packed, scale = wush_triton_ops.wush_quantize_fp4_torch(
        x, f["group_size"], f["scale_dtype"], f["scale_scale"], f["global_scale"]
    )
    assert packed.dtype == torch.uint8 and packed.shape == (m, _K // 2)
    assert scale.dtype == f["scale_dtype"]
    assert scale.shape == (m, _K // f["group_size"])
    dequantized = wush_triton_ops.wush_dequantize_fp4_torch(
        packed, scale, f["global_scale"], torch.float32
    )
    # The same rounded codes and scales as the reference, in element order.
    assert torch.equal(
        dequantized,
        _ref_quant_dequant(
            x, f["group_size"], f["scale_dtype"], f["scale_scale"], f["global_scale"]
        ),
    )


@pytest.mark.parametrize("out_dtype", [torch.float32, *_ACT_DTYPES])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_dequantize_fp4_torch_unpacks_low_nibble_first(fmt, out_dtype):
    f = _FORMATS[fmt]
    gen = torch.Generator().manual_seed(3)
    packed = torch.randint(0, 256, (9, _K // 2), generator=gen, dtype=torch.uint8)
    scale = (0.5 + torch.rand(9, _K // f["group_size"], generator=gen)).to(
        f["scale_dtype"]
    )
    expected = _unpack(packed).unflatten(-1, (-1, f["group_size"]))
    expected = (expected * (scale.float()[..., None] * 0.37)).flatten(start_dim=-2)
    y = wush_triton_ops.wush_dequantize_fp4_torch(packed, scale, 0.37, out_dtype)
    assert y.shape == (9, _K) and y.dtype == out_dtype
    assert torch.equal(y, expected.to(out_dtype))


@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("m", [0, 1, 7, 16, 129])
@pytest.mark.parametrize("transform", ["3d", "2d", None])
@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_transform_quantize_cpu_matches_reference(fmt, dtype, transform, m, swizzle):
    f = _FORMATS[fmt]
    c = _K // f["group_size"]
    t = _make_checkpoint(fmt, _N, dtype, transform=transform)["transform"]
    x = _randn((2, m, _K), dtype, seed=5)
    a = x if t is None else _ref_block_transform(x, t)
    reference = _ref_quant_dequant(
        a, f["group_size"], f["scale_dtype"], f["scale_scale"], f["global_scale"]
    )

    torch_out = wush_triton_ops.wush_transform_quantize_torch(
        x,
        t,
        f["group_size"],
        f["scale_dtype"],
        f["scale_scale"],
        f["global_scale"],
        swizzle=swizzle,
    )
    packed, scale = wush_triton_ops.wush_transform_quantize_fp4(
        x,
        t,
        f["group_size"],
        fmt == "mxfp4",
        torch.tensor(f["scale_scale"]),
        torch.tensor(f["global_scale"]),
        swizzle=swizzle,
    )

    assert packed.dtype == torch.uint8 and packed.shape == (2 * m, _K // 2)
    assert scale.dtype == f["scale_dtype"]
    assert tuple(scale.shape) == (
        (_round_up(2 * m, 128), _round_up(c, 4)) if swizzle else (2 * m, c)
    )
    # The CPU entry point is the torch composition, flattened to 2-D.
    assert torch.equal(packed, _view_u8(torch_out[0]).reshape(2 * m, _K // 2))
    expected_scale = _view_u8(torch_out[1])
    if not swizzle:
        expected_scale = expected_scale.reshape(2 * m, c)
    assert torch.equal(_view_u8(scale), expected_scale)
    if m == 0:
        assert scale.numel() == 0
        return
    row_major = (
        wush_triton_ops.unswizzle_fp4_scales_torch(scale, 2 * m, c)
        if swizzle
        else scale
    )
    dequantized = wush_triton_ops.wush_dequantize_fp4_torch(
        packed, row_major, f["global_scale"], torch.float32
    )
    # Same codes and scales as the reference, ties included.
    assert torch.equal(dequantized, reference.reshape(2 * m, _K))


# ------------------------------------------------------- ops: scale layout


@pytest.mark.parametrize("scale_dtype", [f["scale_dtype"] for f in _FORMATS.values()])
@pytest.mark.parametrize(("rows", "cols"), [(1, 1), (7, 2), (128, 4), (129, 5)])
def test_swizzle_scales_matches_128x4_layout_and_zero_pads(scale_dtype, rows, cols):
    gen = torch.Generator().manual_seed(rows * cols)
    scale = (0.5 + torch.rand(rows, cols, generator=gen)).to(scale_dtype)
    padded_rows, padded_cols = _round_up(rows, 128), _round_up(cols, 4)

    swizzled = wush_triton_ops.swizzle_fp4_scales_torch(scale)

    assert swizzled.shape == (padded_rows, padded_cols)
    assert swizzled.is_contiguous() and swizzled.dtype == scale_dtype
    # CUTLASS 128x4 block-scale layout: flat offset of the byte of (r, c).
    r = torch.arange(rows)[:, None]
    c = torch.arange(cols)[None, :]
    offset = (
        (r // 128) * (padded_cols // 4) * 512
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (c % 4)
    )
    expected = torch.zeros(padded_rows * padded_cols, dtype=torch.uint8)
    expected[offset.flatten()] = _view_u8(scale).flatten()
    assert torch.equal(_view_u8(swizzled).flatten(), expected)

    restored = wush_triton_ops.unswizzle_fp4_scales_torch(swizzled, rows, cols)
    assert restored.shape == (rows, cols) and restored.dtype == scale_dtype
    assert torch.equal(_view_u8(restored), _view_u8(scale))


@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_pad_weight_and_scales_aligns_and_matches_swizzle(fmt, swizzle):
    f = _FORMATS[fmt]
    g = f["group_size"]
    align = 128 if fmt == "mxfp4" else 32
    n, k = 20, _K
    gen = torch.Generator().manual_seed(5)
    weight = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
    scale = (0.5 + torch.rand(n, k // g, generator=gen)).to(f["scale_dtype"])
    n_pad, k_pad = _round_up(n, align), _round_up(k, align)

    weight_pad, scale_pad = wush_triton_ops.pad_fp4_weight_and_scales(
        weight, scale, g, align, align, swizzle=swizzle
    )

    assert weight_pad.shape == (n_pad, k_pad // 2)
    assert weight_pad.dtype == torch.uint8
    assert torch.equal(weight_pad[:n, : k // 2], weight)
    assert weight_pad[n:].count_nonzero() == 0
    assert weight_pad[:n, k // 2 :].count_nonzero() == 0

    assert scale_pad.dtype == f["scale_dtype"]
    expected_scale_shape = (
        (_round_up(n_pad, 128), _round_up(k_pad // g, 4))
        if swizzle
        else (n_pad, k_pad // g)
    )
    assert scale_pad.shape == expected_scale_shape
    rows = (
        wush_triton_ops.unswizzle_fp4_scales_torch(scale_pad, n_pad, k_pad // g)
        if swizzle
        else scale_pad
    )
    assert torch.equal(_view_u8(rows[:n, : k // g]), _view_u8(scale))
    assert _view_u8(rows[n:]).count_nonzero() == 0
    assert _view_u8(rows[:n, k // g :]).count_nonzero() == 0
    if swizzle:
        _, row_major = wush_triton_ops.pad_fp4_weight_and_scales(
            weight, scale, g, align, align, swizzle=False
        )
        assert torch.equal(
            _view_u8(scale_pad),
            _view_u8(wush_triton_ops.swizzle_fp4_scales_torch(row_major)),
        )


# -------------------------------------------------------------------- config


def test_minimal_config_is_self_describing():
    config = WushConfig.from_config({"quant_method": "wush"})
    assert config.format is None and config.group_size is None
    assert config.backend == "auto" and config.ignored_layers == []
    assert config.get_name() == "wush"
    assert config.get_min_capability() == 75
    assert config.get_supported_act_dtypes() == _ACT_DTYPES
    assert config.get_config_filenames() == []


def test_explicit_config_fields():
    config = WushConfig.from_config(
        {
            "quant_method": "wush",
            "format": "nvfp4",
            "group_size": 16,
            "backend": "cutlass",
            "ignored_layers": ["lm_head"],
        }
    )
    assert config.format == "nvfp4" and config.group_size == 16
    assert config.backend == "cutlass" and config.ignored_layers == ["lm_head"]
    for fmt in _FORMAT_NAMES:
        config = WushConfig(fmt=fmt)
        assert config.group_size is None
        assert WushConfig(fmt=fmt, group_size=_FORMATS[fmt]["group_size"]).format == fmt


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"fmt": "int4"}, "Unsupported WUSH format"),
        ({"group_size": 8}, "Unsupported WUSH group_size"),
        ({"fmt": "mxfp4", "group_size": 16}, "does not match"),
        ({"backend": "marlin"}, "Unsupported WUSH backend"),
    ],
)
def test_invalid_config_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        WushConfig(**kwargs)


def test_config_is_registered():
    assert get_quantization_config("wush") is WushConfig


def test_override_quantization_method():
    override = WushConfig.override_quantization_method
    assert override({"quant_method": "wush"}, None) == "wush"
    assert override({"quant_method": "wush"}, "fp8") == "wush"
    assert override({"quant_method": "fp8"}, None) is None
    assert override({"quant_method": "fp8"}, "wush") is None
    assert override({}, None) is None


def test_get_quant_method_selects_wush_for_linear_layers():
    layer, _ = _build("replicated", _N, torch.float32)
    assert isinstance(layer.quant_method, WushLinearMethod)
    assert isinstance(WushConfig().get_quant_method(layer, _PREFIX), WushLinearMethod)


def test_get_quant_method_ignores_listed_layers():
    config = WushConfig(ignored_layers=[_PREFIX])
    layer, _ = _build("replicated", _N, torch.float32, config=config)
    assert isinstance(layer.quant_method, UnquantizedLinearMethod)


def test_get_quant_method_skips_non_linear_modules():
    config = WushConfig()
    assert config.get_quant_method(torch.nn.Linear(_K, _N), "proj") is None
    assert config.get_quant_method(torch.nn.Module(), "proj") is None


# ------------------------------------------- method: load and forward (CPU)


@pytest.mark.parametrize("kind", ["replicated", "column"])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("transform", ["3d", "2d", None])
@pytest.mark.parametrize("dtype", [torch.float32, *_ACT_DTYPES])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_single_projection_loads_and_matches_reference(
    fmt, dtype, transform, bias, kind
):
    f = _FORMATS[fmt]
    tp_size = 1 if kind == "replicated" else 2
    ckpt = _make_checkpoint(fmt, _N, dtype, transform=transform)
    full_bias = _randn((_N,), dtype, seed=7) if bias else None
    x2d = _randn((7, _K), dtype, seed=11)
    x3d = _randn((2, 3, _K), dtype, seed=12)
    x_empty = torch.empty((0, 4, _K), dtype=dtype)
    n_rank = _N // tp_size

    for tp_rank in range(tp_size):
        layer, method = _build(
            kind, _N, dtype, tp_rank=tp_rank, tp_size=tp_size, bias=bias
        )
        _load(layer, ckpt)
        method.process_weights_after_loading(layer)
        if bias:
            layer.bias.data.copy_(full_bias[tp_rank * n_rank : (tp_rank + 1) * n_rank])
        layer_bias = layer.bias if bias else None

        # The format and group size come from the checkpoint's scale dtype.
        assert layer.wush_is_mxfp4 == (fmt == "mxfp4")
        assert layer.wush_group_size == f["group_size"]
        assert layer.wush_backend == "emulation"
        assert layer.wush_is_fused and len(layer.wush_shards) == 1
        assert layer.wush_shards[0].out_size == n_rank

        rows = slice(tp_rank * n_rank, (tp_rank + 1) * n_rank)
        shard = _rows(ckpt, tp_rank * n_rank, n_rank)
        bias_ref = None if full_bias is None else full_bias[rows]
        _assert_close(
            method.apply(layer, x2d, layer_bias),
            _ref_forward(x2d, shard, fmt, bias_ref),
        )
        out = method.apply(layer, x3d, layer_bias)
        assert out.shape == (2, 3, n_rank) and out.dtype == dtype
        _assert_close(out, _ref_forward(x3d, shard, fmt, bias_ref))
        # Empty batches take the early return and keep the batch shape.
        assert method.apply(layer, x_empty, layer_bias).shape == (0, 4, n_rank)
        assert method.apply(layer, x_empty[:0, 0], layer_bias).shape == (0, n_rank)
        assert method.apply(layer, x_empty).dtype == dtype


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_config_format_must_match_checkpoint(fmt):
    other = "nvfp4" if fmt == "mxfp4" else "mxfp4"
    ckpt = _make_checkpoint(fmt, _N, torch.float32)
    dtype = torch.float32

    layer, _ = _build("replicated", _N, dtype, config=WushConfig(fmt=other))
    with pytest.raises(ValueError, match="does not match the already allocated"):
        _load(layer, ckpt)

    other_group = _FORMATS[other]["group_size"]
    layer, method = _build(
        "replicated", _N, dtype, config=WushConfig(group_size=other_group)
    )
    _load(layer, ckpt)
    with pytest.raises(ValueError, match="group size .* but the config says"):
        method.process_weights_after_loading(layer)

    layer, method = _build("replicated", _N, dtype, config=WushConfig(fmt=fmt))
    _load(layer, ckpt)
    method.process_weights_after_loading(layer)
    assert layer.wush_is_mxfp4 == (fmt == "mxfp4")


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_missing_required_weights_name_the_layer(fmt):
    ckpt = _make_checkpoint(fmt, _N, torch.float32)
    layer, method = _build("replicated", _N, torch.float32)
    _load(layer, {"e2m1": ckpt["e2m1"]})
    message = f"Missing WUSH weights for {re.escape(_PREFIX)}: "
    with pytest.raises(ValueError, match=message) as info:
        method.process_weights_after_loading(layer)
    assert "scale_quant[0]" in str(info.value)
    assert "weight_global_scale[0]" in str(info.value)


def test_missing_weights_without_prefix_use_placeholder():
    ckpt = _make_checkpoint("mxfp4", _N, torch.float32)
    layer, method = _build("replicated", _N, torch.float32)
    _load(layer, {"e2m1": ckpt["e2m1"]})
    del layer.prefix
    with pytest.raises(ValueError, match="Missing WUSH weights for <wush>"):
        method.process_weights_after_loading(layer)


@pytest.mark.parametrize(
    ("bad_transform", "message"),
    [
        (torch.zeros(32), "must be 2-D or 3-D, got 1-D"),
        (torch.zeros(32, 16), "Invalid transform shape"),
        (torch.zeros(1, 32, 32), "does not match input size"),
        (torch.zeros(2, 32, 16), "Invalid transform shape"),
    ],
)
def test_invalid_transform_is_rejected(bad_transform, message):
    layer, _ = _build("replicated", _N, torch.float32)
    with pytest.raises(ValueError, match=message):
        _load(layer, {"transform": bad_transform})


def test_bad_weight_scale_dtype_is_rejected():
    layer, _ = _build("replicated", _N, torch.float32)
    with pytest.raises(ValueError, match="scale_quant must be float8_e8m0fnu"):
        _load(layer, {"scale_quant": torch.rand(_N, 2)})


def test_fused_tensor_with_wrong_shape_is_rejected():
    dtype = torch.float32
    shards = _stacked_checkpoint([8, 16], "mxfp4", dtype, "3d", shared=True)
    fused = dict(
        shards[0],
        e2m1=torch.cat([s["e2m1"][:4] for s in shards]),
        scale_quant=torch.cat([s["scale_quant"][:4] for s in shards]),
    )
    layer, _ = _build_stacked("gate_up", dtype)
    with pytest.raises(ValueError, match="does not match"):
        _load(layer, fused)


# ---------------------------------------------------------- fusion (CPU)

_GATE_UP = [8, 16]
_QKV = [32, 16, 16]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("transform", ["3d", "2d", None])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_gate_up_fuses_only_shards_with_identical_transform_and_scales(
    fmt, transform, shared
):
    dtype = torch.float32
    shards = _stacked_checkpoint(_GATE_UP, fmt, dtype, transform, shared)
    x = _randn((7, _K), dtype, seed=21)
    full_bias = [_randn((n,), dtype, seed=30 + i) for i, n in enumerate(_GATE_UP)]

    for tp_rank in range(2):
        layer, method = _build_stacked("gate_up", dtype, tp_rank=tp_rank, tp_size=2)
        for i, shard in enumerate(shards):
            _load(layer, shard, shard_id=i)
        method.process_weights_after_loading(layer)

        assert layer.wush_is_fused is shared
        assert len(layer.wush_shards) == (1 if shared else len(_GATE_UP))

        rows = _rank_rows(_GATE_UP, tp_rank, 2)
        biases = [b[start : start + size] for b, (start, size) in zip(full_bias, rows)]
        out = method.apply(layer, x, torch.cat(biases))
        assert out.shape == (7, sum(_GATE_UP) // 2)
        # Identical to stand-alone projections with the same bias ...
        _assert_close(out, _standalone_outputs(shards, rows, fmt, x, biases))
        # ... and to the reference formula.
        _assert_close(
            out,
            torch.cat(
                [
                    _ref_forward(x, _rows(shard, start, size), fmt, bias)
                    for shard, (start, size), bias in zip(shards, rows, biases)
                ],
                dim=-1,
            ),
        )


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_gate_up_accepts_fused_checkpoint_tensor(fmt, tp_size):
    dtype = torch.float32
    shards = _stacked_checkpoint(_GATE_UP, fmt, dtype, "3d", shared=True)
    fused = dict(
        shards[0],
        e2m1=torch.cat([s["e2m1"] for s in shards]),
        scale_quant=torch.cat([s["scale_quant"] for s in shards]),
    )
    x = _randn((7, _K), dtype, seed=21)

    for tp_rank in range(tp_size):
        layer, method = _build_stacked(
            "gate_up", dtype, tp_rank=tp_rank, tp_size=tp_size
        )
        _load(layer, fused)
        method.process_weights_after_loading(layer)
        assert layer.wush_is_fused and len(layer.wush_shards) == 1
        rows = _rank_rows(_GATE_UP, tp_rank, tp_size)
        _assert_close(method.apply(layer, x), _standalone_outputs(shards, rows, fmt, x))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_qkv_fuses_only_identical_shards(fmt, shared):
    dtype = torch.float32
    shards = _stacked_checkpoint(_QKV, fmt, dtype, "3d", shared)
    x = _randn((5, _K), dtype, seed=22)
    layer, method = _build_stacked("qkv", dtype)
    for shard_id, shard in zip(_QKV_SHARD_IDS, shards):
        _load(layer, shard, shard_id=shard_id)
    method.process_weights_after_loading(layer)

    assert layer.wush_is_fused is shared
    assert len(layer.wush_shards) == (1 if shared else len(_QKV))
    out = method.apply(layer, x)
    assert out.shape == (5, sum(_QKV))
    _assert_close(out, _standalone_outputs(shards, [(0, s) for s in _QKV], fmt, x))
    _assert_close(
        out, torch.cat([_ref_forward(x, shard, fmt) for shard in shards], dim=-1)
    )


# ------------------------------------------------------- TP sharding (CPU)


@pytest.mark.parametrize("transform", ["3d", "2d", None])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_row_parallel_sum_of_rank_outputs_equals_full(fmt, transform):
    dtype = torch.float32
    g = _FORMATS[fmt]["group_size"]
    ckpt = _make_checkpoint(fmt, _N, dtype, transform=transform)
    x = _randn((7, _K), dtype, seed=31)
    full_layer, full = _build("row", _N, dtype)
    _load(full_layer, ckpt)
    full.process_weights_after_loading(full_layer)
    expected = full.apply(full_layer, x)
    _assert_close(expected, _ref_forward(x, ckpt, fmt))

    k_rank = _K // 2
    total = torch.zeros_like(expected)
    for tp_rank in range(2):
        layer, method = _build("row", _N, dtype, tp_rank=tp_rank, tp_size=2)
        _load(layer, ckpt)
        # e2m1 and scale_quant are sliced along the input dim, a 3-D transform
        # along its block dim, and a 2-D transform is replicated.
        cols = slice(tp_rank * k_rank // 2, (tp_rank + 1) * k_rank // 2)
        assert torch.equal(layer.e2m1, ckpt["e2m1"][:, cols])
        s_cols = slice(tp_rank * k_rank // g, (tp_rank + 1) * k_rank // g)
        assert torch.equal(
            _view_u8(layer.scale_quant), _view_u8(ckpt["scale_quant"][:, s_cols])
        )
        if transform == "3d":
            assert torch.equal(layer.transform, ckpt["transform"][s_cols])
        elif transform == "2d":
            assert torch.equal(layer.transform, ckpt["transform"])
        else:
            assert layer.transform.numel() == 0
        method.process_weights_after_loading(layer)
        assert layer.wush_shards[0].weight.shape == (_N, k_rank)
        total += method.apply(layer, x[:, tp_rank * k_rank : (tp_rank + 1) * k_rank])
    _assert_close(total, expected)


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_replicated_nonzero_rank_loads_full_rows(fmt):
    """A `ReplicatedLinear` is not sharded: rank 1 of 2 loads every row."""
    dtype = torch.float32
    ckpt = _make_checkpoint(fmt, _N, dtype, transform="3d")
    x = _randn((7, _K), dtype, seed=32)
    layer, method = _build("replicated", _N, dtype, tp_rank=1, tp_size=2)
    assert (layer.tp_rank, layer.tp_size) == (1, 2)
    assert [_shard_rank(layer, i) for i in range(3)] == [0, 0, 0]
    assert layer.e2m1.shape == ckpt["e2m1"].shape
    _load(layer, ckpt)
    assert torch.equal(layer.e2m1, ckpt["e2m1"])
    assert torch.equal(_view_u8(layer.scale_quant), _view_u8(ckpt["scale_quant"]))
    method.process_weights_after_loading(layer)
    _assert_close(method.apply(layer, x), _ref_forward(x, ckpt, fmt))


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_merged_column_ranks_reassemble_full_output(fmt):
    dtype = torch.float32
    shards = _stacked_checkpoint(_GATE_UP, fmt, dtype, "3d", shared=True)
    x = _randn((7, _K), dtype, seed=23)
    full_layer, full = _build_stacked("gate_up", dtype)
    for i, shard in enumerate(shards):
        _load(full_layer, shard, shard_id=i)
    full.process_weights_after_loading(full_layer)
    full_out = full.apply(full_layer, x)
    _assert_close(
        full_out, torch.cat([_ref_forward(x, shard, fmt) for shard in shards], dim=-1)
    )

    for tp_rank in range(2):
        layer, method = _build_stacked("gate_up", dtype, tp_rank=tp_rank, tp_size=2)
        for i, shard in enumerate(shards):
            _load(layer, shard, shard_id=i)
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x)
        assert out.shape == (7, sum(_GATE_UP) // 2)
        # Each projection's output is split evenly over the ranks.
        expected = torch.cat(
            [
                full_out[
                    :, start + tp_rank * size // 2 : start + (tp_rank + 1) * size // 2
                ]
                for start, size in _offsets(_GATE_UP)
            ],
            dim=-1,
        )
        _assert_close(out, expected)
        _assert_close(
            out, _standalone_outputs(shards, _rank_rows(_GATE_UP, tp_rank, 2), fmt, x)
        )


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_qkv_gqa_replicated_kv_ranks_reassemble_full_output(fmt):
    dtype = torch.float32
    head = 8
    shards = _stacked_checkpoint(_QKV, fmt, dtype, "3d", shared=True)
    x = _randn((5, _K), dtype, seed=24)
    full_layer, full = _build_stacked("qkv", dtype)
    for shard_id, shard in zip(_QKV_SHARD_IDS, shards):
        _load(full_layer, shard, shard_id=shard_id)
    full.process_weights_after_loading(full_layer)
    full_out = full.apply(full_layer, x)
    _assert_close(
        full_out, torch.cat([_ref_forward(x, shard, fmt) for shard in shards], dim=-1)
    )

    for tp_rank in range(4):
        layer, method = _build_stacked("qkv", dtype, tp_rank=tp_rank, tp_size=4)
        assert layer.num_kv_head_replicas == 2
        for shard_id, shard in zip(_QKV_SHARD_IDS, shards):
            _load(layer, shard, shard_id=shard_id)
        method.process_weights_after_loading(layer)
        assert layer.wush_is_fused and len(layer.wush_shards) == 1
        # Rank r holds q head r and kv head r // 2, one head per projection.
        rows = [(tp_rank * head, head), ((tp_rank // 2) * head, head)]
        rows.append(rows[1])
        expected = torch.cat(
            [
                full_out[:, start + r : start + r + size]
                for (start, _), (r, size) in zip(_offsets(_QKV), rows)
            ],
            dim=-1,
        )
        out = method.apply(layer, x)
        assert out.shape == (5, 3 * head)
        _assert_close(out, expected)


def _load_attached(layer: torch.nn.Module, ckpt: dict, shard_id) -> None:
    """Load one shard the way `AutoWeightsLoader` does: no shard argument, the
    `WeightsMapper` stacked rename left the shard id on the tensor itself."""
    for name, value in ckpt.items():
        param = getattr(layer, name)
        tensor = (
            value.to(param.device)
            if name in _TENSOR_NAMES
            else torch.tensor([value], dtype=torch.float32).to(param.device)
        )
        tensor.shard_id = shard_id
        param.weight_loader(param, tensor)


@pytest.mark.parametrize("kind", ["gate_up", "qkv"])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_loader_reads_shard_id_from_the_tensor(kind, fmt):
    # Qwen3-MoE loads through `AutoWeightsLoader` + `hf_to_vllm_mapper`: the
    # loader is called with the tensor only, so without the fallback every
    # shard id is None and each projection is written into ALL shards.
    dtype = torch.float32
    sizes, shard_ids = (
        (_GATE_UP, (0, 1)) if kind == "gate_up" else (_QKV, _QKV_SHARD_IDS)
    )
    shards = _stacked_checkpoint(sizes, fmt, dtype, "3d", shared=False)
    x = _randn((5, _K), dtype, seed=25)

    explicit, explicit_method = _build_stacked(kind, dtype)
    for shard_id, shard in zip(shard_ids, shards):
        _load(explicit, shard, shard_id=shard_id)
    attached, attached_method = _build_stacked(kind, dtype)
    for shard_id, shard in zip(shard_ids, shards):
        _load_attached(attached, shard, shard_id)
    # same raw buffers before processing (which pads them in place)
    for name in _TENSOR_NAMES:
        a, b = getattr(explicit, name), getattr(attached, name)
        assert torch.equal(_view_u8(a), _view_u8(b)), name
    for name in _SCALAR_NAMES:
        assert torch.equal(getattr(explicit, name), getattr(attached, name)), name
    assert attached.wush_loaded == explicit.wush_loaded

    explicit_method.process_weights_after_loading(explicit)
    expected = explicit_method.apply(explicit, x)
    attached_method.process_weights_after_loading(attached)
    _assert_close(attached_method.apply(attached, x), expected)


@pytest.mark.parametrize(
    ("capability", "is_sm100"),
    [((10, 0), True), ((12, 0), False), ((12, 1), False)],
)
def test_moe_backend_selects_cutlass_mxfp4_on_sm100_only(
    monkeypatch, capability, is_sm100
):
    # `get_device_capability` returns (major, minor): the SM100 check needs
    # 100, not the bare major 10.
    from vllm.model_executor.layers.quantization import wush_moe_experts

    monkeypatch.setattr(wush_moe_experts, "_is_blackwell", lambda device: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(
        wush_moe_experts, "triton_mxfp4_dot_scaled_supported", lambda: False
    )
    flashinfer = pytest.importorskip("vllm.utils.flashinfer")
    monkeypatch.setattr(flashinfer, "has_flashinfer_b12x_gemm", lambda: False)
    device = torch.device("cuda", 0)
    backend = wush_moe_experts.select_wush_moe_backend("mxfp4", "auto", device)
    assert (backend == "cutlass_mxfp4") is is_sm100
    # nvfp4 takes the CUTLASS path on every Blackwell part, not only SM100
    monkeypatch.setattr(flashinfer, "has_flashinfer_b12x_gemm", lambda: True)
    assert (
        wush_moe_experts.select_wush_moe_backend("nvfp4", "auto", device)
        == "cutlass_nvfp4"
    )


# ---------------------------------------------------------- GPU / Blackwell

_is_cuda = current_platform.is_cuda()
_is_blackwell = _is_cuda and current_platform.has_device_capability(100)
requires_cuda = pytest.mark.skipif(not _is_cuda, reason="needs a CUDA GPU")
requires_blackwell = pytest.mark.skipif(
    not _is_blackwell, reason="needs compute capability >= 100"
)
requires_triton = pytest.mark.skipif(
    not (_is_cuda and HAS_TRITON), reason="needs a CUDA GPU with Triton"
)


def _gpu_quantize_args(fmt, transform, shape, dtype=torch.bfloat16):
    f = _FORMATS[fmt]
    t = _make_checkpoint(fmt, _N, dtype, transform=transform)["transform"]
    gen = torch.Generator().manual_seed(61)
    x = (torch.randn(shape, generator=gen) * 0.25).to(dtype).cuda()
    return f, (t.cuda() if t is not None else None), x


@requires_triton
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("m", [0, 1, 7, 16, 33, 129])
@pytest.mark.parametrize("transform", ["3d", "2d", None])
@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_triton_fused_quantize_matches_torch(fmt, dtype, transform, m, swizzle):
    f, t, x = _gpu_quantize_args(fmt, transform, (m, _K), dtype=dtype)
    c = _K // f["group_size"]
    ss = torch.tensor(f["scale_scale"], device="cuda")
    gs = torch.tensor(f["global_scale"], device="cuda")

    ref_packed, ref_scale = wush_triton_ops.wush_transform_quantize_torch(
        x,
        t,
        f["group_size"],
        f["scale_dtype"],
        f["scale_scale"],
        f["global_scale"],
        swizzle=swizzle,
    )

    packed, scale = wush_triton_ops.wush_transform_quantize_fp4(
        x, t, f["group_size"], fmt == "mxfp4", ss, gs, swizzle=swizzle
    )

    assert packed.dtype == torch.uint8 and packed.shape == (m, _K // 2)
    assert scale.dtype == f["scale_dtype"]
    scale_shape = (_round_up(m, 128), _round_up(c, 4)) if swizzle else (m, c)
    assert tuple(scale.shape) == scale_shape
    if m == 0:
        assert scale.numel() == 0
        return
    # Bit-exact codes and scales, and the same swizzled bytes as the torch path.
    assert torch.equal(packed, ref_packed)
    row_major = (
        wush_triton_ops.unswizzle_fp4_scales_torch(scale, m, c) if swizzle else scale
    )
    ref_row_major = (
        wush_triton_ops.unswizzle_fp4_scales_torch(ref_scale, m, c)
        if swizzle
        else ref_scale.reshape(m, c)
    )
    assert torch.equal(_view_u8(row_major), _view_u8(ref_row_major))
    if swizzle:
        assert torch.equal(_view_u8(scale), _view_u8(ref_scale))


@requires_triton
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_triton_fused_quantize_zero_group_and_asymmetric_transform(fmt):
    """Guard against MXFP4 subnormal flush-to-zero on all-zero groups and
    verify non-symmetric `T` computes `X @ T^T` (not `X @ T`)."""
    f = _FORMATS[fmt]
    g = f["group_size"]
    ss = torch.tensor(f["scale_scale"], device="cuda")
    gs = torch.tensor(f["global_scale"], device="cuda")

    # All-zero input must match torch bit-for-bit (no 0x77 from FTZ).
    x_zero = torch.zeros((16, 128), dtype=torch.bfloat16, device="cuda")
    ref_p, ref_s = wush_triton_ops.wush_transform_quantize_torch(
        x_zero, None, g, f["scale_dtype"], ss, gs, swizzle=True
    )
    got_p, got_s = wush_triton_ops.wush_transform_quantize_fp4(
        x_zero, None, g, fmt == "mxfp4", ss, gs, swizzle=True
    )
    assert torch.equal(got_p, ref_p)
    assert torch.equal(_view_u8(got_s), _view_u8(ref_s))

    # Strongly asymmetric transform catches any X @ T vs X @ T^T swap.
    gen = torch.Generator().manual_seed(91)
    t = (
        torch.randn((128 // g, g, g), generator=gen) * 0.3
        + torch.triu(torch.ones(g, g), diagonal=1) * 0.25
    ).to(device="cuda", dtype=torch.bfloat16)
    x = (torch.randn((17, 128), generator=gen) * 0.4).to(
        device="cuda", dtype=torch.bfloat16
    )
    ref_p, ref_s = wush_triton_ops.wush_transform_quantize_torch(
        x, t, g, f["scale_dtype"], ss, gs, swizzle=True
    )
    wrong_p, _ = wush_triton_ops.wush_transform_quantize_torch(
        x, t.transpose(-1, -2).contiguous(), g, f["scale_dtype"], ss, gs, swizzle=True
    )
    assert not torch.equal(ref_p, wrong_p)
    got_p, got_s = wush_triton_ops.wush_transform_quantize_fp4(
        x, t, g, fmt == "mxfp4", ss, gs, swizzle=True
    )
    assert torch.equal(got_p, ref_p)
    assert torch.equal(_view_u8(got_s), _view_u8(ref_s))


@requires_triton
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_triton_fused_quantize_accepts_3d_input(fmt, swizzle):
    f, t, x = _gpu_quantize_args(fmt, "3d", (2, 3, _K))
    ss = torch.tensor(f["scale_scale"], device="cuda")
    gs = torch.tensor(f["global_scale"], device="cuda")
    ref_packed, ref_scale = wush_triton_ops.wush_transform_quantize_torch(
        x,
        t,
        f["group_size"],
        f["scale_dtype"],
        f["scale_scale"],
        f["global_scale"],
        swizzle=swizzle,
    )
    packed, scale = wush_triton_ops.wush_transform_quantize_fp4(
        x, t, f["group_size"], fmt == "mxfp4", ss, gs, swizzle=swizzle
    )
    assert packed.shape == (6, _K // 2)
    assert torch.equal(packed, _view_u8(ref_packed).reshape(6, _K // 2))
    assert torch.equal(_view_u8(scale), _view_u8(ref_scale).reshape(scale.shape))


_GPU_K = 256
_GPU_M = 129
_GPU_KINDS = ["single", "gate_up_fused", "gate_up_split", "qkv_fused"]
# requested backend -> the GEMM backends `WushConfig.backend` may resolve to
_NATIVE_ALIASES = {
    "flashinfer": ("flashinfer_cute_dsl", "flashinfer_b12x", "flashinfer_cutlass"),
    "cutlass": ("cutlass",),
    "b12x": ("flashinfer_b12x", "b12x"),
}


def _native_cases() -> list:
    """`(fmt, requested, kind)` whose native GEMM backend exists on this GPU."""
    cases = []
    for fmt in _FORMAT_NAMES:
        for requested, aliases in _NATIVE_ALIASES.items():
            available = _is_blackwell and any(
                _backend_available(backend, fmt == "mxfp4") for backend in aliases
            )
            if available:
                cases += [pytest.param(fmt, requested, kind) for kind in _GPU_KINDS]
    return cases


def _gpu_case(
    kind,
    fmt,
    backend,
    with_bias,
    *,
    k: int = _GPU_K,
    n_single: int = 128,
    weight_global_scale: float = 0.5,
):
    """A loaded CUDA layer of `kind`, with its method, input and bias."""
    dtype = torch.bfloat16
    gen = torch.Generator().manual_seed(41)
    x = (torch.randn(_GPU_M, k, generator=gen) * 0.25).to(dtype).cuda()
    if kind == "single":
        sizes = [n_single]
        layer, method = _build(
            "replicated",
            n_single,
            dtype,
            k=k,
            config=WushConfig(backend=backend),
            device="cuda",
        )
        _load(
            layer,
            _make_checkpoint(
                fmt,
                n_single,
                dtype,
                k=k,
                weight_global_scale=weight_global_scale,
            ),
        )
    else:
        stacked = "qkv" if kind.startswith("qkv") else "gate_up"
        sizes = [k // 2, k // 4, k // 4] if stacked == "qkv" else [k // 8, k // 4]
        shards = _stacked_checkpoint(
            sizes, fmt, dtype, "3d", not kind.endswith("split"), k=k
        )
        layer, method = _build_stacked(
            stacked, dtype, k=k, config=WushConfig(backend=backend), device="cuda"
        )
        shard_ids = _QKV_SHARD_IDS if stacked == "qkv" else (0, 1)
        for shard_id, shard in zip(shard_ids, shards):
            _load(layer, shard, shard_id=shard_id)
    method.process_weights_after_loading(layer)
    bias = None
    if with_bias:
        bias = torch.cat(
            [(torch.randn(n, generator=gen) * 0.5).to(dtype) for n in sizes]
        ).cuda()
    return method, layer, x, bias


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize(("fmt", "requested", "kind"), _native_cases())
@requires_blackwell
def test_native_backend_matches_emulation(fmt, requested, kind, with_bias):
    emul_method, emul_layer, x, bias = _gpu_case(kind, fmt, "emulation", with_bias)
    method, layer, _, _ = _gpu_case(kind, fmt, requested, with_bias)
    assert emul_layer.wush_backend == "emulation"
    assert layer.wush_backend in _NATIVE_ALIASES[requested]
    # alpha = activation global scale * weight global scale of shard 0.
    w_gs = 0.25 if kind.endswith("split") else 0.5
    alpha = _FORMATS[fmt]["global_scale"] * w_gs
    assert layer.wush_shards[0].alpha.item() == pytest.approx(alpha)

    out = method.apply(layer, x, bias)
    assert out.dtype == x.dtype
    assert out.shape == x.shape[:-1] + (layer.wush_output_size_per_partition,)
    assert torch.isfinite(out).all()
    # Native FP4 GEMMs accumulate in fp32 directly from FP4 operands, whereas
    # emulation dequantizes both operands to bf16 before matmul (~1-2 bf16 ULP).
    torch.testing.assert_close(
        out, emul_method.apply(emul_layer, x, bias), rtol=2.5e-2, atol=1e-1
    )


@requires_blackwell
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_native_backend_non_aligned_and_mxfp4_alpha_one_ninth(fmt):
    """Verify non-aligned N/K padding+slicing and WUSH MXFP4 alpha = 1/9."""
    w_gs = 1.0 / 3.0 if fmt == "mxfp4" else 0.25
    emul_method, emul_layer, x, bias = _gpu_case(
        "single", fmt, "emulation", True, k=96, n_single=50, weight_global_scale=w_gs
    )
    method, layer, _, _ = _gpu_case(
        "single", fmt, "auto", True, k=96, n_single=50, weight_global_scale=w_gs
    )
    assert layer.wush_backend != "emulation"
    if fmt == "mxfp4":
        assert layer.wush_shards[0].alpha.item() == pytest.approx(1.0 / 9.0)
    out = method.apply(layer, x, bias)
    ref = emul_method.apply(emul_layer, x, bias)
    assert out.shape == (_GPU_M, 50) and out.dtype == x.dtype
    _assert_close(out, ref)


@requires_cuda
@pytest.mark.parametrize(
    "backend", ["emulation", pytest.param("auto", marks=requires_blackwell)]
)
@pytest.mark.parametrize("kind", ["single", "gate_up_split"])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_cuda_graph_capture_and_replay(fmt, kind, backend):
    method, layer, _, _ = _gpu_case(kind, fmt, backend, with_bias=False)
    static_x = torch.randn((4, _GPU_K), dtype=torch.bfloat16, device="cuda")
    method.apply(layer, static_x)  # warm-up launch before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = method.apply(layer, static_x)
    for seed in range(3):
        x = _randn((4, _GPU_K), torch.bfloat16, seed=70 + seed).cuda()
        static_x.copy_(x)
        graph.replay()
        _assert_close(static_out, method.apply(layer, x))


@requires_cuda
@pytest.mark.parametrize(
    "backend", ["emulation", pytest.param("auto", marks=requires_blackwell)]
)
@pytest.mark.parametrize("kind", ["single", "gate_up_split"])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_torch_compile_smoke(fmt, kind, backend):
    torch._dynamo.reset()
    method, layer, x, bias = _gpu_case(kind, fmt, backend, with_bias=True)
    eager = method.apply(layer, x, bias)
    _assert_close(torch.compile(method.apply, dynamic=False)(layer, x, bias), eager)
    torch._dynamo.reset()
    compiled_dyn = torch.compile(method.apply, dynamic=True)
    for m in (1, 16, 128):
        xm = x[:m]
        _assert_close(compiled_dyn(layer, xm, bias), method.apply(layer, xm, bias))


@requires_triton
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_custom_op_torch_compile_fullgraph(fmt):
    """Verify `torch.ops.vllm.wush_transform_quantize_fp4` traces fullgraph
    with accurate fake_impl across dynamic M values."""
    torch._dynamo.reset()
    f = _FORMATS[fmt]
    g = f["group_size"]
    is_mx = fmt == "mxfp4"
    t = _make_checkpoint(fmt, _N, torch.bfloat16, k=_GPU_K, transform="3d")[
        "transform"
    ].cuda()
    ss = torch.tensor(f["scale_scale"], device="cuda")
    gs = torch.tensor(f["global_scale"], device="cuda")

    def fn(x_in: torch.Tensor):
        return torch.ops.vllm.wush_transform_quantize_fp4(
            x_in, t, g, is_mx, ss, gs, True
        )

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 16, 128):
        xm = _randn((m, _GPU_K), torch.bfloat16, seed=m + 100).cuda()
        p_c, s_c = compiled(xm)
        p_e, s_e = fn(xm)
        assert torch.equal(p_c, p_e)
        assert torch.equal(_view_u8(s_c), _view_u8(s_e))


@requires_triton
@pytest.mark.parametrize("swizzle", [False, True])
def test_triton_nvfp4_hw_fp8_overflow_and_large_shape_heuristics(swizzle):
    """Guard native E4M3FN scale clamping (> 448.0 -> 0x7e, never NaN 0x7f)
    and verify both tile_m=32 and tile_m=16 heuristic branches."""
    ss = torch.tensor(6.0, dtype=torch.float32, device="cuda")
    gs = torch.tensor(0.01, dtype=torch.float32, device="cuda")
    x = torch.zeros((130, 128), dtype=torch.bfloat16, device="cuda")
    x[0, :16] = 50.0  # amax / (ss * gs) = 833.3 > 448.0
    x[0, 32:48] = 1e-4  # subnormal E4M3 scale
    x[1:] = _randn((129, 128), torch.bfloat16, seed=131).cuda() * 5.0

    q_got, s_got = wush_triton_ops.wush_transform_quantize_fp4(
        x, None, 16, False, ss, gs, swizzle=swizzle
    )
    q_ref, s_ref = wush_triton_ops.wush_transform_quantize_torch(
        x, None, 16, torch.float8_e4m3fn, ss, gs, swizzle=swizzle
    )
    assert torch.equal(_view_u8(s_got), _view_u8(s_ref))
    assert _view_u8(s_got)[0, 0].item() == 0x7E
    # Mask out the all-zero group (row 0, cols 16:32) whose scale is 0.0.
    q_got_nz, q_ref_nz = q_got.clone(), q_ref.clone()
    q_got_nz[0, 8:16] = 0
    q_ref_nz[0, 8:16] = 0
    assert torch.equal(q_got_nz, q_ref_nz)

    # Exercise both tile_m=32 (M=512, K=4096) and tile_m=16 (M=1024, K=8192).
    for m, k in ((512, 4096), (1024, 8192)):
        for fmt in _FORMAT_NAMES:
            f = _FORMATS[fmt]
            g = f["group_size"]
            xm = (_randn((m, k), torch.bfloat16, seed=m + k) * 0.25).cuda()
            tm = (_randn((k // g, g, g), torch.bfloat16, seed=k) * 0.2).cuda()
            s_t = torch.tensor(f["scale_scale"], device="cuda")
            g_t = torch.tensor(f["global_scale"], device="cuda")
            q_g, s_g = wush_triton_ops.wush_transform_quantize_fp4(
                xm, tm, g, fmt == "mxfp4", s_t, g_t, swizzle=True
            )
            q_r, s_r = wush_triton_ops.wush_transform_quantize_torch(
                xm, tm, g, f["scale_dtype"], s_t, g_t, swizzle=True
            )
            assert torch.equal(_view_u8(s_g), _view_u8(s_r))
            dq_g = wush_triton_ops.wush_dequantize_fp4_torch(
                q_g,
                wush_triton_ops.unswizzle_fp4_scales_torch(s_g, m, k // g),
                g_t,
                torch.float32,
            )
            dq_r = wush_triton_ops.wush_dequantize_fp4_torch(
                q_r,
                wush_triton_ops.unswizzle_fp4_scales_torch(s_r, m, k // g),
                g_t,
                torch.float32,
            )
            assert ((dq_g - dq_r).norm() / dq_r.norm()).item() < 1e-3


@requires_triton
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("m", [0, 1, 7, 16, 129])
@pytest.mark.parametrize("transform", ["3d", "2d", None])
@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_triton_fused_silu_and_mul_matches_unfused(fmt, dtype, transform, m, swizzle):
    f, t, _ = _gpu_quantize_args(fmt, transform, (max(m, 1), _K), dtype=dtype)
    gen = torch.Generator().manual_seed(141 + m)
    x2 = (torch.randn((m, 2 * _K), generator=gen) * 0.25).to(dtype).cuda()
    ss = torch.tensor(f["scale_scale"], device="cuda")
    gs = torch.tensor(f["global_scale"], device="cuda")

    q_got, s_got = wush_triton_ops.wush_silu_and_mul_transform_quantize_fp4(
        x2, t, f["group_size"], fmt == "mxfp4", ss, gs, swizzle=swizzle
    )
    h_ref = torch.nn.functional.silu(x2[:, :_K]) * x2[:, _K:]
    q_ref, s_ref = wush_triton_ops.wush_transform_quantize_fp4(
        h_ref, t, f["group_size"], fmt == "mxfp4", ss, gs, swizzle=swizzle
    )
    assert q_got.shape == q_ref.shape and s_got.shape == s_ref.shape
    if m > 0:
        assert torch.equal(q_got, q_ref)
        assert torch.equal(_view_u8(s_got), _view_u8(s_ref))


@requires_triton
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("with_weight", [False, True])
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("m", [0, 1, 16, 129])
@pytest.mark.parametrize("dtype", _ACT_DTYPES)
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_triton_fused_rms_norm_matches_unfused(
    fmt, dtype, m, swizzle, with_weight, with_residual
):
    f, t, x = _gpu_quantize_args(fmt, "3d", (m, _K), dtype=dtype)
    g = f["group_size"]
    c = _K // g
    eps = 1e-6
    ss = torch.tensor(f["scale_scale"], device="cuda")
    gs = torch.tensor(f["global_scale"], device="cuda")
    w = (
        (torch.ones(_K) + 0.1 * _randn((_K,), torch.float32, seed=151)).to(dtype).cuda()
        if with_weight
        else None
    )

    if with_residual:
        res = (_randn((m, _K), dtype, seed=152) * 0.25).cuda()
        q_got, s_got, r_got = (
            wush_triton_ops.wush_fused_add_rms_norm_transform_quantize_fp4(
                x, res, w, eps, t, g, fmt == "mxfp4", ss, gs, swizzle=swizzle
            )
        )
        res_ref = (x.float() + res.float()).to(dtype)
        assert r_got.shape == res_ref.shape and r_got.dtype == res_ref.dtype
        if m > 0:
            assert torch.equal(r_got, res_ref)
        h_in = res_ref
    else:
        q_got, s_got = wush_triton_ops.wush_rms_norm_transform_quantize_fp4(
            x, w, eps, t, g, fmt == "mxfp4", ss, gs, swizzle=swizzle
        )
        h_in = x

    xf = h_in.float()
    norm_ref = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        norm_ref = norm_ref * w.float()
    q_ref, s_ref = wush_triton_ops.wush_transform_quantize_fp4(
        norm_ref.to(dtype), t, g, fmt == "mxfp4", ss, gs, swizzle=swizzle
    )
    assert q_got.shape == q_ref.shape and s_got.shape == s_ref.shape
    if m == 0:
        return
    s_got_rm = (
        wush_triton_ops.unswizzle_fp4_scales_torch(s_got, m, c) if swizzle else s_got
    )
    s_ref_rm = (
        wush_triton_ops.unswizzle_fp4_scales_torch(s_ref, m, c) if swizzle else s_ref
    )
    dq_got = wush_triton_ops.wush_dequantize_fp4_torch(
        q_got, s_got_rm, gs, torch.float32
    )
    dq_ref = wush_triton_ops.wush_dequantize_fp4_torch(
        q_ref, s_ref_rm, gs, torch.float32
    )
    cos = torch.nn.functional.cosine_similarity(
        dq_got.flatten(), dq_ref.flatten(), dim=0
    ).item()
    assert cos > 0.999


@requires_triton
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_fused_upstream_ops_cuda_graph_and_compile(fmt):
    """Verify fused SiLU*Mul and RMSNorm WUSH custom ops capture in CUDA Graph
    and trace fullgraph with dynamic M."""
    torch._dynamo.reset()
    f = _FORMATS[fmt]
    g = f["group_size"]
    is_mx = fmt == "mxfp4"
    t = _make_checkpoint(fmt, _N, torch.bfloat16, k=_GPU_K, transform="3d")[
        "transform"
    ].cuda()
    w = torch.ones(_GPU_K, dtype=torch.bfloat16, device="cuda")
    ss = torch.tensor(f["scale_scale"], device="cuda")
    gs = torch.tensor(f["global_scale"], device="cuda")

    def fn(x_in, res_in, x2_in):
        q1, s1 = torch.ops.vllm.wush_rms_norm_transform_quantize_fp4(
            x_in, w, 1e-6, t, g, is_mx, ss, gs, True
        )
        q2, s2, r2 = torch.ops.vllm.wush_fused_add_rms_norm_transform_quantize_fp4(
            x_in, res_in, w, 1e-6, t, g, is_mx, ss, gs, True
        )
        q3, s3 = torch.ops.vllm.wush_silu_and_mul_transform_quantize_fp4(
            x2_in, t, g, is_mx, ss, gs, True
        )
        return q1, s1, q2, s2, r2, q3, s3

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 16, 129):
        xm = _randn((m, _GPU_K), torch.bfloat16, seed=200 + m).cuda()
        rm = _randn((m, _GPU_K), torch.bfloat16, seed=300 + m).cuda()
        x2m = _randn((m, 2 * _GPU_K), torch.bfloat16, seed=400 + m).cuda()
        for a, b in zip(compiled(xm, rm, x2m), fn(xm, rm, x2m)):
            assert torch.equal(
                _view_u8(a) if a.element_size() == 1 else a,
                _view_u8(b) if b.element_size() == 1 else b,
            )

    # CUDA graph capture and multi-replay
    sx = _randn((16, _GPU_K), torch.bfloat16, seed=500).cuda()
    sr = _randn((16, _GPU_K), torch.bfloat16, seed=501).cuda()
    sx2 = _randn((16, 2 * _GPU_K), torch.bfloat16, seed=502).cuda()
    fn(sx, sr, sx2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = fn(sx, sr, sx2)
    for seed in range(2):
        nx = _randn((16, _GPU_K), torch.bfloat16, seed=510 + seed).cuda()
        nr = _randn((16, _GPU_K), torch.bfloat16, seed=520 + seed).cuda()
        nx2 = _randn((16, 2 * _GPU_K), torch.bfloat16, seed=530 + seed).cuda()
        sx.copy_(nx)
        sr.copy_(nr)
        sx2.copy_(nx2)
        graph.replay()
        for a, b in zip(outs, fn(nx, nr, nx2)):
            assert torch.equal(
                _view_u8(a) if a.element_size() == 1 else a,
                _view_u8(b) if b.element_size() == 1 else b,
            )


@requires_triton
@pytest.mark.parametrize("custom_ops", [["none"], ["none", "+silu_and_mul"]])
@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
def test_wush_compilation_fusion_passes(fmt, custom_ops):
    """Verify RMSNormQuantFusionPass and ActivationQuantFusionPass fuse
    single-consumer WUSH layers and skip multi-shard unfused layers."""
    from tests.compile.backend import TestBackend
    from vllm.compilation.passes.fusion.act_quant_fusion import (
        ActivationQuantFusionPass,
    )
    from vllm.compilation.passes.fusion.rms_quant_fusion import (
        RMSNormQuantFusionPass,
    )
    from vllm.compilation.passes.ir.inplace_functionalization import (
        VllmIRInplaceFunctionalizationPass,
    )
    from vllm.compilation.passes.utility.noop_elimination import (
        NoOpEliminationPass,
    )
    from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass
    from vllm.config import (
        CompilationConfig,
        CompilationMode,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm

    torch._dynamo.reset()
    f = _FORMATS[fmt]
    g = f["group_size"]
    is_mx = fmt == "mxfp4"
    k = _GPU_K
    dtype = torch.bfloat16

    class _Block(torch.nn.Module):
        def __init__(self, t, ss, gs):
            super().__init__()
            self.norm1 = RMSNorm(k, eps=1e-6)
            self.norm2 = RMSNorm(k, eps=1e-6)
            self.act = SiluAndMul()
            self.register_buffer("t", t)
            self.register_buffer("ss", ss)
            self.register_buffer("gs", gs)

        def forward(self, x, res, x2):
            h1 = self.norm1(x)
            q1, s1 = wush_triton_ops.wush_transform_quantize_fp4(
                h1.reshape(-1, h1.shape[-1]), self.t, g, is_mx, self.ss, self.gs, True
            )
            h2, res2 = self.norm2(x, res)
            q2, s2 = wush_triton_ops.wush_transform_quantize_fp4(
                h2.reshape(-1, h2.shape[-1]), self.t, g, is_mx, self.ss, self.gs, True
            )
            h3 = self.act(x2)
            q3, s3 = wush_triton_ops.wush_transform_quantize_fp4(
                h3.reshape(-1, h3.shape[-1]), self.t, g, is_mx, self.ss, self.gs, True
            )
            return q1, s1, q2, s2, res2, q3, s3

    class _UnfusedMultiShard(torch.nn.Module):
        def __init__(self, t1, t2, ss, gs):
            super().__init__()
            self.norm = RMSNorm(k, eps=1e-6)
            self.register_buffer("t1", t1)
            self.register_buffer("t2", t2)
            self.register_buffer("ss", ss)
            self.register_buffer("gs", gs)

        def forward(self, x, res):
            h, res2 = self.norm(x, res)
            q1, s1 = wush_triton_ops.wush_transform_quantize_fp4(
                h, self.t1, g, is_mx, self.ss, self.gs, True
            )
            q2, s2 = wush_triton_ops.wush_transform_quantize_fp4(
                h, self.t2, g, is_mx, self.ss, self.gs, True
            )
            return q1, s1, q2, s2, res2

    cfg = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=custom_ops,
            backend="eager",
            pass_config=PassConfig(
                fuse_norm_quant=True, fuse_act_quant=True, eliminate_noops=True
            ),
        )
    )
    with (
        set_default_torch_dtype(dtype),
        set_current_vllm_config(cfg, check_compile=False),
    ):
        rms_pass = RMSNormQuantFusionPass(cfg)
        act_pass = ActivationQuantFusionPass(cfg)
        backend = TestBackend(
            VllmIRInplaceFunctionalizationPass(cfg),
            NoOpEliminationPass(cfg),
            rms_pass,
            act_pass,
            PostCleanupPass(cfg),
        )
        t = (_randn((k // g, g, g), dtype, seed=601) * 0.2).cuda()
        ss = torch.tensor(f["scale_scale"], device="cuda")
        gs = torch.tensor(f["global_scale"], device="cuda")
        mod = _Block(t, ss, gs).cuda().to(dtype)
        x = (_randn((16, k), dtype, seed=602) * 0.25).cuda()
        res = (_randn((16, k), dtype, seed=603) * 0.25).cuda()
        x2 = (_randn((16, 2 * k), dtype, seed=604) * 0.25).cuda()

        ref = mod(x.clone(), res.clone(), x2.clone())
        got = torch.compile(mod, backend=backend)(x.clone(), res.clone(), x2.clone())
        assert rms_pass.matched_count == 2
        assert act_pass.matched_count == 1
        assert torch.equal(got[4], ref[4])
        assert torch.equal(got[5], ref[5])
        assert torch.equal(_view_u8(got[6]), _view_u8(ref[6]))

        # Multi-shard unfused layer shares `h` across shards -> must NOT fuse.
        rms_pass_unfused = RMSNormQuantFusionPass(cfg)
        backend_unfused = TestBackend(
            VllmIRInplaceFunctionalizationPass(cfg),
            NoOpEliminationPass(cfg),
            rms_pass_unfused,
            PostCleanupPass(cfg),
        )
        t2 = (_randn((k // g, g, g), dtype, seed=605) * 0.2).cuda()
        unfused = _UnfusedMultiShard(t, t2, ss, gs).cuda().to(dtype)
        torch.compile(unfused, backend=backend_unfused)(x.clone(), res.clone())
        assert rms_pass_unfused.matched_count == 0


@pytest.mark.parametrize("fmt", _FORMAT_NAMES)
@pytest.mark.parametrize("backend", ["emulation", "auto"])
@pytest.mark.parametrize("k", [128, 160])
@requires_blackwell
def test_dequantize_weight_for_mla(fmt, backend, k):
    """`get_and_maybe_dequant_weights` undoes the WUSH basis (`W_eff = W_q @ T^T`)."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    dtype = torch.bfloat16
    n = 96  # non-multiple of 128 to exercise padding slice too
    g = _FORMATS[fmt]["group_size"]
    gen = torch.Generator().manual_seed(707)
    # Asymmetric T catches any T vs T^T transpose error.
    t = (
        torch.randn((k // g, g, g), generator=gen) * 0.2
        + torch.triu(torch.ones(g, g), diagonal=1) * 0.15
    ).to(dtype)
    ckpt = _make_checkpoint(fmt, n, dtype, k=k, weight_global_scale=0.5)
    ckpt["transform"] = t
    layer, method = _build(
        "replicated",
        n,
        dtype,
        k=k,
        config=WushConfig(backend=backend),
        device="cuda",
    )
    _load(layer, ckpt)
    method.process_weights_after_loading(layer)

    w_eff = get_and_maybe_dequant_weights(layer, out_dtype=torch.float32)
    assert w_eff.shape == (n, k)
    assert w_eff.dtype == torch.float32
    assert torch.isfinite(w_eff).all()

    w_q = wush_triton_ops.wush_dequantize_fp4_torch(
        ckpt["e2m1"].cuda(),
        ckpt["scale_quant"].cuda(),
        ckpt["weight_global_scale"],
        torch.float32,
    )
    x = (torch.randn((11, k), generator=gen) * 0.3).cuda()
    x_t = wush_triton_ops.wush_block_transform_torch(x, t.cuda().float())
    ref = x_t @ w_q.t()
    got = x @ w_eff.t()
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_get_and_maybe_dequant_weights_unquantized_regression():
    """UnquantizedLinearMethod inherits QuantizeMethodBase.dequantize_weight(layer)
    (without out_dtype); get_and_maybe_dequant_weights must not intercept it."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    layer = torch.nn.Module()
    layer.quant_method = UnquantizedLinearMethod()
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    got = get_and_maybe_dequant_weights(layer, out_dtype=torch.float32)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, w.float())
