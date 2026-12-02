# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WUSH online block transform fused with MXFP4 / NVFP4 dynamic quantization.

The `*_torch` functions are device-agnostic and bit-exact with the WUSH
reference implementation (`quantize_fp4.py`, `block_transform.py` and
`triton_kernels/fp4mm.py:to_blocked_torch`):

* `wush_block_transform_torch`: per block `Y = X @ T^T` in fp32, rounded back
  to the input dtype (`apply_block_transform`, `is_inverse_transpose=False`).
* `wush_quantize_fp4_torch`: round-to-nearest-even E2M1 + per-group
  E8M0 / E4M3 scale (`rtn_xxfp4`, `high_dtype=torch.float32`).
* `swizzle_fp4_scales_torch` / `unswizzle_fp4_scales_torch`: the CUTLASS /
  FlashInfer 128x4 block-scale layout and its inverse.

`wush_transform_quantize_fp4` is the serving entry point. On CUDA with Triton it
runs one fused kernel (transform, quantize, pack and swizzled scale store, with
the scale padding written in the same launch); otherwise it falls back to the
torch composition above.
"""

import functools

import torch
from torch.nn import functional as F

from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

# Sorted E2M1 grid (the `rtn_e2m1` bucketize boundaries), the code of each grid
# point and the grid value of each 4-bit code (sign << 3 | magnitude).
_E2M1_GRID = (
    -6.0,
    -4.0,
    -3.0,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,  # noqa: E501
)
_E2M1_CODE_OF_GRID = (15, 14, 13, 12, 11, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7)
_E2M1_VALUE_OF_CODE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,  # noqa: E501
)


def _select_kernel_config(m: int, k: int) -> tuple[int, int, int, int]:
    """Choose `(tile_m, width, num_warps, num_stages)` for `(m, k)`.

    `width` is always a multiple of `4 * G` (128 for MXFP4, 64 for NVFP4) so
    that padded scale columns split into whole programs. Smaller `width=128`
    and `num_stages=2` reduce register pressure and raise SM occupancy on
    Blackwell; `tile_m=32` halves transform reloads on prefill (`m >= 256`).
    """
    return (32 if m >= 256 else 16), 128, 4, 2


@functools.cache
def _e2m1_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Cached so CUDA graph capture never allocates host-side constants.
    grid = torch.as_tensor(_E2M1_GRID, dtype=torch.float32, device=device)
    code = torch.as_tensor(_E2M1_CODE_OF_GRID, dtype=torch.uint8, device=device)
    return grid, code


@functools.cache
def _e2m1_values(device: torch.device) -> torch.Tensor:
    return torch.as_tensor(_E2M1_VALUE_OF_CODE, dtype=torch.float32, device=device)


def _as_scalar_tensor(
    value: torch.Tensor | float, device: torch.device
) -> torch.Tensor | float:
    """View `value` as an fp32 tensor on `device` without any host sync."""
    if not isinstance(value, torch.Tensor):
        return value
    if value.ndim > 0 and value.numel() == 1:
        value = value.reshape(())
    return value.to(dtype=torch.float32, device=device)


def _view_u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def wush_block_transform_torch(
    x: torch.Tensor, transform: torch.Tensor
) -> torch.Tensor:
    """Apply the WUSH block transform `Y = X @ T^T` in fp32.

    Args:
        x: `(..., K)` bf16 / fp16 / fp32 activations.
        transform: `(K // G, G, G)` per-block matrices or a `(G, G)` matrix
            shared by all `K // G` blocks.

    Returns:
        `(..., K)` tensor in `x.dtype`, computed in fp32 and rounded back.

    """
    size = transform.size(-1)
    if transform.ndim == 2:
        transform = transform.unsqueeze(0)
    x_groups = x.to(torch.float32).unflatten(-1, (-1, size))
    y = torch.einsum("...gji,...mgi->...mgj", transform.to(torch.float32), x_groups)
    return y.flatten(-2).to(x.dtype).contiguous()


def _rtn_e2m1_even_packed(
    x: torch.Tensor, grid: torch.Tensor, code: torch.Tensor
) -> torch.Tensor:
    idx = torch.bucketize(x, grid, right=False)
    lo, hi = (idx - 1).clamp(min=0, max=15), idx.clamp(min=0, max=15)
    value_lo, value_hi = grid[lo], grid[hi]
    pick_hi_eq = code[hi] % 2 == 0
    pick_hi = (value_hi - x < x - value_lo) | (
        (value_hi - x == x - value_lo) & pick_hi_eq
    )
    picked = torch.where(pick_hi, hi, lo)
    picked = torch.where(grid[picked] == 0, torch.where(x.signbit(), 7, 8), picked)
    picked = code[picked]
    return ((picked[..., 1::2] & 0xF) << 4) | (picked[..., ::2] & 0xF)


def wush_quantize_fp4_torch(
    x: torch.Tensor,
    group_size: int,
    scale_dtype: torch.dtype,
    scale_scale: torch.Tensor | float,
    global_scale: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `(..., K)` to E2M1 codes + per-group scale (round to even).

    Bit-exact with `quantize_fp4.rtn_xxfp4` (`fp4_rounding_mode='even'`,
    `high_dtype=torch.float32`).

    Args:
        x: `(..., K)` activations, `K` a multiple of `group_size`.
        group_size: elements per scale group (32 for MXFP4, 16 for NVFP4).
        scale_dtype: `torch.float8_e8m0fnu` or `torch.float8_e4m3fn`.
        scale_scale: clipping factor, a 0-d / 1-element tensor or a float.
        global_scale: global scale, a 0-d / 1-element tensor or a float.

    Returns:
        A `(packed_u8, scale_row_major)` tuple: `uint8` `(..., K // 2)` with
        the even element in the low nibble, and `scale_dtype` `(..., K // G)`.

    """
    k = x.size(-1)
    assert k % group_size == 0, "K must be a multiple of group_size"
    scale_scale = _as_scalar_tensor(scale_scale, x.device)
    global_scale = _as_scalar_tensor(global_scale, x.device)
    grid, code = _e2m1_tables(x.device)
    x_groups = x.to(torch.float32).unflatten(-1, (-1, group_size))
    amax = x_groups.abs().amax(dim=-1, keepdim=True)
    scale = amax / (scale_scale * global_scale)
    info = torch.finfo(scale_dtype)
    scale_q = scale.clamp(min=info.min, max=info.max).to(scale_dtype)
    x_scaled = x_groups / (scale_q.to(torch.float32) * global_scale)
    packed = _rtn_e2m1_even_packed(x_scaled, grid, code)
    return packed.flatten(-2), scale_q[..., 0]


def wush_dequantize_fp4_torch(
    packed_u8: torch.Tensor,
    scale_row_major: torch.Tensor,
    global_scale: torch.Tensor | float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed E2M1 codes with per-group scales, in fp32.

    Bit-exact with `quantize_fp4.dequant_xxfp4` at `high_dtype=torch.float32`.

    Args:
        packed_u8: `(..., K // 2)` `uint8` or `float4_e2m1fn_x2` codes.
        scale_row_major: `(..., K // G)` scales in their storage dtype.
        global_scale: global scale, a 0-d / 1-element tensor or a float.
        out_dtype: output dtype (bf16 / fp16 / fp32).

    Returns:
        `(..., K)` tensor in `out_dtype`.

    """
    packed = _view_u8(packed_u8)
    n_groups = scale_row_major.size(-1)
    half_g = packed.size(-1) // n_groups
    codes = torch.stack([packed & 0xF, (packed >> 4) & 0xF], dim=-1).flatten(
        start_dim=-2
    )
    values = _e2m1_values(packed.device)[codes.to(torch.int64)]
    global_scale = _as_scalar_tensor(global_scale, packed.device)
    scale = scale_row_major.to(torch.float32)[..., None]
    x = values.unflatten(-1, (n_groups, 2 * half_g)) * (scale * global_scale)
    return x.flatten(-2).to(out_dtype)


def swizzle_fp4_scales_torch(scale_row_major: torch.Tensor) -> torch.Tensor:
    """Zero-pad and permute row-major block scales to the 128x4 layout.

    Byte for row `r` / column `c` lands at
    `((r // 128) * (S // 4) + c // 4) * 512 + (r % 32) * 16 +
    ((r % 128) // 32) * 4 + (c % 4)`, bit-identical to `fp4mm.to_blocked_torch`.

    Args:
        scale_row_major: `(M, S)` `float8_e4m3fn` / `float8_e8m0fnu` scales.

    Returns:
        Contiguous 2D `(round_up(M, 128), round_up(S, 4))` in the same dtype.

    """
    assert scale_row_major.ndim == 2, "scales must be 2D (rows, cols)"
    rows, cols = scale_row_major.shape
    padded_rows, padded_cols = round_up(rows, 128), round_up(cols, 4)
    padded = F.pad(
        _view_u8(scale_row_major.contiguous()),
        (0, padded_cols - cols, 0, padded_rows - rows),
    )
    nrb, ncb = padded_rows // 128, padded_cols // 4
    # rows -> (r // 32, r % 32), cols -> (c // 4, c % 4); tile order (r%32, r//32)
    rearranged = (
        padded.unflatten(0, (nrb, 4, 32)).unflatten(-1, (ncb, 4)).transpose(1, 3)
    )
    return (
        rearranged.flatten()
        .view(dtype=scale_row_major.dtype)
        .reshape(padded_rows, padded_cols)
    )


def unswizzle_fp4_scales_torch(
    scale_swizzled: torch.Tensor, n_rows: int, n_cols: int
) -> torch.Tensor:
    """Inverse of `swizzle_fp4_scales_torch`.

    Args:
        scale_swizzled: `(round_up(n_rows, 128), round_up(n_cols, 4))` (or its
            flat view) in the swizzled 128x4 layout.
        n_rows: rows of the original row-major scales.
        n_cols: columns of the original row-major scales.

    Returns:
        Contiguous `(n_rows, n_cols)` row-major tensor in the same dtype.

    """
    padded_rows, padded_cols = round_up(n_rows, 128), round_up(n_cols, 4)
    assert scale_swizzled.numel() == padded_rows * padded_cols, (
        f"swizzled scale of shape {tuple(scale_swizzled.shape)} cannot hold "
        f"({n_rows}, {n_cols})"
    )
    if scale_swizzled.ndim == 2:
        assert scale_swizzled.shape == (padded_rows, padded_cols)
    nrb, ncb = padded_rows // 128, padded_cols // 4
    padded = (
        scale_swizzled.reshape(-1)
        .reshape(nrb, ncb, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded_rows, padded_cols)
    )
    return padded[:n_rows, :n_cols].contiguous()


def wush_transform_quantize_torch(
    x: torch.Tensor,
    transform: torch.Tensor | None,
    group_size: int,
    scale_dtype: torch.dtype,
    scale_scale: torch.Tensor | float,
    global_scale: torch.Tensor | float,
    swizzle: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block transform followed by FP4 quantization, in torch.

    Args:
        x: `(..., K)` activations (the leading dims flatten to `M` rows).
        transform: `(K // G, G, G)`, `(G, G)` or `None` (no transform).
        group_size: elements per scale group, equal to the block size `G`.
        scale_dtype: `torch.float8_e8m0fnu` or `torch.float8_e4m3fn`.
        scale_scale: clipping factor, a 0-d / 1-element tensor or a float.
        global_scale: global scale, a 0-d / 1-element tensor or a float.
        swizzle: write the scales in the 128x4 layout.

    Returns:
        A `(packed_u8, scale)` tuple: `uint8` `(..., K // 2)` codes, and the
        scales either swizzled `(round_up(M, 128), round_up(K // G, 4))` or
        row-major `(..., K // G)` in `scale_dtype`.

    """
    if transform is not None:
        x = wush_block_transform_torch(x, transform)
    packed, scale = wush_quantize_fp4_torch(
        x, group_size, scale_dtype, scale_scale, global_scale
    )
    if swizzle:
        scale = swizzle_fp4_scales_torch(scale.reshape(-1, scale.size(-1)))
    return packed, scale


def pad_fp4_weight_and_scales(
    weight_u8: torch.Tensor,
    scale_row_major: torch.Tensor,
    group_size: int,
    align_n: int,
    align_k: int,
    swizzle: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad packed FP4 weights and their row-major scales.

    Args:
        weight_u8: `(N, K // 2)` `uint8` (or `float4_e2m1fn_x2`) packed codes.
        scale_row_major: `(N, K // G)` scales in their storage dtype.
        group_size: elements per scale group.
        align_n: `N` is padded up to a multiple of this.
        align_k: `K` is padded up to a multiple of this (a multiple of
            `group_size`).
        swizzle: return the padded scales in the 128x4 layout.

    Returns:
        A `(weight_padded_u8, scale_out)` tuple: `uint8`
        `(round_up(N, align_n), round_up(K, align_k) // 2)` and the padded
        scales, swizzled or `(round_up(N, align_n), round_up(K, align_k) // G)`
        row-major.

    """
    n, k_half = weight_u8.shape
    k = 2 * k_half
    assert scale_row_major.shape == (n, k // group_size)
    n_pad, k_pad = round_up(n, align_n), round_up(k, align_k)
    assert k_pad % group_size == 0, "align_k must be a multiple of group_size"
    orig_scale_dtype = scale_row_major.dtype
    weight_u8, scale_row_major = _view_u8(weight_u8), _view_u8(scale_row_major)
    if n_pad != n or k_pad != k:
        weight_u8 = F.pad(weight_u8, (0, (k_pad - k) // 2, 0, n_pad - n))
        scale_row_major = F.pad(
            scale_row_major, (0, (k_pad - k) // group_size, 0, n_pad - n)
        )
    if swizzle:
        return weight_u8, swizzle_fp4_scales_torch(
            scale_row_major.view(dtype=orig_scale_dtype)
        )
    return weight_u8, scale_row_major.view(dtype=orig_scale_dtype).contiguous()


if HAS_TRITON:

    @functools.cache
    def _device_capability(device_index: int) -> tuple[int, int]:
        return torch.cuda.get_device_capability(device_index)

    @triton.jit
    def _to_e8m0(v):
        # Nearest power of two (tie up) via a mantissa-MSB carry into the exponent.
        vf = v.to(tl.float32)
        bits = vf.to(tl.uint32, bitcast=True)
        norm = tl.minimum(((bits + 0x00400000) >> 23) & 0xFF, 254)
        sub = ((bits >> 23) & 0xFF) == 0
        byte = tl.where(sub, (bits >= 0x00600000).to(tl.uint32), norm)
        return tl.where(vf != vf, 255, byte).to(tl.uint8)

    @triton.jit
    def _from_e8m0(scale_q8, ACC: tl.constexpr):
        # Bitcast avoids `ex2.approx.ftz.f32` flushing scale_q8 == 0 (2^-127).
        u = scale_q8.to(tl.uint32)
        bits = tl.where(
            u == 0,
            0x00400000,
            tl.where(u == 255, 0x7FC00000, u << 23),
        )
        return bits.to(tl.float32, bitcast=True).to(ACC)

    @triton.jit
    def _e4m3_decode_mag(byte):
        b = byte.to(tl.int32) & 0x7F
        ef = (b >> 3) & 0xF
        m = (b & 0x7).to(tl.float32)
        normal = (1.0 + m * 0.125) * (ef - 7).to(tl.float32).exp2()
        nan = float("nan")
        return tl.where(b == 0x7F, nan, tl.where(ef >= 1, normal, m * 0.001953125))

    @triton.jit
    def _e4m3_trunc_byte(af):
        mag = af.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        e = (mag >> 23).to(tl.int32) - 127
        m = (mag & 0x7FFFFF).to(tl.int32)
        e4 = e + 7
        m3 = m >> 20
        byte = tl.where(e4 >= 1, ((e4 & 0xF) << 3) | m3, ((1 << 23) | m) >> (14 - e))
        byte = tl.where((e4 > 15) | ((e4 == 15) & (m3 == 7)), 0x7E, byte)
        return byte.to(tl.int8)

    @triton.jit
    def _to_e4m3(v):
        # Round-to-nearest-even e4m3fn byte built from integers (no fp8 value).
        vf = v.to(tl.float32)
        sign = (vf.to(tl.int32, bitcast=True) >> 31).to(tl.int8) << 7
        af = vf.abs()
        lo = _e4m3_trunc_byte(af)
        up = lo + 1
        lo_f, up_f = _e4m3_decode_mag(lo), _e4m3_decode_mag(up)
        dlo, dup = (af - lo_f).abs(), (af - up_f).abs()
        pick_up = (up_f == up_f) & ((dup < dlo) | ((dup == dlo) & ((lo & 1) == 1)))
        byte = tl.where(pick_up, up, lo) | sign
        return tl.where(vf != vf, tl.full(af.shape, 0x7F, tl.int8), byte)

    @triton.jit
    def _from_e4m3(byte, ACC: tl.constexpr):
        mag = _e4m3_decode_mag(byte).to(ACC)
        val = mag * tl.where((byte >> 7) != 0, -1.0, 1.0)
        nan = float("nan")
        return tl.where((byte & 0x7F) == 0x7F, nan, val)

    @triton.jit
    def _quant_group(x, gs, ss, valid_row, S_DTYPE: tl.constexpr, ACC: tl.constexpr):
        # Per-group AbsMax scale -> xs = x / (scale_q * gs), the decoded scale
        # and its storage byte / fp8 value.
        amax = x.abs().reduce(axis=-1, combine_fn=_amax_nan, keep_dims=True)
        # Avoid SM120 div.rn.f32 slow-path branch on 0.0 numerators/subnormal
        # denominators in masked padding rows (and all-zero MXFP4 groups).
        safe_amax = tl.where(valid_row, amax, 1.0)
        v = tldevice.div_rn(safe_amax, ss * gs)
        if tl.uint8 == S_DTYPE:
            scale_q8 = _to_e8m0(v)
            scale_q = _from_e8m0(scale_q8, ACC)
        elif tl.int8 == S_DTYPE:
            scale_q8 = _to_e4m3(v)
            scale_q = _from_e4m3(scale_q8, ACC)
        else:
            vf = v.to(tl.float32)
            # Clamp finite overflow to E4M3FN max (448.0) instead of NaN (0x7F).
            scale_q8 = tl.where(vf > 448.0, 448.0, vf).to(S_DTYPE)
            scale_q = scale_q8.to(tl.float32).to(ACC)
        denom = scale_q * gs
        safe_x = tl.where(valid_row, x, 1.0)
        if tl.uint8 == S_DTYPE:
            safe_denom = tl.where(valid_row & (amax != 0.0), denom, 1.0)
        else:
            safe_denom = tl.where(valid_row, denom, 1.0)
        xs = tldevice.div_rn(safe_x, safe_denom)
        return xs, scale_q, scale_q8

    @triton.jit
    def _amax_nan(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _round_to_code(v):
        a = v.abs()
        mag = tl.where(
            a <= 2.0,
            tldevice.rint(a * 2.0),
            tl.where(a <= 4.0, tldevice.rint(a) + 2.0, tl.where(a <= 5.0, 6.0, 7.0)),
        ).to(tl.int32)
        neg = tl.where(mag == 0, (1.0 / v) < 0, v < 0).to(tl.int32)
        return mag | (neg << 3)

    @triton.jit
    def _pack(pair):
        lo, hi = pair.split()
        return ((lo & 0xF) | ((hi & 0xF) << 4)).to(tl.uint8)

    @triton.jit
    def _round_pack(x, HW_CVT: tl.constexpr):
        # (..., G) fp32 -> (..., G // 2) uint8, even element in the low nibble.
        if HW_CVT:
            lo, hi = x.reshape(x.shape[:-1] + (x.shape[-1] // 2, 2)).split()
            return tl.inline_asm_elementwise(
                "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; "
                "cvt.u32.u8 $0, t; }",
                constraints="=r,f,f",
                args=[lo, hi],
                dtype=tl.int32,
                is_pure=True,
                pack=1,
            ).to(tl.uint8)
        return _pack(_round_to_code(x).reshape(x.shape[:-1] + (x.shape[-1] // 2, 2)))

    @triton.jit
    def _rms_inv_kernel(
        x_ptr,
        res_ptr,
        res_out_ptr,
        inv_rms_ptr,
        eps,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_RES: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_off = row.to(tl.int64) * K
        x_dtype = x_ptr.dtype.element_ty
        sum_sq = 0.0
        for k0 in tl.static_range(0, K, BLOCK_K):
            col = k0 + tl.arange(0, BLOCK_K)
            mask = col < K
            xv = tl.load(x_ptr + row_off + col, mask=mask, other=0.0).to(tl.float32)
            if HAS_RES:
                rv = tl.load(res_ptr + row_off + col, mask=mask, other=0.0).to(
                    tl.float32
                )
                xv = xv + rv
                tl.store(res_out_ptr + row_off + col, xv.to(x_dtype), mask=mask)
            sum_sq += tl.sum(xv * xv, axis=0)
        tl.store(inv_rms_ptr + row, tl.rsqrt(sum_sq / K + eps))

    @triton.jit(do_not_specialize=["M"])
    def _wush_transform_quantize_kernel(
        x_ptr,
        inv_rms_ptr,
        w_ptr,
        t_ptr,
        q_ptr,
        s_ptr,
        gs_ptr,
        ss_ptr,
        M,
        C: tl.constexpr,
        G: tl.constexpr,
        COLS_PAD: tl.constexpr,
        HAS_TRANSFORM: tl.constexpr,
        SWIZZLE_SCALE: tl.constexpr,
        HW_CVT: tl.constexpr,
        FUSE_SILU_MUL: tl.constexpr,
        FUSE_RMS_NORM: tl.constexpr,
        HAS_RMS_WEIGHT: tl.constexpr,
        stride_tc,
        stride_ti,
        stride_tj,
        TILE_M: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        NT: tl.constexpr = WIDTH // G
        N_COL_GROUPS: tl.constexpr = tl.cdiv(COLS_PAD, NT)
        K: tl.constexpr = C * G
        pid = tl.program_id(0)
        pid_m = pid // N_COL_GROUPS
        pid_g = pid % N_COL_GROUPS
        c0 = pid_g * NT
        rm = pid_m * TILE_M + tl.arange(0, TILE_M)
        cc = c0 + tl.arange(0, NT)
        mask_m = rm < M
        mask_c = cc < C
        s_dtype = s_ptr.dtype.element_ty
        x_dtype = x_ptr.dtype.element_ty

        if pid_m * TILE_M < M:
            col = c0 * G + tl.arange(0, WIDTH)
            lmask = mask_m[:, None] & (col[None, :] < K)
            if FUSE_SILU_MUL:
                row_off = rm[:, None].to(tl.int64) * (2 * K)
                gate = tl.load(
                    x_ptr + row_off + col[None, :], mask=lmask, other=0.0
                ).to(tl.float32)
                up = tl.load(x_ptr + row_off + K + col[None, :], mask=lmask, other=0.0)
                x_slab = (gate * tl.sigmoid(gate)).to(x_dtype) * up
            elif FUSE_RMS_NORM:
                xv = tl.load(
                    x_ptr + rm[:, None].to(tl.int64) * K + col[None, :],
                    mask=lmask,
                    other=0.0,
                ).to(tl.float32)
                inv_rms = tl.load(inv_rms_ptr + rm, mask=mask_m, other=0.0)[:, None]
                if HAS_RMS_WEIGHT:
                    wv = tl.load(w_ptr + col, mask=col < K, other=0.0).to(tl.float32)
                    x_slab = (xv * inv_rms * wv[None, :]).to(x_dtype)
                else:
                    x_slab = (xv * inv_rms).to(x_dtype)
            else:
                x_slab = tl.load(
                    x_ptr + rm[:, None].to(tl.int64) * K + col[None, :],
                    mask=lmask,
                    other=0.0,
                )  # (TILE_M, NT * G)
            if HAS_TRANSFORM:
                rg = tl.arange(0, G)
                t = tl.load(
                    t_ptr
                    + cc[:, None, None] * stride_tc
                    + rg[None, :, None] * stride_ti
                    + rg[None, None, :] * stride_tj,
                    mask=mask_c[:, None, None],
                    other=0.0,
                )  # (NT, G, G)
                x_in = x_slab.reshape(TILE_M, NT, G).permute(1, 0, 2)
                y = tl.dot(
                    x_in,
                    t,
                    out_dtype=tl.float32,
                    input_precision="ieee",
                ).permute(1, 0, 2)
            else:
                y = x_slab.reshape(TILE_M, NT, G).to(tl.float32)
            # Round through the input dtype, as the two-step reference does.
            y = y.to(x_dtype).to(tl.float32)
            gs = tl.load(gs_ptr).to(tl.float32)
            ss = tl.load(ss_ptr).to(tl.float32)
            xs, _, scale_q8 = _quant_group(
                y,
                gs,
                ss,
                mask_m[:, None, None] & mask_c[None, :, None],
                s_dtype,
                tl.float32,
            )
            packed = _round_pack(xs, HW_CVT).reshape(TILE_M, WIDTH // 2)
            colq = c0 * (G // 2) + tl.arange(0, WIDTH // 2)
            tl.store(
                q_ptr + rm[:, None].to(tl.int64) * (K // 2) + colq[None, :],
                packed,
                mask=mask_m[:, None] & (colq[None, :] < C * (G // 2)),
            )
            scale_out = tl.where(
                mask_m[:, None] & mask_c[None, :],
                scale_q8.reshape(TILE_M, NT),
                tl.zeros((TILE_M, NT), dtype=s_dtype),
            )
        else:
            # Pure padding rows: only the swizzled scale area needs zeroing.
            scale_out = tl.zeros((TILE_M, NT), dtype=s_dtype)

        if SWIZZLE_SCALE:
            rows_pad = tl.cdiv(M, 128) * 128
            rm2 = rm[:, None].to(tl.int64)
            cc2 = cc[None, :]
            s_idx = (
                (rm2 // 128) * (COLS_PAD // 4) * 512
                + (cc2 // 4) * 512
                + (rm2 % 32) * 16
                + ((rm2 % 128) // 32) * 4
                + (cc2 % 4)
            )
            tl.store(
                s_ptr + s_idx,
                scale_out,
                mask=(rm2 < rows_pad) & (cc2 < COLS_PAD),
            )
        else:
            s_idx = rm[:, None].to(tl.int64) * C + cc[None, :]
            tl.store(s_ptr + s_idx, scale_out, mask=mask_m[:, None] & mask_c[None, :])


__all__ = [
    "wush_block_transform_torch",
    "wush_quantize_fp4_torch",
    "wush_dequantize_fp4_torch",
    "swizzle_fp4_scales_torch",
    "unswizzle_fp4_scales_torch",
    "wush_transform_quantize_torch",
    "pad_fp4_weight_and_scales",
    "wush_transform_quantize_fp4",
    "wush_silu_and_mul_transform_quantize_fp4",
    "wush_rms_norm_transform_quantize_fp4",
    "wush_fused_add_rms_norm_transform_quantize_fp4",
]

_SCALE_DTYPE = {True: torch.float8_e8m0fnu, False: torch.float8_e4m3fn}


def _scale_view(scale: torch.Tensor, hw_fp8: bool = False) -> torch.Tensor:
    # E8M0 always uses integer bit ops; E4M3FN uses native fp8 on SM90+ and
    # falls back to integer ops on older GPUs without native E4M3FN support.
    if scale.dtype == torch.float8_e8m0fnu:
        return scale.view(torch.uint8)
    if hw_fp8:
        return scale
    return scale.view(torch.int8)


if HAS_TRITON:

    def _launch_wush_kernel(
        x: torch.Tensor,
        k: int,
        m: int,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
        *,
        fuse_silu_mul: bool = False,
        fuse_rms_norm: bool = False,
        inv_rms: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = k // group_size
        scale_dtype = _SCALE_DTYPE[is_mxfp4]
        scale_shape = (round_up(m, 128), round_up(c, 4)) if swizzle else (m, c)
        packed = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        scale = torch.empty(scale_shape, dtype=scale_dtype, device=x.device)
        if m == 0:
            return packed, scale
        tile_m, width, num_warps, num_stages = _select_kernel_config(m, k)
        n_col_groups = triton.cdiv(
            round_up(c, 4) if swizzle else c, width // group_size
        )
        rows = round_up(m, 128) if swizzle else m
        if transform is None:
            t, t_strides = x, (0, 0, 0)
        elif transform.ndim == 2:
            # y[m, j] = sum_k x[m, k] * T[j, k]: the dot's K axis reads T's
            # second axis, so no transposed copy is needed.
            t = transform.to(x.dtype).contiguous()
            t_strides = (0, t.stride(1), t.stride(0))
        else:
            t = transform.to(x.dtype).contiguous()
            t_strides = (t.stride(0), t.stride(2), t.stride(1))
        device_index = x.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        cc_major = _device_capability(device_index)[0]
        _wush_transform_quantize_kernel[(triton.cdiv(rows, tile_m) * n_col_groups,)](
            x,
            inv_rms if inv_rms is not None else x,
            weight.contiguous() if weight is not None else x,
            t,
            packed,
            _scale_view(scale, hw_fp8=cc_major >= 9),
            _as_scalar_tensor(global_scale, x.device),
            _as_scalar_tensor(scale_scale, x.device),
            m,
            C=c,
            G=group_size,
            COLS_PAD=round_up(c, 4) if swizzle else c,
            HAS_TRANSFORM=transform is not None,
            SWIZZLE_SCALE=swizzle,
            HW_CVT=cc_major >= 10,
            FUSE_SILU_MUL=fuse_silu_mul,
            FUSE_RMS_NORM=fuse_rms_norm,
            HAS_RMS_WEIGHT=weight is not None,
            stride_tc=t_strides[0],
            stride_ti=t_strides[1],
            stride_tj=t_strides[2],
            TILE_M=tile_m,
            WIDTH=width,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return packed, scale

    def _wush_transform_quantize_fp4_op(
        x: torch.Tensor,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = x.size(-1)
        m = x.numel() // k
        return _launch_wush_kernel(
            x.contiguous(),
            k,
            m,
            transform,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            swizzle,
        )

    def _wush_transform_quantize_fp4_fake(
        x: torch.Tensor,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = x.size(-1)
        c = k // group_size
        m = x.numel() // k
        packed = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        if swizzle:
            scale = torch.empty(
                (round_up(m, 128), round_up(c, 4)),
                dtype=_SCALE_DTYPE[is_mxfp4],
                device=x.device,
            )
        else:
            scale = torch.empty((m, c), dtype=_SCALE_DTYPE[is_mxfp4], device=x.device)
        return packed, scale

    def _wush_silu_and_mul_transform_quantize_fp4_op(
        x: torch.Tensor,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = x.size(-1) // 2
        m = x.numel() // (2 * k)
        return _launch_wush_kernel(
            x.contiguous(),
            k,
            m,
            transform,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            swizzle,
            fuse_silu_mul=True,
        )

    def _wush_silu_and_mul_transform_quantize_fp4_fake(
        x: torch.Tensor,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = x.size(-1) // 2
        c = k // group_size
        m = x.numel() // (2 * k)
        packed = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        if swizzle:
            scale = torch.empty(
                (round_up(m, 128), round_up(c, 4)),
                dtype=_SCALE_DTYPE[is_mxfp4],
                device=x.device,
            )
        else:
            scale = torch.empty((m, c), dtype=_SCALE_DTYPE[is_mxfp4], device=x.device)
        return packed, scale

    def _wush_rms_norm_transform_quantize_fp4_op(
        x: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = x.size(-1)
        m = x.numel() // k
        x_c = x.contiguous()
        inv_rms: torch.Tensor | None = None
        if m > 0:
            inv_rms = torch.empty((m,), dtype=torch.float32, device=x.device)
            block_k = min(4096, triton.next_power_of_2(k))
            _rms_inv_kernel[(m,)](
                x_c,
                x_c,
                x_c,
                inv_rms,
                epsilon,
                K=k,
                BLOCK_K=block_k,
                HAS_RES=False,
                num_warps=4,
            )
        return _launch_wush_kernel(
            x_c,
            k,
            m,
            transform,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            swizzle,
            fuse_rms_norm=True,
            inv_rms=inv_rms,
            weight=weight,
        )

    def _wush_rms_norm_transform_quantize_fp4_fake(
        x: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _wush_transform_quantize_fp4_fake(
            x, transform, group_size, is_mxfp4, scale_scale, global_scale, swizzle
        )

    def _wush_fused_add_rms_norm_transform_quantize_fp4_op(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = x.size(-1)
        m = x.numel() // k
        x_c = x.contiguous()
        res_c = residual.contiguous()
        res_out = torch.empty_like(res_c)
        inv_rms: torch.Tensor | None = None
        if m > 0:
            inv_rms = torch.empty((m,), dtype=torch.float32, device=x.device)
            block_k = min(4096, triton.next_power_of_2(k))
            _rms_inv_kernel[(m,)](
                x_c,
                res_c,
                res_out,
                inv_rms,
                epsilon,
                K=k,
                BLOCK_K=block_k,
                HAS_RES=True,
                num_warps=4,
            )
        packed, scale = _launch_wush_kernel(
            res_out,
            k,
            m,
            transform,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            swizzle,
            fuse_rms_norm=True,
            inv_rms=inv_rms,
            weight=weight,
        )
        return packed, scale, res_out

    def _wush_fused_add_rms_norm_transform_quantize_fp4_fake(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
        transform: torch.Tensor | None,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        swizzle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        packed, scale = _wush_transform_quantize_fp4_fake(
            x, transform, group_size, is_mxfp4, scale_scale, global_scale, swizzle
        )
        return packed, scale, torch.empty_like(residual)

    direct_register_custom_op(
        op_name="wush_transform_quantize_fp4",
        op_func=_wush_transform_quantize_fp4_op,
        fake_impl=_wush_transform_quantize_fp4_fake,
    )
    direct_register_custom_op(
        op_name="wush_silu_and_mul_transform_quantize_fp4",
        op_func=_wush_silu_and_mul_transform_quantize_fp4_op,
        fake_impl=_wush_silu_and_mul_transform_quantize_fp4_fake,
    )
    direct_register_custom_op(
        op_name="wush_rms_norm_transform_quantize_fp4",
        op_func=_wush_rms_norm_transform_quantize_fp4_op,
        fake_impl=_wush_rms_norm_transform_quantize_fp4_fake,
    )
    direct_register_custom_op(
        op_name="wush_fused_add_rms_norm_transform_quantize_fp4",
        op_func=_wush_fused_add_rms_norm_transform_quantize_fp4_op,
        fake_impl=_wush_fused_add_rms_norm_transform_quantize_fp4_fake,
    )
    _wush_transform_quantize_fp4_cuda = torch.ops.vllm.wush_transform_quantize_fp4
    _wush_silu_and_mul_transform_quantize_fp4_cuda = (
        torch.ops.vllm.wush_silu_and_mul_transform_quantize_fp4
    )
    _wush_rms_norm_transform_quantize_fp4_cuda = (
        torch.ops.vllm.wush_rms_norm_transform_quantize_fp4
    )
    _wush_fused_add_rms_norm_transform_quantize_fp4_cuda = (
        torch.ops.vllm.wush_fused_add_rms_norm_transform_quantize_fp4
    )


def wush_transform_quantize_fp4(
    x: torch.Tensor,
    transform: torch.Tensor | None,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    swizzle: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Serving entry point: block transform + FP4 quantize, packed.

    Args:
        x: `(..., K)` contiguous activations, `K` a multiple of `group_size`.
        transform: `(K // G, G, G)`, `(G, G)` or `None` (no transform).
        group_size: 32 for MXFP4, 16 for NVFP4.
        is_mxfp4: use E8M0 scales (MXFP4) rather than E4M3 (NVFP4).
        scale_scale: clipping factor, a 0-d / 1-element fp32 tensor.
        global_scale: global scale, a 0-d / 1-element fp32 tensor.
        swizzle: write the scales in the 128x4 layout.

    Returns:
        A `(packed_u8, scale)` tuple: `uint8` `(M, K // 2)` codes with the even
        element in the low nibble (`M` = `x.numel() // K`), and the scales
        either swizzled `(round_up(M, 128), round_up(K // G, 4))` or row-major
        `(M, K // G)`, in E8M0 / E4M3.

    """
    k = x.size(-1)
    c = k // group_size
    if x.numel() == 0:
        scale_shape = (0, round_up(c, 4)) if swizzle else (0, c)
        return (
            torch.empty((0, k // 2), dtype=torch.uint8, device=x.device),
            torch.empty(scale_shape, dtype=_SCALE_DTYPE[is_mxfp4], device=x.device),
        )
    if HAS_TRITON and x.is_cuda:
        return _wush_transform_quantize_fp4_cuda(
            x, transform, group_size, is_mxfp4, scale_scale, global_scale, swizzle
        )
    packed, scale = wush_transform_quantize_torch(
        x,
        transform,
        group_size,
        _SCALE_DTYPE[is_mxfp4],
        scale_scale,
        global_scale,
        swizzle,
    )
    packed = _view_u8(packed).reshape(-1, x.size(-1) // 2)
    if not swizzle:
        scale = scale.reshape(-1, scale.size(-1))
    return packed, scale


def wush_silu_and_mul_transform_quantize_fp4(
    x: torch.Tensor,
    transform: torch.Tensor | None,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    swizzle: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `SiLU(x[..., :K]) * x[..., K:]` + WUSH block transform + FP4 quant.

    Eliminates the `(M, K)` intermediate bf16/fp16 activation buffer between
    SwiGLU activation and the WUSH `down_proj` input quantizer.

    Args:
        x: `(..., 2 * K)` concatenated `[gate, up]` activations.
        transform: `(K // G, G, G)`, `(G, G)` or `None`.
        group_size: 32 for MXFP4, 16 for NVFP4.
        is_mxfp4: use E8M0 scales (MXFP4) rather than E4M3 (NVFP4).
        scale_scale: clipping factor, a 0-d / 1-element fp32 tensor.
        global_scale: global scale, a 0-d / 1-element fp32 tensor.
        swizzle: write the scales in the 128x4 layout.

    Returns:
        `(packed_u8, scale)` with the same layout as
        `wush_transform_quantize_fp4`.

    """
    k = x.size(-1) // 2
    c = k // group_size
    if x.numel() == 0:
        scale_shape = (0, round_up(c, 4)) if swizzle else (0, c)
        return (
            torch.empty((0, k // 2), dtype=torch.uint8, device=x.device),
            torch.empty(scale_shape, dtype=_SCALE_DTYPE[is_mxfp4], device=x.device),
        )
    if HAS_TRITON and x.is_cuda:
        return _wush_silu_and_mul_transform_quantize_fp4_cuda(
            x, transform, group_size, is_mxfp4, scale_scale, global_scale, swizzle
        )
    h = F.silu(x[..., :k]) * x[..., k:]
    return wush_transform_quantize_fp4(
        h, transform, group_size, is_mxfp4, scale_scale, global_scale, swizzle
    )


def wush_rms_norm_transform_quantize_fp4(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    transform: torch.Tensor | None,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    swizzle: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + WUSH block transform + FP4 quantization.

    Eliminates the `(M, K)` normalized activation buffer between RMSNorm and
    WUSH input quantization by computing only per-row `inv_rms` (`(M,)`) before
    the 2D-parallel fused normalize + transform + quantize launch.

    Args:
        x: `(..., K)` input activations.
        weight: optional `(K,)` RMSNorm scale weight.
        epsilon: RMSNorm numerical stability constant.
        transform: `(K // G, G, G)`, `(G, G)` or `None`.
        group_size: 32 for MXFP4, 16 for NVFP4.
        is_mxfp4: use E8M0 scales (MXFP4) rather than E4M3 (NVFP4).
        scale_scale: clipping factor, a 0-d / 1-element fp32 tensor.
        global_scale: global scale, a 0-d / 1-element fp32 tensor.
        swizzle: write the scales in the 128x4 layout.

    Returns:
        `(packed_u8, scale)` with the same layout as
        `wush_transform_quantize_fp4`.

    """
    k = x.size(-1)
    c = k // group_size
    if x.numel() == 0:
        scale_shape = (0, round_up(c, 4)) if swizzle else (0, c)
        return (
            torch.empty((0, k // 2), dtype=torch.uint8, device=x.device),
            torch.empty(scale_shape, dtype=_SCALE_DTYPE[is_mxfp4], device=x.device),
        )
    if HAS_TRITON and x.is_cuda:
        return _wush_rms_norm_transform_quantize_fp4_cuda(
            x,
            weight,
            epsilon,
            transform,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            swizzle,
        )
    xf = x.to(torch.float32)
    h = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    if weight is not None:
        h = h * weight.to(torch.float32)
    return wush_transform_quantize_fp4(
        h.to(x.dtype),
        transform,
        group_size,
        is_mxfp4,
        scale_scale,
        global_scale,
        swizzle,
    )


def wush_fused_add_rms_norm_transform_quantize_fp4(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    transform: torch.Tensor | None,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    swizzle: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm + WUSH block transform + FP4 quantization.

    Eliminates the `(M, K)` normalized activation buffer while returning the
    updated residual `(x + residual).to(x.dtype)`.

    Args:
        x: `(..., K)` input activations.
        residual: `(..., K)` residual tensor.
        weight: optional `(K,)` RMSNorm scale weight.
        epsilon: RMSNorm numerical stability constant.
        transform: `(K // G, G, G)`, `(G, G)` or `None`.
        group_size: 32 for MXFP4, 16 for NVFP4.
        is_mxfp4: use E8M0 scales (MXFP4) rather than E4M3 (NVFP4).
        scale_scale: clipping factor, a 0-d / 1-element fp32 tensor.
        global_scale: global scale, a 0-d / 1-element fp32 tensor.
        swizzle: write the scales in the 128x4 layout.

    Returns:
        `(packed_u8, scale, updated_residual)` where `packed_u8` and `scale`
        match `wush_transform_quantize_fp4` and `updated_residual` has
        `residual.shape` and `residual.dtype`.

    """
    k = x.size(-1)
    c = k // group_size
    if x.numel() == 0:
        scale_shape = (0, round_up(c, 4)) if swizzle else (0, c)
        return (
            torch.empty((0, k // 2), dtype=torch.uint8, device=x.device),
            torch.empty(scale_shape, dtype=_SCALE_DTYPE[is_mxfp4], device=x.device),
            torch.empty_like(residual),
        )
    if HAS_TRITON and x.is_cuda:
        return _wush_fused_add_rms_norm_transform_quantize_fp4_cuda(
            x,
            residual,
            weight,
            epsilon,
            transform,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            swizzle,
        )
    res_out = (x.to(torch.float32) + residual.to(torch.float32)).to(x.dtype)
    packed, scale = wush_rms_norm_transform_quantize_fp4(
        res_out,
        weight,
        epsilon,
        transform,
        group_size,
        is_mxfp4,
        scale_scale,
        global_scale,
        swizzle,
    )
    return packed, scale, res_out
