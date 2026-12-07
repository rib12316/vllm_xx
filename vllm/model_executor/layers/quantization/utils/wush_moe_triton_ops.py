# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WUSH MoE (grouped) FP4 Triton ops: gather, quantize and MXFP4 grouped GEMM.

Every kernel is driven only by the `expert_offsets` / `blockscale_offsets`
device tensors, so there is no host sync and all launches are CUDA Graph safe.
Each CTA covers `TILE_M | 128` rows of the swizzled scale buffer, which always
belong to a single expert because `blockscale_offsets[e]` is a multiple of
128; the expert is found with a register binary search.

Expert `e` owns the 128x4 swizzled block
`out_scales[blockscale_offsets[e]:blockscale_offsets[e + 1], :]` with row
stride `round_up(K // G, 4)`. This is exactly where `cutlass_fp4_moe_mm` /
`cutlass_mxfp4_moe_mm` start expert `e` (`sf_offset * (K // G)`), so `K // G`
must be a multiple of 4.

Scale storage, matching the CUTLASS entry points: the NVFP4 `a_scales` is 2D
`float8_e4m3fn`, the MXFP4 `a_scales` is 2D `uint8` (`MXFP4_SF_DTYPE` in
`mxfp4_blockwise_moe_kernel.cu`); `float8_e8m0fnu` inputs are read as `uint8`.
"""

import torch
from torch.nn import functional as F

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

from .wush_triton_ops import (
    _SCALE_DTYPE,
    _as_scalar_tensor,
    _scale_view,
    swizzle_fp4_scales_torch,
    unswizzle_fp4_scales_torch,
    wush_dequantize_fp4_torch,
    wush_transform_quantize_torch,
)

if HAS_TRITON:
    from .wush_triton_ops import (
        _device_capability,
        _quant_group,
        _round_pack,
    )


def _view_u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _search_steps(num_experts: int) -> int:
    return (num_experts - 1).bit_length()


def compute_max_sf_rows(num_perm_tokens: int, num_experts: int) -> int:
    """Upper bound of `sum_e round_up(count_e, 128)` without a host sync.

    Any routing of `num_perm_tokens` rows over `num_experts` experts wastes at
    most 127 rows per non-empty expert, hence
    `sum_e round_up(count_e, 128) <= M + 127 * min(E, M)`.

    Args:
        num_perm_tokens: `M`, rows of the permuted activation.
        num_experts: `E`, the number of local experts.

    Returns:
        The bound rounded up to 128, at least 128.

    """
    if num_perm_tokens == 0:
        return 128
    return round_up(num_perm_tokens + 127 * min(num_experts, num_perm_tokens), 128)


def shuffle_rows_torch(x: torch.Tensor, dst2src_map: torch.Tensor) -> torch.Tensor:
    """Torch reference of `ops.shuffle_rows`.

    Args:
        x: `(N, ...)` source rows.
        dst2src_map: `(P,)` map; rows pointing outside `[0, N)` become zero.

    Returns:
        `(P, ...)` gathered tensor in `x.dtype`.

    """
    src = dst2src_map.to(torch.int64)
    valid = (src >= 0) & (src < x.size(0))
    out = torch.zeros((src.numel(), *x.shape[1:]), dtype=x.dtype, device=x.device)
    out[valid] = x[src[valid]]
    return out


def compute_moe_mm_data_torch(
    topk_ids: torch.Tensor,
    num_experts: int,
    n: int,
    k: int,
    is_gated: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Torch reference of `ops.get_cutlass_moe_mm_data` (CPU / GPU).

    Args:
        topk_ids: `(..., topk)` expert id per route; ids outside
            `[0, num_experts)` (e.g. EP `-1`) are dropped.
        num_experts: number of local experts.
        n: GEMM2 output size (the intermediate size of the expert).
        k: hidden size.
        is_gated: GEMM1 computes `2 * n` outputs (gate | up).

    Returns:
        `(expert_offsets [E + 1], blockscale_offsets [E + 1],
        problem_sizes1 [E, 3], problem_sizes2 [E, 3], a_map [M * topk],
        c_map [M * topk])`, all `int32`. `blockscale_offsets[e + 1]` is the
        running sum of `round_up(count_i, 128)`; dropped routes occupy the
        trailing `a_map` slots with `-1` and get `c_map = M * topk`.

    """
    flat = topk_ids.reshape(-1)
    topk = flat.numel() // topk_ids.shape[0]
    ids = flat.to(torch.int64)
    valid = (ids >= 0) & (ids < num_experts)
    valid_ids, valid_pos = ids[valid], valid.nonzero(as_tuple=True)[0]
    length = flat.numel()
    counts = torch.bincount(valid_ids, minlength=num_experts)
    expert_offsets = F.pad(counts.cumsum(0), (1, 0))
    blockscale_offsets = F.pad(round_up(counts, 128).cumsum(0), (1, 0))
    n1 = 2 * n if is_gated else n
    cols1 = (counts, torch.full_like(counts, n1), torch.full_like(counts, k))
    cols2 = (counts, torch.full_like(counts, k), torch.full_like(counts, n))
    # Routes of one expert keep their original order (ascending index).
    order = torch.argsort(valid_ids * length + valid_pos)
    # Permuted row `i` is the `i`-th route in expert-sorted order.
    a_map = torch.full((length,), -1, dtype=torch.int64, device=flat.device)
    a_map[: order.numel()] = valid_pos[order] // topk
    c_map = torch.full((length,), length, dtype=torch.int64, device=flat.device)
    c_map[valid_pos[order]] = torch.arange(
        order.numel(), dtype=torch.int64, device=flat.device
    )
    return tuple(
        t.to(torch.int32)
        for t in (
            expert_offsets,
            blockscale_offsets,
            torch.stack(cols1, dim=1),
            torch.stack(cols2, dim=1),
            a_map,
            c_map,
        )
    )


def wush_moe_gather_fp4_and_swizzle_torch(
    packed_q: torch.Tensor,
    row_scales: torch.Tensor,
    a_map: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of `wush_moe_gather_fp4_and_swizzle`.

    Args:
        packed_q: `(M, K // 2)` `uint8` codes.
        row_scales: `(M, K // G)` E8M0 / E4M3 / `uint8` scales.
        a_map: `(M_perm,)` permuted row -> source row, `-1` for dropped routes.
        expert_offsets: `(E + 1,)` permuted row ranges per expert.
        blockscale_offsets: `(E + 1,)` swizzled scale row ranges per expert.

    Returns:
        `(out_q, out_scales)`: `uint8` `(M_perm, K // 2)` and the swizzled
        scales `(sum_e round_up(count_e, 128), round_up(K // G, 4))` in
        `row_scales.dtype`; dropped routes and padding rows are zero.

    """
    packed_u8, rows_u8 = _view_u8(packed_q), _view_u8(row_scales)
    out_q = torch.zeros(
        (a_map.numel(), packed_u8.size(1)),
        dtype=torch.uint8,
        device=packed_q.device,
    )
    out_scales = torch.zeros(
        (blockscale_offsets[-1].item(), round_up(rows_u8.size(1), 4)),
        dtype=torch.uint8,
        device=packed_q.device,
    )
    for e in range(expert_offsets.numel() - 1):
        start, end = expert_offsets[e].item(), expert_offsets[e + 1].item()
        if start == end:
            continue
        src = a_map[start:end].to(torch.int64)
        ok = (src >= 0) & (src < packed_u8.size(0))
        out_q[start:end][ok] = packed_u8[src[ok]]
        scales = torch.zeros(
            (end - start, rows_u8.size(1)), dtype=torch.uint8, device=packed_q.device
        )
        scales[ok] = rows_u8[src[ok]]
        sf = blockscale_offsets[e].item()
        out_scales[sf : sf + round_up(end - start, 128)] = swizzle_fp4_scales_torch(
            scales
        )
    return out_q, out_scales.view(row_scales.dtype)


def wush_moe_gather_fp4_and_swizzle(
    packed_q: torch.Tensor,
    row_scales: torch.Tensor,
    a_map: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    group_size: int,
    is_mxfp4: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather quantized rows by expert and write the 128x4 swizzled scales.

    Args:
        packed_q: `(M, K // 2)` `uint8` codes.
        row_scales: `(M, K // G)` scales: `float8_e8m0fnu` / `uint8` for
            MXFP4, `float8_e4m3fn` for NVFP4.
        a_map: `(M_perm,)` permuted row -> source row, `-1` for dropped routes.
        expert_offsets: `(E + 1,)` permuted row ranges per expert.
        blockscale_offsets: `(E + 1,)` swizzled scale row ranges per expert.
        group_size: 32 for MXFP4, 16 for NVFP4.
        is_mxfp4: store `uint8` E8M0 scales rather than `float8_e4m3fn`.

    Returns:
        `(out_q, out_scales)`: `uint8` `(M_perm, K // 2)` and the swizzled
        scales `(compute_max_sf_rows(M_perm, E), round_up(K // G, 4))` in the
        storage dtype the CUTLASS MoE GEMM requires (`uint8` for MXFP4,
        `float8_e4m3fn` for NVFP4). Dropped routes and padding rows are zero.

    """
    m_perm, k_half = a_map.numel(), packed_q.size(1)
    cols_pad = round_up(2 * k_half // group_size, 4)
    if m_perm == 0:
        return (
            torch.zeros((0, k_half), dtype=torch.uint8, device=packed_q.device),
            torch.zeros(
                (128, cols_pad),
                dtype=_SCALE_DTYPE[is_mxfp4],
                device=packed_q.device,
            ),
        )
    if HAS_TRITON and packed_q.is_cuda:
        return torch.ops.vllm.wush_moe_gather_fp4_and_swizzle(
            packed_q, row_scales, a_map, expert_offsets, blockscale_offsets
        )
    out_q, out_scales = wush_moe_gather_fp4_and_swizzle_torch(
        packed_q, row_scales, a_map, expert_offsets, blockscale_offsets
    )
    return out_q, out_scales.view(_SCALE_DTYPE[is_mxfp4])


def _is_per_expert_transform(
    transform: torch.Tensor, num_experts: int, width: int, group_size: int
) -> bool:
    # `(E, G, G)` is only ambiguous with `(K // G, G, G)` when E == K // G,
    # which is resolved as the per-block (expert-shared) form.
    if transform.ndim == 4:
        return True
    return (
        transform.ndim == 3
        and transform.shape[0] == num_experts
        and num_experts != width // group_size
    )


def _pick_per_expert(t: torch.Tensor, e: int) -> torch.Tensor:
    return _as_scalar_tensor(t[e] if t.numel() > 1 else t.reshape(1)[0], t.device)


def _grouped_quantize_torch(
    rows: torch.Tensor,
    transform: torch.Tensor | None,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    alpha1: torch.Tensor | None = None,
    silu_mul: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale_dtype = _SCALE_DTYPE[is_mxfp4]
    width = rows.size(1) // (2 if silu_mul else 1)
    num_experts = expert_offsets.numel() - 1
    out_q = torch.zeros(
        (rows.size(0), width // 2), dtype=torch.uint8, device=rows.device
    )
    out_scales = torch.zeros(
        (
            compute_max_sf_rows(rows.size(0), num_experts),
            round_up(width // group_size, 4),
        ),
        dtype=scale_dtype,
        device=rows.device,
    )
    per_expert_t = transform is not None and _is_per_expert_transform(
        transform, num_experts, width, group_size
    )
    for e in range(num_experts):
        start, end = expert_offsets[e].item(), expert_offsets[e + 1].item()
        if start == end:
            continue
        x = rows[start:end]
        if silu_mul:
            gate = x[:, :width].to(torch.float32)
            if alpha1 is not None:
                gate = gate * _pick_per_expert(alpha1, e)
            up = x[:, width:]
            if alpha1 is not None:
                up = (up.to(torch.float32) * _pick_per_expert(alpha1, e)).to(rows.dtype)
            x = (F.silu(gate).to(rows.dtype)) * up
        # `(E, C, G, G)` keeps its block axis; `(E, 1, G, G)` and `(E, G, G)`
        # are one matrix per expert.
        t_e = transform[e] if per_expert_t else transform
        if t_e is not None and t_e.ndim == 3 and t_e.size(0) == 1:
            t_e = t_e[0]
        packed, scale = wush_transform_quantize_torch(
            x,
            t_e,
            group_size,
            scale_dtype,
            _pick_per_expert(scale_scale, e),
            _pick_per_expert(global_scale, e),
            swizzle=False,
        )
        out_q[start:end] = _view_u8(packed)
        sf = blockscale_offsets[e].item()
        out_scales[sf : sf + round_up(end - start, 128)] = swizzle_fp4_scales_torch(
            scale
        )
    return out_q, out_scales


def wush_grouped_transform_quantize_fp4_torch(
    x_perm: torch.Tensor,
    transform: torch.Tensor | None,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of `wush_grouped_transform_quantize_fp4`."""
    return _grouped_quantize_torch(
        x_perm,
        transform,
        expert_offsets,
        blockscale_offsets,
        group_size,
        is_mxfp4,
        scale_scale,
        global_scale,
    )


def wush_moe_silu_mul_transform_quantize_fp4_torch(
    c1: torch.Tensor,
    transform: torch.Tensor | None,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    alpha1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of `wush_moe_silu_mul_transform_quantize_fp4`."""
    return _grouped_quantize_torch(
        c1,
        transform,
        expert_offsets,
        blockscale_offsets,
        group_size,
        is_mxfp4,
        scale_scale,
        global_scale,
        alpha1,
        silu_mul=True,
    )


if HAS_TRITON:

    @triton.jit
    def _swizzle_idx(r, c, COLS_PAD: tl.constexpr):
        # Flat 128x4 position of row `r` / column `c` inside one swizzled block.
        return (
            (r // 128) * (COLS_PAD // 4) * 512
            + (c // 4) * 512
            + (r % 32) * 16
            + ((r % 128) // 32) * 4
            + (c % 4)
        ).to(tl.int64)

    @triton.jit
    def _expert_of_row(bo_ptr, row, E: tl.constexpr, STEPS: tl.constexpr):
        # Largest `e` with blockscale_offsets[e] <= row, i.e. the expert that
        # owns `row` (zero-count experts collapse onto the next expert).
        lo = tl.zeros((1,), dtype=tl.int32)
        hi = tl.full((1,), E - 1, dtype=tl.int32)
        for _ in tl.static_range(STEPS):
            mid = (lo + hi + 1) // 2
            go_up = tl.load(bo_ptr + mid) <= row
            lo = tl.where(go_up, mid, lo)
            hi = tl.where(go_up, hi, mid - 1)
        return lo

    @triton.jit
    def _locate_expert(bo_ptr, eo_ptr, sf_m0, E: tl.constexpr, STEPS: tl.constexpr):
        # `(expert, sf_base, start, count)` of the expert owning scale row `sf_m0`.
        e1 = _expert_of_row(bo_ptr, sf_m0, E, STEPS)
        start = tl.load(eo_ptr + e1)
        return e1, tl.load(bo_ptr + e1), start, tl.load(eo_ptr + e1 + 1) - start

    @triton.jit(do_not_specialize=["M", "N_SRC"])
    def _gather_swizzle_kernel(
        q_ptr,
        s_ptr,
        oq_ptr,
        os_ptr,
        amap_ptr,
        eo_ptr,
        bo_ptr,
        M,
        N_SRC,
        K_HALF: tl.constexpr,
        G: tl.constexpr,
        C: tl.constexpr,
        COLS_PAD: tl.constexpr,
        E: tl.constexpr,
        STEPS: tl.constexpr,
        TILE_M: tl.constexpr,
        CHUNK: tl.constexpr,
    ):
        NT: tl.constexpr = CHUNK * 2 // G
        N_COL_GROUPS: tl.constexpr = tl.cdiv(K_HALF, CHUNK)
        pid = tl.program_id(0)
        sf_m0 = (pid // N_COL_GROUPS) * TILE_M
        c0 = (pid % N_COL_GROUPS) * CHUNK
        _, sf_base, start, cnt = _locate_expert(bo_ptr, eo_ptr, sf_m0, E, STEPS)
        sf_base = tl.max(sf_base, axis=0)
        start = tl.max(start, axis=0)
        cnt = tl.max(cnt, axis=0)
        total = tl.load(eo_ptr + E)
        local_r = sf_m0 - sf_base + tl.arange(0, TILE_M)
        valid_row = local_r < cnt
        row = start + local_r
        perm_r = tl.where(valid_row, row, 0)
        src = tl.load(amap_ptr + perm_r, mask=valid_row, other=-1)
        # Rows after the last expert and dropped routes are zeroed, not skipped.
        out_row = valid_row | ((row >= total) & (row < M))
        ok = out_row[:, None] & (src >= 0)[:, None] & (src < N_SRC)[:, None]
        out_r = tl.where(out_row, row, 0).to(tl.int64)[:, None]
        src64 = src.to(tl.int64)[:, None]

        q_off = c0 + tl.arange(0, CHUNK)
        q_mask = ok & (q_off < K_HALF)[None, :]
        q = tl.load(q_ptr + src64 * K_HALF + q_off[None, :], mask=q_mask, other=0)
        tl.store(
            oq_ptr + out_r * K_HALF + q_off[None, :],
            tl.where(ok, q, 0),
            mask=out_row[:, None] & (q_off < K_HALF)[None, :],
        )
        cc = (c0 * 2) // G + tl.arange(0, NT)
        s_mask = ok & (cc < C)[None, :]
        s = tl.load(s_ptr + src64 * C + cc[None, :], mask=s_mask, other=0)
        s = tl.where(out_row[:, None] & (src >= 0)[:, None], s, 0)
        tl.store(
            os_ptr
            + sf_base * COLS_PAD
            + _swizzle_idx(local_r[:, None], cc[None, :], COLS_PAD),
            s,
            mask=(cc < COLS_PAD)[None, :],
        )

    @triton.jit(do_not_specialize=["M"])
    def _grouped_transform_quantize_kernel(
        x_ptr,
        t_ptr,
        q_ptr,
        s_ptr,
        ss_ptr,
        gs_ptr,
        a1_ptr,
        eo_ptr,
        bo_ptr,
        M,
        C: tl.constexpr,
        G: tl.constexpr,
        COLS_PAD: tl.constexpr,
        E: tl.constexpr,
        STEPS: tl.constexpr,
        HAS_TRANSFORM: tl.constexpr,
        HW_CVT: tl.constexpr,
        FUSE_SILU_MUL: tl.constexpr,
        HAS_ALPHA1: tl.constexpr,
        ALPHA1_PER_EXPERT: tl.constexpr,
        SS_PER_EXPERT: tl.constexpr,
        GS_PER_EXPERT: tl.constexpr,
        stride_te,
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
        sf_m0 = (pid // N_COL_GROUPS) * TILE_M
        c0 = (pid % N_COL_GROUPS) * NT
        e1 = _expert_of_row(bo_ptr, sf_m0, E, STEPS)
        sf_base = tl.load(bo_ptr + e1)
        start = tl.load(eo_ptr + e1)
        cnt = tl.load(eo_ptr + e1 + 1) - start
        total = tl.load(eo_ptr + E)
        local_r = sf_m0 - sf_base + tl.arange(0, TILE_M)
        valid_row = local_r < cnt
        row = start + local_r
        # Rows after the last expert are outside every range: zero them.
        out_row = valid_row | ((row >= total) & (row < M))
        perm_r = tl.where(out_row, row, 0)
        cc = c0 + tl.arange(0, NT)
        mask_c = cc < C
        s_dtype = s_ptr.dtype.element_ty
        x_dtype = x_ptr.dtype.element_ty

        col = c0 * G + tl.arange(0, WIDTH)
        lmask = valid_row[:, None] & (col[None, :] < K)
        row_off = perm_r[:, None].to(tl.int64) * K
        if FUSE_SILU_MUL:
            gate = tl.load(
                x_ptr + row_off * 2 + col[None, :], mask=lmask, other=0.0
            ).to(tl.float32)
            up = tl.load(x_ptr + row_off * 2 + K + col[None, :], mask=lmask, other=0.0)
            if HAS_ALPHA1:
                a1 = tl.load(a1_ptr + (e1 if ALPHA1_PER_EXPERT else 0)).to(tl.float32)
                gate = gate * a1
                up = (up.to(tl.float32) * a1).to(x_dtype)
            x_slab = (gate * tl.sigmoid(gate)).to(x_dtype) * up
        else:
            x_slab = tl.load(x_ptr + row_off + col[None, :], mask=lmask, other=0.0)
        if HAS_TRANSFORM:
            rg = tl.arange(0, G)
            t = tl.load(
                t_ptr
                + e1 * stride_te
                + cc[:, None, None] * stride_tc
                + rg[None, :, None] * stride_ti
                + rg[None, None, :] * stride_tj,
                mask=mask_c[:, None, None],
                other=0.0,
            )  # (NT, G, G)
            x_in = x_slab.reshape(TILE_M, NT, G).permute(1, 0, 2)
            y = tl.dot(x_in, t, out_dtype=tl.float32, input_precision="ieee").permute(
                1, 0, 2
            )
        else:
            y = x_slab.reshape(TILE_M, NT, G).to(tl.float32)
        # Round through the input dtype, as the two-step reference does.
        y = y.to(x_dtype).to(tl.float32)
        gs = tl.load(gs_ptr + (e1 if GS_PER_EXPERT else 0)).to(tl.float32)
        ss = tl.load(ss_ptr + (e1 if SS_PER_EXPERT else 0)).to(tl.float32)
        xs, _, scale_q8 = _quant_group(
            y,
            gs,
            ss,
            valid_row[:, None, None] & mask_c[None, :, None],
            s_dtype,
            tl.float32,
        )
        packed = _round_pack(xs, HW_CVT).reshape(TILE_M, WIDTH // 2)
        colq = c0 * (G // 2) + tl.arange(0, WIDTH // 2)
        tl.store(
            q_ptr + perm_r.to(tl.int64)[:, None] * (K // 2) + colq[None, :],
            tl.where(valid_row[:, None], packed, 0),
            mask=out_row[:, None] & (colq[None, :] < K // 2),
        )
        scale_out = tl.where(
            valid_row[:, None] & mask_c[None, :],
            scale_q8.reshape(TILE_M, NT),
            tl.zeros((TILE_M, NT), dtype=s_dtype),
        )
        tl.store(
            s_ptr
            + sf_base * COLS_PAD
            + _swizzle_idx(local_r[:, None], cc[None, :], COLS_PAD),
            scale_out,
            mask=(cc < COLS_PAD)[None, :],
        )

    def _transform_strides(
        transform: torch.Tensor | None,
        x: torch.Tensor,
        per_expert_t: bool = False,
    ) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        # `y[m, j] = sum_k x[m, k] * T[e, c, j, k]`: the dot's K axis reads
        # T's second-to-last axis, so no transposed copy is needed.
        if transform is None:
            return x, (0, 0, 0, 0)
        t = transform.to(x.dtype).contiguous()
        if t.ndim == 2:
            return t, (0, 0, t.stride(1), t.stride(0))
        if t.ndim == 3 and per_expert_t:
            return t, (t.stride(0), 0, t.stride(2), t.stride(1))
        if t.ndim == 3:
            return t, (0, t.stride(0), t.stride(2), t.stride(1))
        # `(E, 1, G, G)`: the singleton block axis must not be indexed by the
        # column group, which would read past the end of expert `e`.
        stride_tc = t.stride(1) if t.size(1) > 1 else 0
        return t, (t.stride(0), stride_tc, t.stride(3), t.stride(2))

    def _grouped_outputs(
        m_perm: int,
        width: int,
        group_size: int,
        num_experts: int,
        is_mxfp4: bool,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale_shape = (
            compute_max_sf_rows(m_perm, num_experts),
            round_up(width // group_size, 4),
        )
        return (
            torch.empty((m_perm, width // 2), dtype=torch.uint8, device=device),
            torch.empty(scale_shape, dtype=_SCALE_DTYPE[is_mxfp4], device=device),
        )

    def _launch_grouped_quantize(
        x: torch.Tensor,
        transform: torch.Tensor | None,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        alpha1: torch.Tensor | None,
        silu_mul: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.contiguous()
        width = x.size(1) // (2 if silu_mul else 1)
        c = width // group_size
        cols_pad = round_up(c, 4)
        num_experts = expert_offsets.numel() - 1
        scale_scale, global_scale = scale_scale.contiguous(), global_scale.contiguous()
        packed, scale = _grouped_outputs(
            x.size(0), width, group_size, num_experts, is_mxfp4, x.device
        )
        tile_m, tile_width, num_warps, num_stages = 32, 128, 4, 2
        n_col_groups = triton.cdiv(cols_pad, tile_width // group_size)
        device_index = x.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        cc_major = _device_capability(device_index)[0]
        t, strides = _transform_strides(
            transform,
            x,
            per_expert_t=transform is not None
            and _is_per_expert_transform(transform, num_experts, width, group_size),
        )
        _grouped_transform_quantize_kernel[
            (triton.cdiv(scale.size(0), tile_m) * n_col_groups,)
        ](
            x,
            t,
            packed,
            _scale_view(scale, hw_fp8=cc_major >= 9),
            scale_scale,
            global_scale,
            alpha1 if alpha1 is not None else scale_scale,
            expert_offsets,
            blockscale_offsets,
            x.size(0),
            C=c,
            G=group_size,
            COLS_PAD=cols_pad,
            E=num_experts,
            STEPS=_search_steps(num_experts),
            HAS_TRANSFORM=transform is not None,
            HW_CVT=cc_major >= 10,
            FUSE_SILU_MUL=silu_mul,
            HAS_ALPHA1=alpha1 is not None,
            ALPHA1_PER_EXPERT=alpha1 is not None and alpha1.numel() > 1,
            SS_PER_EXPERT=scale_scale.numel() > 1,
            GS_PER_EXPERT=global_scale.numel() > 1,
            stride_te=strides[0],
            stride_tc=strides[1],
            stride_ti=strides[2],
            stride_tj=strides[3],
            TILE_M=tile_m,
            WIDTH=tile_width,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return packed, scale

    def _gather_op(
        packed_q: torch.Tensor,
        row_scales: torch.Tensor,
        a_map: torch.Tensor,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_perm, k_half = a_map.numel(), packed_q.size(1)
        c = row_scales.size(1)
        cols_pad = round_up(c, 4)
        num_experts = expert_offsets.numel() - 1
        max_sf = compute_max_sf_rows(m_perm, num_experts)
        out_q = torch.empty((m_perm, k_half), dtype=torch.uint8, device=packed_q.device)
        out_scales = torch.empty(
            (max_sf, cols_pad), dtype=row_scales.dtype, device=packed_q.device
        )
        if m_perm == 0:
            return out_q, torch.zeros_like(out_scales)
        tile_m, chunk = 32, 64
        _gather_swizzle_kernel[
            (triton.cdiv(max_sf, tile_m) * triton.cdiv(k_half, chunk),)
        ](
            _view_u8(packed_q),
            _view_u8(row_scales),
            out_q,
            _view_u8(out_scales),
            a_map,
            expert_offsets,
            blockscale_offsets,
            m_perm,
            packed_q.size(0),
            K_HALF=k_half,
            G=2 * k_half // c,
            C=c,
            COLS_PAD=cols_pad,
            E=num_experts,
            STEPS=_search_steps(num_experts),
            TILE_M=tile_m,
            CHUNK=chunk,
            num_warps=4,
            num_stages=2,
        )
        return out_q, out_scales

    def _gather_fake(
        packed_q: torch.Tensor,
        row_scales: torch.Tensor,
        a_map: torch.Tensor,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_sf = compute_max_sf_rows(a_map.numel(), expert_offsets.numel() - 1)
        return (
            torch.empty(
                (a_map.numel(), packed_q.size(1)),
                dtype=torch.uint8,
                device=packed_q.device,
            ),
            torch.empty(
                (max_sf, round_up(row_scales.size(1), 4)),
                dtype=row_scales.dtype,
                device=packed_q.device,
            ),
        )

    def _grouped_quantize_fake(
        silu_mul: bool,
        x: torch.Tensor,
        group_size: int,
        is_mxfp4: bool,
        expert_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = x.size(1) // (2 if silu_mul else 1)
        return _grouped_outputs(
            x.size(0), width, group_size, expert_offsets.numel() - 1, is_mxfp4, x.device
        )

    def _grouped_op(
        x: torch.Tensor,
        transform: torch.Tensor | None,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_grouped_quantize(
            x,
            transform,
            expert_offsets,
            blockscale_offsets,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            None,
            False,
        )

    def _grouped_fake(
        x: torch.Tensor,
        transform: torch.Tensor | None,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _grouped_quantize_fake(False, x, group_size, is_mxfp4, expert_offsets)

    def _silu_mul_op(
        c1: torch.Tensor,
        transform: torch.Tensor | None,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        alpha1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch_grouped_quantize(
            c1,
            transform,
            expert_offsets,
            blockscale_offsets,
            group_size,
            is_mxfp4,
            scale_scale,
            global_scale,
            alpha1,
            True,
        )

    def _silu_mul_fake(
        c1: torch.Tensor,
        transform: torch.Tensor | None,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
        group_size: int,
        is_mxfp4: bool,
        scale_scale: torch.Tensor,
        global_scale: torch.Tensor,
        alpha1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _grouped_quantize_fake(True, c1, group_size, is_mxfp4, expert_offsets)

    direct_register_custom_op(
        op_name="wush_moe_gather_fp4_and_swizzle",
        op_func=_gather_op,
        fake_impl=_gather_fake,
    )
    direct_register_custom_op(
        op_name="wush_grouped_transform_quantize_fp4",
        op_func=_grouped_op,
        fake_impl=_grouped_fake,
    )
    direct_register_custom_op(
        op_name="wush_moe_silu_mul_transform_quantize_fp4",
        op_func=_silu_mul_op,
        fake_impl=_silu_mul_fake,
    )
    _gather_cuda = torch.ops.vllm.wush_moe_gather_fp4_and_swizzle
    _grouped_quantize_cuda = torch.ops.vllm.wush_grouped_transform_quantize_fp4
    _silu_mul_quantize_cuda = torch.ops.vllm.wush_moe_silu_mul_transform_quantize_fp4


def wush_grouped_transform_quantize_fp4(
    x_perm: torch.Tensor,
    transform: torch.Tensor | None,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert WUSH block transform + FP4 quantize of permuted rows.

    Scales are written straight into the 128x4 swizzled blocks of each expert,
    so the output feeds `cutlass_mxfp4_moe_mm` / `wush_mxfp4_grouped_gemm_triton`
    without a gather.

    Args:
        x_perm: `(M_perm, K)` permuted activations of the local experts.
        transform: `(K // G, G, G)`, `(G, G)`, `(E, G, G)` per expert or `None`.
        expert_offsets: `(E + 1,)` permuted row ranges per expert.
        blockscale_offsets: `(E + 1,)` swizzled scale row ranges per expert.
        group_size: 32 for MXFP4, 16 for NVFP4.
        is_mxfp4: use E8M0 scales (MXFP4) rather than E4M3 (NVFP4).
        scale_scale: clipping factor, 0-d / `(1,)` / `(E,)` fp32 tensor.
        global_scale: global scale, 0-d / `(1,)` / `(E,)` fp32 tensor.

    Returns:
        A `(packed_u8, scale)` tuple: `uint8` `(M_perm, K // 2)` codes and the
        swizzled scales `(compute_max_sf_rows(M_perm, E), round_up(K // G, 4))`
        in the storage dtype of the grouped GEMM. Rows outside every expert
        range are zero.

    """
    if HAS_TRITON and x_perm.is_cuda:
        return torch.ops.vllm.wush_grouped_transform_quantize_fp4(
            x_perm,
            transform,
            expert_offsets,
            blockscale_offsets,
            group_size,
            is_mxfp4,
            _as_scalar_tensor(scale_scale, x_perm.device),
            _as_scalar_tensor(global_scale, x_perm.device),
        )
    return wush_grouped_transform_quantize_fp4_torch(
        x_perm,
        transform,
        expert_offsets,
        blockscale_offsets,
        group_size,
        is_mxfp4,
        scale_scale,
        global_scale,
    )


def wush_moe_silu_mul_transform_quantize_fp4(
    c1: torch.Tensor,
    transform: torch.Tensor | None,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    alpha1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `SiLU(gate) * up` + per-expert WUSH transform + FP4 quantize.

    Args:
        c1: `(M_perm, 2 * K)` permuted GEMM1 output `[gate | up]`.
        transform: `(K // G, G, G)`, `(G, G)`, `(E, G, G)` per expert or `None`.
        expert_offsets: `(E + 1,)` permuted row ranges per expert.
        blockscale_offsets: `(E + 1,)` swizzled scale row ranges per expert.
        group_size: 32 for MXFP4, 16 for NVFP4.
        is_mxfp4: use E8M0 scales (MXFP4) rather than E4M3 (NVFP4).
        scale_scale: clipping factor, 0-d / `(1,)` / `(E,)` fp32 tensor.
        global_scale: global scale, 0-d / `(1,)` / `(E,)` fp32 tensor.
        alpha1: optional per-expert `(E,)` fp32 gain applied to `gate` and `up`.

    Returns:
        The same layout as `wush_grouped_transform_quantize_fp4`.

    """
    if HAS_TRITON and c1.is_cuda:
        if alpha1 is not None:
            alpha1 = alpha1.to(dtype=torch.float32, device=c1.device).contiguous()
        return torch.ops.vllm.wush_moe_silu_mul_transform_quantize_fp4(
            c1,
            transform,
            expert_offsets,
            blockscale_offsets,
            group_size,
            is_mxfp4,
            _as_scalar_tensor(scale_scale, c1.device),
            _as_scalar_tensor(global_scale, c1.device),
            alpha1,
        )
    return wush_moe_silu_mul_transform_quantize_fp4_torch(
        c1,
        transform,
        expert_offsets,
        blockscale_offsets,
        group_size,
        is_mxfp4,
        scale_scale,
        global_scale,
        alpha1,
    )


_MXFP4_GROUP = 32


def triton_mxfp4_dot_scaled_supported() -> bool:
    """Whether `tl.dot_scaled` E2M1 x E2M1 runs on the current CUDA device."""
    return (
        HAS_TRITON
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (10, 0)
    )


def _mxfp4_gemm_tiles(n: int, k: int) -> tuple[int, int, int]:
    block_k = next(bk for bk in (128, 64, 32) if k % bk == 0)
    return 128, 128 if n % 128 == 0 else 64, block_k


if HAS_TRITON:

    @triton.jit(do_not_specialize=["N"])
    def _mxfp4_grouped_gemm_kernel(
        a_ptr,
        as_ptr,
        b_ptr,
        bs_ptr,
        out_ptr,
        eo_ptr,
        bo_ptr,
        stride_be,
        stride_bse,
        N,
        K: tl.constexpr,
        COLS_PAD: tl.constexpr,
        N_COL_GROUPS: tl.constexpr,
        E: tl.constexpr,
        STEPS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        sf_m0 = (pid // N_COL_GROUPS) * BM
        e1, sf_base, start, cnt = _locate_expert(bo_ptr, eo_ptr, sf_m0, E, STEPS)
        sf_base = tl.max(sf_base, axis=0)
        start = tl.max(start, axis=0)
        cnt = tl.max(cnt, axis=0)
        if cnt == 0:
            return
        e64 = tl.max(e1, axis=0).to(tl.int64)
        # Rows of this tile inside the expert's swizzled scale block.
        local_r = sf_m0 - sf_base + tl.arange(0, BM)
        valid_row = local_r < cnt
        rows64 = (start + local_r).to(tl.int64)[:, None]
        n = (pid % N_COL_GROUPS) * BN + tl.arange(0, BN)
        n_ok = (n < N)[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(K // BK):
            packed = kb * (BK // 2) + tl.arange(0, BK // 2)
            g = kb * (BK // 32) + tl.arange(0, BK // 32)
            a = tl.load(
                a_ptr + rows64 * (K // 2) + packed[None, :],
                valid_row[:, None],
                other=0,
            )
            # A `BM`-row tile never crosses an expert's swizzled scale block.
            a_scale = tl.load(
                as_ptr
                + sf_base * COLS_PAD
                + _swizzle_idx(local_r[:, None], g[None, :], COLS_PAD),
                valid_row[:, None],
                other=0,
            )
            w = tl.load(
                b_ptr
                + e64 * stride_be
                + n[None, :].to(tl.int64) * (K // 2)
                + packed[:, None],
                n_ok,
                other=0,
            )
            # `tl.dot_scaled` takes the rhs scales untransposed, `(BN, BK // 32)`.
            w_scale = tl.load(
                bs_ptr
                + e64 * stride_bse
                + _swizzle_idx(n[:, None], g[None, :], COLS_PAD),
                n_ok.trans(),
                other=0,
            )
            acc = tl.dot_scaled(a, a_scale, "e2m1", w, w_scale, "e2m1", acc)
        tl.store(
            out_ptr + rows64 * N + n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            valid_row[:, None] & n_ok,
        )


def wush_mxfp4_grouped_gemm_triton(
    out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
) -> torch.Tensor:
    """MXFP4 x MXFP4 grouped GEMM with `tl.dot_scaled`, no host sync.

    Follows the convention of `cutlass_mxfp4_moe_mm`: expert `e` reads the rows
    `expert_offsets[e]:expert_offsets[e + 1]` of `a`, its scales at the
    swizzled rows `blockscale_offsets[e]`, and the weights `b[e]`.

    Args:
        out: `(M_perm, N)` output in a bf16 / fp16 / fp32 dtype. Rows outside
            every expert range are left untouched.
        a: `(M_perm, K // 2)` `uint8` packed E2M1 activations.
        b: `(E, N, K // 2)` `uint8` packed E2M1 weights.
        a_scales: `(sum_e round_up(count_e, 128), round_up(K // 32, 4))`
            `uint8` E8M0 scales in the 128x4 layout.
        b_scales: `(E, ...)` `uint8` E8M0 scales; expert `e` holds the
            flattened `(round_up(N, 128), round_up(K // 32, 4))` 128x4 layout.
        expert_offsets: `(E + 1,)` permuted row ranges per expert.
        blockscale_offsets: `(E + 1,)` swizzled scale row ranges per expert,
            multiples of 128.

    Returns:
        `out`.

    """
    n, k, e = b.size(1), 2 * b.size(2), b.size(0)
    cols_pad = round_up(k // _MXFP4_GROUP, 4)
    assert a_scales.ndim == 2 and a_scales.size(1) == cols_pad, (
        "a_scales must be 2D with the padded K // 32 columns"
    )
    assert b_scales.size(0) == e and b_scales.stride(0) % (128 * cols_pad) == 0, (
        "each expert needs a whole number of 128-row swizzled scale blocks"
    )
    if a.size(0) == 0:
        return out
    bm, bn, bk = _mxfp4_gemm_tiles(n, k)
    _mxfp4_grouped_gemm_kernel[
        (triton.cdiv(a_scales.size(0), bm) * triton.cdiv(n, bn),)
    ](
        a,
        _view_u8(a_scales),
        b,
        _view_u8(b_scales),
        out,
        expert_offsets,
        blockscale_offsets,
        b.stride(0),
        b_scales.stride(0),
        n,
        K=k,
        COLS_PAD=cols_pad,
        N_COL_GROUPS=triton.cdiv(n, bn),
        E=e,
        STEPS=_search_steps(e),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=8,
        num_stages=2,
    )
    return out


def wush_mxfp4_grouped_gemm_b12x_loop(
    out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
) -> torch.Tensor:
    """MXFP4 grouped GEMM as one FlashInfer `b12x` GEMM per non-empty expert.

    Reads the offsets on the host, so it syncs and is not CUDA Graph safe;
    use `wush_mxfp4_grouped_gemm_triton` on the capture path.

    Args:
        out: `(M_perm, N)` output in a bf16 / fp16 / fp32 dtype.
        a: `(M_perm, K // 2)` `uint8` packed E2M1 activations.
        b: `(E, N, K // 2)` `uint8` packed E2M1 weights.
        a_scales: `(sum_e round_up(count_e, 128), round_up(K // 32, 4))`
            `uint8` E8M0 scales in the 128x4 layout.
        b_scales: `(E, ...)` `uint8` E8M0 scales; expert `e` holds the
            flattened `(round_up(N, 128), round_up(K // 32, 4))` 128x4 layout.
        expert_offsets: `(E + 1,)` permuted row ranges per expert.
        blockscale_offsets: `(E + 1,)` swizzled scale row ranges per expert.

    Returns:
        `out`.

    """
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    n, k = b.size(1), 2 * b.size(2)
    scale_cols = round_up(k // _MXFP4_GROUP, 4)
    expert_ids = expert_offsets.tolist()
    scale_rows = blockscale_offsets.tolist()
    for e in range(len(expert_ids) - 1):
        start, end = expert_ids[e], expert_ids[e + 1]
        if start == end:
            continue
        out[start:end] = flashinfer_scaled_fp4_mm(
            a[start:end],
            b[e],
            a_scales[scale_rows[e] : scale_rows[e] + round_up(end - start, 128)],
            b_scales[e].reshape(round_up(n, 128), scale_cols),
            None,
            out.dtype,
            backend="b12x",
            block_size=_MXFP4_GROUP,
            use_nvfp4=False,
        )
    return out


def wush_grouped_fp4_gemm_emulation(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    is_mxfp4: bool,
    out_dtype: torch.dtype,
    alphas: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact (dequantize, then fp32 matmul) reference of the grouped FP4 GEMM.

    Args:
        a: `(M_perm, K // 2)` `uint8` packed E2M1 activations.
        b: `(E, N, K // 2)` `uint8` packed E2M1 weights.
        a_scales: `(sum_e round_up(count_e, 128), round_up(K // G, 4))`
            swizzled scales of `a`, E8M0 for MXFP4 / E4M3 for NVFP4, also
            accepted as their `uint8` view.
        b_scales: `(E, ...)` swizzled scales, laid out as in
            `wush_mxfp4_grouped_gemm_triton`.
        expert_offsets: `(E + 1,)` permuted row ranges per expert.
        blockscale_offsets: `(E + 1,)` swizzled scale row ranges per expert.
        is_mxfp4: `a_scales` / `b_scales` are E8M0 with `G = 32` rather than
            E4M3 with `G = 16`.
        out_dtype: output dtype (bf16 / fp16 / fp32).
        alphas: optional per-expert `(E,)` output gain.

    Returns:
        `(M_perm, N)` zeros outside every expert range.

    """
    group = _MXFP4_GROUP if is_mxfp4 else 16
    k, n, e = 2 * b.size(2), b.size(1), b.size(0)
    # `uint8` views of E8M0 scales must be read as fp8, not as integers.
    scale_dtype = _SCALE_DTYPE[is_mxfp4]
    a_scales, b_scales = a_scales.view(scale_dtype), b_scales.view(scale_dtype)
    out = torch.zeros((a.size(0), n), dtype=out_dtype, device=a.device)
    weights = [None] * e
    for ex in range(e):
        start, end = expert_offsets[ex].item(), expert_offsets[ex + 1].item()
        if start == end:
            continue
        if weights[ex] is None:
            weights[ex] = wush_dequantize_fp4_torch(
                b[ex],
                unswizzle_fp4_scales_torch(b_scales[ex], n, k // group),
                1.0,
                torch.float32,
            )
        sf = blockscale_offsets[ex].item()
        rows = round_up(end - start, 128)
        act = wush_dequantize_fp4_torch(
            a[start:end],
            unswizzle_fp4_scales_torch(
                a_scales[sf : sf + rows], end - start, k // group
            ),
            1.0,
            torch.float32,
        )
        y = act @ weights[ex].t()
        if alphas is not None:
            y = y * _pick_per_expert(alphas, ex)
        out[start:end] = y.to(out_dtype)
    return out
