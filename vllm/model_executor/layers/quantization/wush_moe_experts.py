# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WUSH FP4 (MXFP4 / NVFP4) fused MoE experts."""

from dataclasses import dataclass

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.wush_moe_triton_ops import (
    compute_moe_mm_data_torch,
    shuffle_rows_torch,
    triton_mxfp4_dot_scaled_supported,
    wush_grouped_fp4_gemm_emulation,
    wush_grouped_transform_quantize_fp4,
    wush_moe_gather_fp4_and_swizzle,
    wush_moe_silu_mul_transform_quantize_fp4,
    wush_mxfp4_grouped_gemm_b12x_loop,
    wush_mxfp4_grouped_gemm_triton,
)
from vllm.model_executor.layers.quantization.utils.wush_triton_ops import (
    wush_transform_quantize_fp4,
)


def select_wush_moe_backend(fmt: str, backend_cfg: str, device: torch.device) -> str:
    """Pick the grouped GEMM backend for a WUSH FP4 MoE layer.

    Args:
        fmt: `"nvfp4"` or `"mxfp4"`.
        backend_cfg: `"auto"`, `"cutlass"`, `"flashinfer"`, `"triton"`,
            `"b12x"` or `"emulation"`.
        device: device the layer runs on.

    Returns:
        One of `cutlass_nvfp4`, `cutlass_mxfp4`, `triton_mxfp4`,
        `b12x_mxfp4` or `emulation`.

    """
    if backend_cfg == "emulation" or not _is_blackwell(device):
        return "emulation"
    from vllm.utils.flashinfer import has_flashinfer_b12x_gemm

    # (major, minor), e.g. (10, 0) for SM100 and (12, 0) for SM120 -> 100 / 120
    major, minor = torch.cuda.get_device_capability(device)
    cc = major * 10 + minor
    if fmt == "nvfp4":
        if backend_cfg in ("auto", "cutlass", "flashinfer", "b12x"):
            return "cutlass_nvfp4"
        return "emulation"
    if 100 <= cc < 120:
        return "cutlass_mxfp4"
    if backend_cfg == "b12x" and has_flashinfer_b12x_gemm():
        return "b12x_mxfp4"
    if triton_mxfp4_dot_scaled_supported():
        return "triton_mxfp4"
    if has_flashinfer_b12x_gemm():
        return "b12x_mxfp4"
    return "emulation"


def _is_blackwell(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


@dataclass
class WushMoELayerState:
    fmt: str
    group_size: int
    is_mxfp4: bool
    backend: str
    hidden_size: int
    hidden_size_padded: int
    intermediate_size: int
    intermediate_size_padded: int
    shared_w13_t: bool
    split_w13_shards: bool
    w13_scale_swizzled: torch.Tensor
    w2_scale_swizzled: torch.Tensor
    w13_transform: torch.Tensor | None
    w2_transform: torch.Tensor | None
    a1_ss: torch.Tensor
    a1_gs: torch.Tensor
    a2_ss: torch.Tensor
    a2_gs: torch.Tensor
    w13_alphas: torch.Tensor
    w2_alphas: torch.Tensor
    w1_e2m1: torch.Tensor | None = None
    w3_e2m1: torch.Tensor | None = None
    w1_scale_swizzled: torch.Tensor | None = None
    w3_scale_swizzled: torch.Tensor | None = None
    w1_transform: torch.Tensor | None = None
    w3_transform: torch.Tensor | None = None
    a1_w1_ss: torch.Tensor | None = None
    a1_w1_gs: torch.Tensor | None = None
    a1_w3_ss: torch.Tensor | None = None
    a1_w3_gs: torch.Tensor | None = None
    w1_alphas: torch.Tensor | None = None
    w3_alphas: torch.Tensor | None = None
    prequant_input: tuple[torch.Tensor, torch.Tensor] | None = None


def _shuffle_rows(
    x: torch.Tensor, dst2src_map: torch.Tensor, use_cuda_op: bool
) -> torch.Tensor:
    if use_cuda_op:
        return ops.shuffle_rows(x, dst2src_map.to(torch.int32))
    return shuffle_rows_torch(x, dst2src_map)


def _row_expert_ids(
    num_rows: int, expert_offsets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each grouped row to its owning local expert id without host sync."""
    num_experts = expert_offsets.numel() - 1
    row_idx = torch.arange(
        num_rows, device=expert_offsets.device, dtype=expert_offsets.dtype
    )
    valid = row_idx < expert_offsets[-1]
    # Expert `e` owns `[expert_offsets[e], expert_offsets[e + 1])`; `right=True`
    # skips empty experts where `expert_offsets[e] == expert_offsets[e + 1]`.
    expert_ids = (
        torch.searchsorted(expert_offsets[1:], row_idx, right=True)
        .clamp_(max=num_experts - 1)
        .to(torch.long)
    )
    return expert_ids, valid


def _scale_by_expert(c1: torch.Tensor, expert_offsets: torch.Tensor, alphas) -> None:
    if c1.size(0) == 0 or expert_offsets.numel() <= 1:
        return
    expert_ids, valid = _row_expert_ids(c1.size(0), expert_offsets)
    scale = torch.where(valid, alphas[expert_ids].to(c1.dtype), c1.new_ones(()))
    c1.mul_(scale.unsqueeze(-1))


def _grouped_mm_data(
    local_topk_ids: torch.Tensor,
    num_local_experts: int,
    n: int,
    k: int,
    use_cuda_op: bool,
) -> tuple[torch.Tensor, ...]:
    device = local_topk_ids.device
    if use_cuda_op:
        expert_offsets = torch.empty(
            (num_local_experts + 1,), dtype=torch.int32, device=device
        )
        blockscale_offsets = torch.empty_like(expert_offsets)
        problem_sizes1 = torch.empty(
            (num_local_experts, 3), dtype=torch.int32, device=device
        )
        problem_sizes2 = torch.empty_like(problem_sizes1)
        a_map = torch.empty((local_topk_ids.numel(),), dtype=torch.int32, device=device)
        c_map = torch.empty_like(a_map)
        ops.get_cutlass_moe_mm_data(
            local_topk_ids,
            expert_offsets,
            problem_sizes1,
            problem_sizes2,
            a_map,
            c_map,
            num_local_experts,
            n,
            k,
            blockscale_offsets,
            is_gated=True,
        )
        return (
            expert_offsets,
            blockscale_offsets,
            problem_sizes1,
            problem_sizes2,
            a_map,
            c_map,
        )
    return compute_moe_mm_data_torch(
        local_topk_ids, num_local_experts, n, k, is_gated=True
    )


class WushFp4Experts(mk.FusedMoEExpertsModular):
    """WUSH FP4 grouped GEMM experts for the modular fused MoE kernel."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        state: WushMoELayerState,
    ) -> None:
        super().__init__(moe_config, quant_config)
        self.state = state

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @classmethod
    def _supports_current_device(cls) -> bool:
        return True

    @classmethod
    def _supports_no_act_and_mul(cls) -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_all2all_kernels

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @classmethod
    def is_monolithic(cls) -> bool:
        return False

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        state = self.state
        workspace1 = (
            M * topk,
            max(2 * state.intermediate_size_padded, state.hidden_size),
        )
        workspace2 = (M * topk, state.intermediate_size_padded)
        output = (M, state.hidden_size)
        return (workspace1, workspace2, output)

    def _run_grouped_gemm(
        self,
        out: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        a_s: torch.Tensor,
        b_s: torch.Tensor,
        alphas: torch.Tensor | None,
        problem_sizes: torch.Tensor,
        expert_offsets: torch.Tensor,
        blockscale_offsets: torch.Tensor,
    ) -> None:
        backend = self.state.backend
        if backend == "cutlass_nvfp4":
            ops.cutlass_fp4_moe_mm(
                out,
                a_q,
                b_q,
                a_s.view(torch.float8_e4m3fn),
                b_s.view(torch.float8_e4m3fn),
                alphas,
                problem_sizes,
                expert_offsets[:-1],
                blockscale_offsets[:-1],
            )
        elif backend == "cutlass_mxfp4":
            ops.cutlass_mxfp4_moe_mm(
                out,
                a_q,
                b_q,
                a_s.view(torch.uint8),
                b_s.view(torch.uint8),
                problem_sizes,
                expert_offsets[:-1],
                blockscale_offsets[:-1],
            )
        elif backend == "triton_mxfp4":
            wush_mxfp4_grouped_gemm_triton(
                out,
                a_q,
                b_q,
                a_s.view(torch.uint8),
                b_s.view(torch.uint8),
                expert_offsets,
                blockscale_offsets,
            )
        elif backend == "b12x_mxfp4":
            wush_mxfp4_grouped_gemm_b12x_loop(
                out,
                a_q,
                b_q,
                a_s.view(torch.uint8),
                b_s.view(torch.uint8),
                expert_offsets,
                blockscale_offsets,
            )
        else:
            out.copy_(
                wush_grouped_fp4_gemm_emulation(
                    a_q,
                    b_q,
                    a_s,
                    b_s,
                    expert_offsets,
                    blockscale_offsets,
                    self.state.is_mxfp4,
                    out.dtype,
                    alphas=None if self.state.is_mxfp4 else alphas,
                )
            )

    def _gemm1(
        self,
        c1: torch.Tensor,
        x_pad: torch.Tensor,
        prequant: tuple[torch.Tensor, torch.Tensor] | None,
        w13: torch.Tensor,
        meta: tuple[torch.Tensor, ...],
        use_cuda_op: bool,
    ) -> None:
        state = self.state
        expert_offsets, blockscale_offsets, problem_sizes1, _, a_map, _ = meta
        gs, mx = state.group_size, state.is_mxfp4
        i_pad = state.intermediate_size_padded

        def run(out, b, b_s, alphas, ps):
            if prequant is not None:
                a_q, a_s = wush_moe_gather_fp4_and_swizzle(
                    prequant[0],
                    prequant[1],
                    a_map,
                    expert_offsets,
                    blockscale_offsets,
                    gs,
                    mx,
                )
            else:
                a_q, a_s = wush_transform_quantize_fp4(
                    x_pad,
                    state.w13_transform,
                    gs,
                    mx,
                    state.a1_ss,
                    state.a1_gs,
                    swizzle=False,
                )
                a_q, a_s = wush_moe_gather_fp4_and_swizzle(
                    a_q, a_s, a_map, expert_offsets, blockscale_offsets, gs, mx
                )
            self._run_grouped_gemm(
                out, a_q, b, a_s, b_s, alphas, ps, expert_offsets, blockscale_offsets
            )

        if state.split_w13_shards:
            x_perm = _shuffle_rows(x_pad, a_map, use_cuda_op)
            ps_half = problem_sizes1.clone()
            ps_half[:, 1] = i_pad
            a1_q, a1_s = wush_grouped_transform_quantize_fp4(
                x_perm,
                state.w1_transform,
                expert_offsets,
                blockscale_offsets,
                gs,
                mx,
                state.a1_w1_ss,
                state.a1_w1_gs,
            )
            # CUTLASS rejects a non-contiguous (stride `2 * i_pad`) output.
            c1_w1 = torch.empty(
                (x_perm.size(0), i_pad), dtype=c1.dtype, device=c1.device
            )
            self._run_grouped_gemm(
                c1_w1,
                a1_q,
                state.w1_e2m1,
                a1_s,
                state.w1_scale_swizzled,
                state.w1_alphas,
                ps_half,
                expert_offsets,
                blockscale_offsets,
            )
            a3_q, a3_s = wush_grouped_transform_quantize_fp4(
                x_perm,
                state.w3_transform,
                expert_offsets,
                blockscale_offsets,
                gs,
                mx,
                state.a1_w3_ss,
                state.a1_w3_gs,
            )
            c1_w3 = torch.empty_like(c1_w1)
            self._run_grouped_gemm(
                c1_w3,
                a3_q,
                state.w3_e2m1,
                a3_s,
                state.w3_scale_swizzled,
                state.w3_alphas,
                ps_half,
                expert_offsets,
                blockscale_offsets,
            )
            c1[:, :i_pad].copy_(c1_w1)
            c1[:, i_pad:].copy_(c1_w3)
        elif state.shared_w13_t:
            run(c1, w13, state.w13_scale_swizzled, state.w13_alphas, problem_sizes1)
        else:
            x_perm = _shuffle_rows(x_pad, a_map, use_cuda_op)
            a1_q, a1_s = wush_grouped_transform_quantize_fp4(
                x_perm,
                state.w13_transform,
                expert_offsets,
                blockscale_offsets,
                gs,
                mx,
                state.a1_ss,
                state.a1_gs,
            )
            self._run_grouped_gemm(
                c1,
                a1_q,
                w13,
                a1_s,
                state.w13_scale_swizzled,
                state.w13_alphas,
                problem_sizes1,
                expert_offsets,
                blockscale_offsets,
            )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> mk.UnfinalizedMoEOutput | None:
        state = self.state
        if hidden_states.size(0) == 0:
            return None
        prequant = state.prequant_input
        state.prequant_input = None

        if expert_map is not None:
            local_topk_ids = expert_map[topk_ids.to(torch.long)].to(torch.int32)
        else:
            local_topk_ids = topk_ids.to(torch.int32)
        num_local_experts = w2.size(0)

        if apply_router_weight_on_input:
            assert topk_ids.size(1) == 1
            hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
            prequant = None

        h, h_pad = state.hidden_size, state.hidden_size_padded
        if h_pad > h:
            x_pad = torch.zeros(
                (hidden_states.size(0), h_pad),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            x_pad[:, :h] = hidden_states
        else:
            x_pad = hidden_states
        use_cuda_op = x_pad.is_cuda and state.backend != "emulation"
        meta = _grouped_mm_data(
            local_topk_ids,
            num_local_experts,
            state.intermediate_size_padded,
            h_pad,
            use_cuda_op,
        )
        expert_offsets, blockscale_offsets, problem_sizes1, problem_sizes2, _, c_map = (
            meta
        )
        # GEMM2 N must match the un-padded rows of `w2`.
        problem_sizes2[:, 1] = w2.size(1)

        m, topk = hidden_states.size(0), topk_ids.size(1)
        i_pad = state.intermediate_size_padded
        c1 = workspace13[: m * topk, : 2 * i_pad]
        if workspace13.stride(0) != 2 * i_pad:
            # `2 * i_pad < hidden`: the GEMMs write rows at stride `2 * i_pad`.
            c1 = workspace13.flatten()[: m * topk * 2 * i_pad].view(m * topk, 2 * i_pad)
        self._gemm1(c1, x_pad, prequant, w1, meta, use_cuda_op)

        # Only the NVFP4 CUTLASS GEMM scales in its epilogue. Every MXFP4
        # backend (the emulation included) folds `alpha1` into the quantize
        # and the w2 alpha into the routing weights instead.
        no_epilogue_alpha = state.is_mxfp4
        if state.split_w13_shards and no_epilogue_alpha:
            _scale_by_expert_half(c1, expert_offsets, state.w1_alphas, state.w3_alphas)
            alpha1_fused = None
        else:
            alpha1_fused = state.w13_alphas if no_epilogue_alpha else None

        if activation == MoEActivation.SILU:
            a2_q, a2_s = wush_moe_silu_mul_transform_quantize_fp4(
                c1,
                state.w2_transform,
                expert_offsets,
                blockscale_offsets,
                state.group_size,
                state.is_mxfp4,
                state.a2_ss,
                state.a2_gs,
                alpha1=alpha1_fused,
            )
        else:
            if alpha1_fused is not None:
                _scale_by_expert(c1, expert_offsets, alpha1_fused)
            a2 = apply_moe_activation(activation, workspace2, c1)
            a2_q, a2_s = wush_grouped_transform_quantize_fp4(
                a2,
                state.w2_transform,
                expert_offsets,
                blockscale_offsets,
                state.group_size,
                state.is_mxfp4,
                state.a2_ss,
                state.a2_gs,
            )

        out_h = w2.size(1)
        # `c1` is dead once `a2` is quantized; reuse its rows for GEMM2.
        c3 = workspace13.view(-1)[: m * topk * out_h].view(m * topk, out_h)
        self._run_grouped_gemm(
            c3,
            a2_q,
            w2,
            a2_s,
            state.w2_scale_swizzled,
            state.w2_alphas,
            problem_sizes2,
            expert_offsets,
            blockscale_offsets,
        )
        c3 = _shuffle_rows(c3, c_map, use_cuda_op)

        valid_mask = (local_topk_ids >= 0).to(torch.float32)
        if apply_router_weight_on_input:
            eff_w = valid_mask
        else:
            eff_w = topk_weights.to(torch.float32) * valid_mask
        if no_epilogue_alpha:
            alpha_idx = local_topk_ids.clamp(min=0).to(torch.long)
            eff_w = eff_w * state.w2_alphas[alpha_idx].to(torch.float32)
        output.copy_(
            (c3.view(m, topk, out_h).to(torch.float32) * eff_w.unsqueeze(-1))
            .sum(dim=1)
            .to(output.dtype)
        )
        return None


def _scale_by_expert_half(
    c1: torch.Tensor, expert_offsets: torch.Tensor, w1_alphas, w3_alphas
) -> None:
    if c1.size(0) == 0 or expert_offsets.numel() <= 1:
        return
    i_pad = c1.size(1) // 2
    expert_ids, valid = _row_expert_ids(c1.size(0), expert_offsets)
    one = c1.new_ones(())
    s1 = torch.where(valid, w1_alphas[expert_ids].to(c1.dtype), one).unsqueeze(-1)
    s3 = torch.where(valid, w3_alphas[expert_ids].to(c1.dtype), one).unsqueeze(-1)
    c1[:, :i_pad].mul_(s1)
    c1[:, i_pad:].mul_(s3)
