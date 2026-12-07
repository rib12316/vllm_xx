# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""WUSH FP4 (W4A4) MoE: weight loading for `RoutedExperts` layers.

Each local expert holds packed FP4 `w13` / `w2` codes, per-group FP8 scales, an
optional block `transform` per GEMM and three fp32 scalars. The format
(`mxfp4` / `nvfp4`) is read from the `scale_quant` dtype, transforms shared by
all experts are stored once, and weights are padded and swizzled for the FP4
GEMM backend after loading.
"""

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.wush_triton_ops import (
    swizzle_fp4_scales_torch,
    wush_transform_quantize_fp4,
)
from vllm.model_executor.layers.quantization.wush import (
    _FORMAT_GROUP_SIZES,
    _SCALE_FORMATS,
    _same_scalar,
    _same_transform,
)
from vllm.model_executor.layers.quantization.wush_moe_experts import (
    WushFp4Experts,
    WushMoELayerState,
    select_wush_moe_backend,
)
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
    )
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts,
    )
    from vllm.model_executor.layers.quantization.wush import WushConfig

logger = init_logger(__name__)

_SCALAR_SUFFIXES = (
    "weight_global_scale",
    "activation_global_scale",
    "activation_scale_scale",
)
_SCALE_DTYPES = {group: dtype for dtype, (_, group) in _SCALE_FORMATS.items()}
_SHARD_SLOTS = {"w1": 0, "gate": 0, "w3": 1, "up": 1}


class _TransformStaging:
    """Per-expert, per-slot staging of activation transforms.

    While every loaded tensor equals the first one only that reference is
    kept; the per-expert `slots` are allocated lazily on the first mismatch.
    """

    def __init__(self, num_experts: int, num_slots: int) -> None:
        self.ref: torch.Tensor | None = None
        self.all_same = True
        self.loaded_mask = [[False] * num_slots for _ in range(num_experts)]
        self.slots: list[list[torch.Tensor | None]] | None = None

    def put(self, expert: int, slot: int, value: torch.Tensor) -> None:
        if self.ref is None:
            self.ref = value
        elif not torch.equal(self.ref, value):
            if self.all_same:
                self.all_same = False
                self.slots = [
                    [self.ref if m else None for m in row] for row in self.loaded_mask
                ]
            assert self.slots is not None
            self.slots[expert][slot] = value
        self.loaded_mask[expert][slot] = True

    def get(self, expert: int, slot: int) -> torch.Tensor | None:
        if self.slots is not None:
            return self.slots[expert][slot]
        return self.ref if self.loaded_mask[expert][slot] else None

    @property
    def any_loaded(self) -> bool:
        return self.ref is not None


def _tp_info(moe: "FusedMoEConfig") -> tuple[int, int]:
    parallel: FusedMoEParallelConfig | None = getattr(moe, "moe_parallel_config", None)
    if parallel is not None:
        return parallel.tp_rank, parallel.tp_size
    return getattr(moe, "tp_rank", 0), getattr(moe, "tp_size", 1)


def _pad_transform(
    transform: torch.Tensor | None, blocks: int, group_size: int
) -> torch.Tensor | None:
    """Zero-pad the block dimension to `blocks`; 2-D transforms are kept."""
    # `(E, 1, G, G)` is one `(G, G)` matrix per expert, not a block axis.
    if transform is None or transform.ndim == 2 or transform.size(-3) == 1:
        return transform
    dim = transform.ndim - 3
    pad = blocks - transform.shape[dim]
    if pad > 0:
        shape = list(transform.shape)
        shape[dim] = pad
        transform = torch.cat([transform, transform.new_zeros(shape)], dim=dim)
    return transform


def _pad_expert_rows(tensor: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad `(E, R, C)` to `(E, rows, cols)` on the trailing dims."""
    out = tensor.new_zeros((tensor.shape[0], rows, cols))
    out[:, : tensor.shape[1], : tensor.shape[2]] = tensor
    return out


def _swizzle(scales: torch.Tensor) -> torch.Tensor:
    if scales.shape[0] == 0:
        return scales.new_empty((0, 128, round_up(scales.shape[2], 4)))
    return torch.stack(
        [swizzle_fp4_scales_torch(scales[e]) for e in range(scales.shape[0])]
    )


def _replace_default(tensor: torch.Tensor, default: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isnan(tensor), default, tensor)


def _pack(transforms: list[torch.Tensor | None], shared: bool) -> torch.Tensor | None:
    if all(t is None for t in transforms):
        return None
    if any(t is None for t in transforms):
        # An omitted per-expert transform (e.g. cold expert falling back to
        # identity 'I') is mathematically the identity block transform.
        ref = next(t for t in transforms if t is not None)
        eye = torch.eye(ref.shape[-1], dtype=ref.dtype, device=ref.device)
        if ref.ndim == 3:
            eye = eye.unsqueeze(0).expand_as(ref).contiguous()
        transforms = [eye if t is None else t for t in transforms]
        shared = False
    if shared:
        return transforms[0]
    if any(t.ndim == 3 for t in transforms) and any(t.ndim == 2 for t in transforms):
        n_blocks = next(t.shape[0] for t in transforms if t.ndim == 3)
        transforms = [
            t.unsqueeze(0).expand(n_blocks, -1, -1).contiguous() if t.ndim == 2 else t
            for t in transforms
        ]
    stacked: torch.Tensor = torch.stack(transforms)
    # Stacked `(G, G)` matrices give `(E, G, G)`, ambiguous with the shared
    # `(K // G, G, G)` form; a leading block axis makes it unambiguous.
    if stacked.ndim == 3:
        stacked = stacked.unsqueeze(1)
    return stacked


class WushFusedMoEMethod(FusedMoEMethodBase):
    """MoE method for WUSH FP4 (W4A4) expert layers."""

    def __init__(self, quant_config: "WushConfig", moe: "FusedMoEConfig") -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.fused_experts: WushFp4Experts | None = None

    @property
    def supports_eplb(self) -> bool:
        return False

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: "FusedMoEParallelConfig",
    ) -> tuple[int, int]:
        # Padding is deferred to `process_weights_after_loading` so that the
        # format (mxfp4 vs nvfp4) is read from the checkpoint first.
        return hidden_size, intermediate_size_per_partition

    # ---------------------------------------------------------------- loading

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        layer.wush_num_local_experts = num_experts
        layer.wush_hidden_size = hidden_size
        layer.wush_intermediate_size = intermediate_size_per_partition
        layer.wush_params_dtype = params_dtype
        layer.wush_global_num_experts = extra_weight_attrs.get(
            "global_num_experts", self.moe.num_experts
        )
        layer._wush_moe_staging = {
            "fmt": self.quant_config.format,
            "group_size": self.quant_config.group_size,
            "w13_t": _TransformStaging(num_experts, 2),
            "w2_t": _TransformStaging(num_experts, 1),
            "w13_loaded": [[False, False] for _ in range(num_experts)],
            "w2_loaded": [False] * num_experts,
        }

        fmt = self.quant_config.format
        scale_dtype = _SCALE_DTYPES[_FORMAT_GROUP_SIZES[fmt]] if fmt else None
        e, i = num_experts, intermediate_size_per_partition

        def register(name: str, data: torch.Tensor) -> None:
            param = nn.Parameter(data, requires_grad=False)
            param._wush_direct_fused = True  # type: ignore[attr-defined]
            param.weight_loader = self._make_weight_loader(layer, name)
            layer.register_parameter(name, param)

        register(
            "w13_e2m1", torch.zeros((e, 2 * i, hidden_size // 2), dtype=torch.uint8)
        )
        if scale_dtype is not None:
            group_size = _FORMAT_GROUP_SIZES[fmt]
            register(
                "w13_scale_quant",
                torch.zeros((e, 2 * i, hidden_size // group_size), dtype=scale_dtype),
            )
        else:
            register("w13_scale_quant", torch.empty(0, dtype=torch.uint8))
        register("w13_transform", torch.empty(0, dtype=params_dtype))
        for suffix in _SCALAR_SUFFIXES:
            register(
                f"w13_{suffix}",
                torch.full((e, 2), float("nan"), dtype=torch.float32),
            )
        register("w2_e2m1", torch.zeros((e, hidden_size, i // 2), dtype=torch.uint8))
        if scale_dtype is not None:
            group_size = _FORMAT_GROUP_SIZES[fmt]
            register(
                "w2_scale_quant",
                torch.zeros((e, hidden_size, i // group_size), dtype=scale_dtype),
            )
        else:
            register("w2_scale_quant", torch.empty(0, dtype=torch.uint8))
        register("w2_transform", torch.empty(0, dtype=params_dtype))
        for suffix in _SCALAR_SUFFIXES:
            register(
                f"w2_{suffix}",
                torch.full((e,), float("nan"), dtype=torch.float32),
            )

    def _make_weight_loader(self, layer: "RoutedExperts", name: str):
        def weight_loader(
            param: nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str | None = None,
            expert_id: int = -1,
            return_success: bool = False,
        ) -> bool | None:
            success = self._load(
                layer, name, param, loaded_weight, weight_name, shard_id, expert_id
            )
            return success if return_success else None

        return weight_loader

    def _local_experts(
        self,
        layer: "RoutedExperts",
        expert_id: int,
        loaded_weight: torch.Tensor,
    ) -> list[tuple[int, int]] | None:
        """Return `(local, checkpoint expert index)` pairs touched by a tensor.

        The checkpoint index is `-1` when the tensor is not expert-indexed and
        is broadcast to every local expert.
        """
        if expert_id >= 0:
            local = layer._map_global_expert_id_to_local_expert_id(expert_id)
            return [(local, -1)] if local != -1 else None
        num_global = layer.wush_global_num_experts
        indexed = loaded_weight.shape[0] == num_global and (
            loaded_weight.dim() >= 3
            or (loaded_weight.dim() == 2 and loaded_weight.size(1) == 2)
            or loaded_weight.numel() == num_global > 1
        )
        pairs = []
        for ge in range(num_global):
            local = layer._map_global_expert_id_to_local_expert_id(ge)
            if local != -1:
                pairs.append((local, ge if indexed else -1))
        return pairs

    def _load(
        self,
        layer: "RoutedExperts",
        name: str,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str | None,
        expert_id: int,
    ) -> bool:
        pairs = self._local_experts(layer, expert_id, loaded_weight)
        if not pairs:
            return False
        for local, index in pairs:
            item = (
                loaded_weight.detach() if index < 0 else loaded_weight.detach()[index]
            )
            self._load_one(layer, name, param, item, weight_name, shard_id, local)
        return True

    def _load_one(
        self,
        layer: "RoutedExperts",
        name: str,
        param: nn.Parameter,
        item: torch.Tensor,
        weight_name: str,
        shard_id: str | None,
        local: int,
    ) -> None:
        staging = layer._wush_moe_staging
        is_w13 = name.startswith("w13_")
        kind = name.split("_", 1)[1]
        tp_rank, tp_size = _tp_info(self.moe)
        hidden = layer.wush_hidden_size
        inter = layer.wush_intermediate_size
        inter_full = inter * tp_size

        if kind in ("e2m1", "scale_quant"):
            if kind == "e2m1":
                div = 2
            else:
                fmt, group_size = _SCALE_FORMATS.get(item.dtype, (None, 0))
                if group_size == 0:
                    raise ValueError(
                        f"scale_quant must be float8_e8m0fnu or float8_e4m3fn, got "
                        f"{item.dtype}"
                    )
                self._ensure_scale_params(layer, fmt, group_size, item.dtype)
                div = group_size
            local_rows = inter if is_w13 else layer.wush_hidden_size
            expected_cols = hidden // div if is_w13 else inter // div
            for part, slot in self._split(
                item, is_w13, inter_full, weight_name, shard_id
            ):
                if tp_size > 1 and is_w13 and part.shape[0] == inter_full:
                    part = part.narrow(0, tp_rank * inter, inter)
                if tp_size > 1 and not is_w13 and part.shape[-1] == inter_full // div:
                    part = part.narrow(1, tp_rank * (inter // div), inter // div)
                if part.shape != (local_rows, expected_cols):
                    raise ValueError(
                        f"{weight_name}: expected shape "
                        f"{(local_rows, expected_cols)}, got "
                        f"{tuple(part.shape)}"
                    )
                if is_w13:
                    param.data[local, slot * inter : (slot + 1) * inter].copy_(part)
                    staging["w13_loaded"][local][slot] = True
                else:
                    param.data[local].copy_(part)
                    staging["w2_loaded"][local] = True
        elif kind == "transform":
            transform = item.to(device=param.device, dtype=layer.wush_params_dtype)
            if is_w13:
                group_size = transform.shape[-1]
                if transform.ndim == 3 and transform.shape[0] != hidden // group_size:
                    raise ValueError(
                        f"transform {tuple(transform.shape)} does not match hidden "
                        f"size {hidden}"
                    )
                slots = (
                    [0, 1] if shard_id not in _SHARD_SLOTS else [_SHARD_SLOTS[shard_id]]
                )
                for slot in slots:
                    staging["w13_t"].put(local, slot, transform.clone())
            else:
                if transform.ndim == 3:
                    group_size = transform.shape[-1]
                    if tp_size > 1:
                        start = tp_rank * (inter // group_size)
                        transform = transform.narrow(0, start, inter // group_size)
                staging["w2_t"].put(local, 0, transform.clone())
        elif kind in _SCALAR_SUFFIXES:
            values = item.reshape(-1)
            if is_w13:
                slot = _SHARD_SLOTS.get(shard_id)
                if slot is None:
                    # A fused tensor carries one value for both shards or
                    # the w1 and w3 values.
                    if values.numel() == 1:
                        param.data[local, 0] = param.data[local, 1] = float(
                            values[0].item()
                        )
                    elif values.numel() == 2:
                        param.data[local, 0] = float(values[0].item())
                        param.data[local, 1] = float(values[1].item())
                    else:
                        raise ValueError(
                            f"{weight_name}: scalar needs a w1/w3 shard id"
                        )
                else:
                    param.data[local, slot] = float(values[0].item())
            else:
                param.data[local] = float(values[0].item())
        else:
            raise ValueError(f"Unknown WUSH MoE parameter {name}")

    def _split(
        self,
        item: torch.Tensor,
        is_w13: bool,
        inter_full: int,
        weight_name: str,
        shard_id: str | None,
    ) -> list[tuple[torch.Tensor, int]]:
        """Split a fused `w13` tensor into `(w1, w3)` rows (or pass through)."""
        if not is_w13:
            return [(item, 0)]
        rows = item.shape[0]
        if rows == 2 * inter_full:
            gate, up = item.chunk(2, dim=0)
            return [(gate, 0), (up, 1)]
        if rows == inter_full:
            slot = _SHARD_SLOTS.get(shard_id)
            if slot is None:
                lowered = weight_name.lower()
                if any(f"{h}_" in lowered for h in ("w1", "gate")):
                    slot = 0
                elif any(f"{h}_" in lowered for h in ("w3", "up")):
                    slot = 1
            if slot is None:
                raise ValueError(
                    f"{weight_name}: cannot tell gate from up for a {rows}-row tensor"
                )
            return [(item, slot)]
        raise ValueError(
            f"{weight_name}: expected {inter_full} or {2 * inter_full} rows, got {rows}"
        )

    def _ensure_scale_params(
        self, layer: "RoutedExperts", fmt: str, group_size: int, dtype: torch.dtype
    ) -> None:
        staging = layer._wush_moe_staging
        if staging["fmt"] not in (None, fmt) or staging["group_size"] not in (
            None,
            group_size,
        ):
            raise ValueError(
                f"checkpoint is {fmt}/{group_size} but the config says "
                f"{staging['fmt']}/{staging['group_size']}"
            )
        e, i = layer.wush_num_local_experts, layer.wush_intermediate_size
        # Called from `weight_loader`, outside any device context.
        device = layer.w13_e2m1.device
        if layer.w13_scale_quant.numel() == 0:
            hidden = layer.wush_hidden_size
            layer.w13_scale_quant.data = torch.zeros(
                (e, 2 * i, hidden // group_size), dtype=dtype, device=device
            )
        if layer.w2_scale_quant.numel() == 0:
            layer.w2_scale_quant.data = torch.zeros(
                (e, layer.wush_hidden_size, i // group_size), dtype=dtype, device=device
            )
        staging["fmt"], staging["group_size"] = fmt, group_size
        if layer.w13_scale_quant.dtype != dtype:
            raise ValueError(
                f"scale_quant dtype {dtype} does not match the already allocated "
                f"{layer.w13_scale_quant.dtype}"
            )

    # -------------------------------------------------------------- processing

    def process_weights_after_loading(self, layer: "RoutedExperts") -> None:
        e, hidden, inter = (
            layer.wush_num_local_experts,
            layer.wush_hidden_size,
            layer.wush_intermediate_size,
        )
        staging = layer._wush_moe_staging
        prefix = getattr(layer, "prefix", "<wush_moe>")
        device = layer.w13_e2m1.device

        w13_scale = layer.w13_scale_quant.data
        if w13_scale.numel() == 0 or layer.w2_scale_quant.numel() == 0:
            raise ValueError(f"scale_quant was not loaded for {prefix}")
        fmt, group_size = _SCALE_FORMATS[w13_scale.dtype]
        cfg = self.quant_config
        if cfg.format is not None and cfg.format != fmt:
            raise ValueError(
                f"{prefix}: checkpoint is {fmt} but the config says {cfg.format}"
            )
        if cfg.group_size is not None and cfg.group_size != group_size:
            raise ValueError(
                f"{prefix}: checkpoint group size {group_size} but the config "
                f"says {cfg.group_size}"
            )
        is_mx = fmt == "mxfp4"

        missing = [
            f"w13[{expert},{slot}]"
            for expert in range(e)
            for slot in range(2)
            if not staging["w13_loaded"][expert][slot]
        ]
        missing += [
            f"w2[{expert}]" for expert in range(e) if not staging["w2_loaded"][expert]
        ]
        if missing:
            raise ValueError(f"Missing WUSH weights for {prefix}: {missing}")

        default_w = 1.0 / 3.0 if is_mx else 0.1
        default_ss = 4.0 if is_mx else 6.0

        def scalars(prefix_name: str, slots: int) -> dict[str, torch.Tensor]:
            shape = (e, slots) if slots > 1 else (e,)
            w = _replace_default(
                getattr(layer, f"{prefix_name}_weight_global_scale").data,
                torch.full(shape, default_w, device=device),
            )
            a = _replace_default(
                getattr(layer, f"{prefix_name}_activation_global_scale").data, w
            )
            s = _replace_default(
                getattr(layer, f"{prefix_name}_activation_scale_scale").data,
                torch.full(shape, default_ss, device=device),
            )
            return {"w": w, "a": a, "s": s}

        w13 = scalars("w13", 2)
        w2 = scalars("w2", 1)

        w13_t = staging["w13_t"]
        split = False
        for expert in range(e):
            t1 = w13_t.get(expert, 0)
            t3 = w13_t.get(expert, 1) if w13_t.loaded_mask[expert][1] else t1
            if not _same_transform(t1, t3) or any(
                not _same_scalar(w13[k][expert, 0], w13[k][expert, 1])
                for k in ("w", "a", "s")
            ):
                split = True
        if split:
            logger.warning_once(
                "WUSH: %s has experts whose w1 and w3 transforms or scales "
                "differ; running separate gate and up GEMM inputs",
                prefix,
            )

        def collect(st: _TransformStaging, slot: int, fallback: int) -> list:
            return [
                st.get(expert, slot)
                if st.loaded_mask[expert][slot]
                else st.get(expert, fallback)
                for expert in range(e)
            ]

        ts = collect(w13_t, 0, 1)
        shared_w13 = not split and (
            (w13_t.all_same and not any(t is None for t in ts)) or not w13_t.any_loaded
        )
        if shared_w13:
            shared_w13 = all(
                _same_scalar(w13[k][0], w13[k][expert])
                for k in ("a", "s")
                for expert in range(e)
            )
        w2_st = staging["w2_t"]
        ts2 = collect(w2_st, 0, 0)
        shared_w2 = (
            w2_st.all_same and not any(t is None for t in ts2)
        ) or not w2_st.any_loaded

        act_dtype = layer.wush_params_dtype
        k_align = 128 if is_mx else 64
        h_pad, i_pad = round_up(hidden, k_align), round_up(inter, k_align)

        def finish_transform(
            transforms: list, shared: bool, blocks: int
        ) -> torch.Tensor | None:
            out = _pack(transforms, shared)
            if out is None:
                return None
            return (
                _pad_transform(out, blocks, group_size)
                .to(device=device, dtype=act_dtype)
                .contiguous()
            )

        def replace(name: str, data: torch.Tensor) -> None:
            setattr(layer, name, nn.Parameter(data, requires_grad=False))

        # gate rows first, then up rows, each padded to `i_pad`.
        gate = _pad_expert_rows(layer.w13_e2m1.data[:, :inter], i_pad, h_pad // 2)
        up = _pad_expert_rows(layer.w13_e2m1.data[:, inter:], i_pad, h_pad // 2)
        gate_s = _pad_expert_rows(w13_scale[:, :inter], i_pad, h_pad // group_size)
        up_s = _pad_expert_rows(w13_scale[:, inter:], i_pad, h_pad // group_size)
        w2_e2m1 = _pad_expert_rows(layer.w2_e2m1.data, hidden, i_pad // 2)
        w2_scale = _pad_expert_rows(
            layer.w2_scale_quant.data, hidden, i_pad // group_size
        )

        swizzled_w13 = _swizzle(torch.cat([gate_s, up_s], dim=1))
        swizzled_w2 = _swizzle(w2_scale)
        if split:
            swizzled_gate = _swizzle(gate_s)
            swizzled_up = _swizzle(up_s)
            if is_mx:
                swizzled_gate = swizzled_gate.view(torch.uint8)
                swizzled_up = swizzled_up.view(torch.uint8)
        if is_mx:
            swizzled_w13 = swizzled_w13.view(torch.uint8)
            swizzled_w2 = swizzled_w2.view(torch.uint8)

        w13_transform = finish_transform(ts, shared_w13, h_pad // group_size)
        w2_transform = finish_transform(ts2, shared_w2, i_pad // group_size)

        w13_w_dev = w13["w"].to(device)
        w13_a_dev = w13["a"].to(device)
        w13_s_dev = w13["s"].to(device)
        w2_w_dev, w2_a_dev, w2_s_dev = (w2[k].to(device) for k in ("w", "a", "s"))

        a1_gs = w13_a_dev[:, 0].contiguous()
        a1_ss = w13_s_dev[:, 0].contiguous()
        a2_gs = w2_a_dev[:1] if bool((w2_a_dev == w2_a_dev[0]).all()) else w2_a_dev
        a2_ss = w2_s_dev[:1] if bool((w2_s_dev == w2_s_dev[0]).all()) else w2_s_dev
        if not split and shared_w13:
            a1_gs, a1_ss = a1_gs[:1], a1_ss[:1]
        w13_alphas = (w13_a_dev[:, 0] * w13_w_dev[:, 0]).contiguous()
        w2_alphas = (w2_a_dev * w2_w_dev).contiguous()

        extra: dict[str, Any] = {}
        if split:
            t1 = finish_transform(collect(w13_t, 0, 0), False, h_pad // group_size)
            t3 = finish_transform(collect(w13_t, 1, 1), False, h_pad // group_size)
            extra = {
                "w1_e2m1": gate,
                "w3_e2m1": up,
                "w1_scale_swizzled": swizzled_gate,
                "w3_scale_swizzled": swizzled_up,
                "w1_transform": t1,
                "w3_transform": t3,
                "a1_w1_ss": w13_s_dev[:, 0].contiguous(),
                "a1_w3_ss": w13_s_dev[:, 1].contiguous(),
                "a1_w1_gs": w13_a_dev[:, 0].contiguous(),
                "a1_w3_gs": w13_a_dev[:, 1].contiguous(),
                "w1_alphas": (w13_a_dev[:, 0] * w13_w_dev[:, 0]).contiguous(),
                "w3_alphas": (w13_a_dev[:, 1] * w13_w_dev[:, 1]).contiguous(),
            }
            replace("w1_e2m1", gate)
            replace("w3_e2m1", up)

        shared_flag = bool(shared_w13) and not split
        w13_e2m1 = torch.cat([gate, up], dim=1)
        state = WushMoELayerState(
            fmt=fmt,
            group_size=group_size,
            is_mxfp4=is_mx,
            backend=select_wush_moe_backend(fmt, cfg.backend, device),
            hidden_size=hidden,
            hidden_size_padded=h_pad,
            intermediate_size=inter,
            intermediate_size_padded=i_pad,
            shared_w13_t=shared_flag,
            split_w13_shards=split,
            w13_scale_swizzled=swizzled_gate if split else swizzled_w13,
            w2_scale_swizzled=swizzled_w2,
            w13_transform=w13_transform,
            w2_transform=w2_transform,
            a1_ss=a1_ss,
            a1_gs=a1_gs,
            a2_ss=a2_ss,
            a2_gs=a2_gs,
            w13_alphas=w13_alphas,
            w2_alphas=w2_alphas,
            **extra,
        )
        replace("w13_e2m1", w13_e2m1)
        replace("w2_e2m1", w2_e2m1)
        replace("w13_scale_quant", torch.cat([gate_s, up_s], dim=1))
        replace("w2_scale_quant", w2_scale)
        if w13_transform is not None:
            replace("w13_transform", w13_transform)
        if w2_transform is not None:
            replace("w2_transform", w2_transform)
        for name, tensor in (
            ("w13_weight_global_scale", w13_w_dev),
            ("w13_activation_global_scale", w13_a_dev),
            ("w13_activation_scale_scale", w13_s_dev),
            ("w2_weight_global_scale", w2_w_dev),
            ("w2_activation_global_scale", w2_a_dev),
            ("w2_activation_scale_scale", w2_s_dev),
        ):
            replace(name, tensor)

        layer.wush_moe_state = state
        layer.wush_w13_shared_t = shared_flag
        layer.wush_w13_split_shards = split
        layer.wush_format = fmt
        layer.wush_backend = state.backend
        logger.info_once(
            "WUSH MoE %s layers on %s use the %s GEMM backend",
            fmt,
            device,
            state.backend,
        )
        del layer._wush_moe_staging

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.fused_experts = WushFp4Experts(self.moe, self.moe_quant_config, state)
        prepare_finalize = (
            maybe_make_prepare_finalize(
                moe=self.moe,
                quant_config=self.moe_quant_config,
                allow_new_interface=True,
            )
            or MoEPrepareAndFinalizeNoDPEPModular()
        )
        self.moe_kernel = FusedMoEKernel(prepare_finalize, self.fused_experts)

    def get_fused_moe_quant_config(self, layer: "RoutedExperts") -> FusedMoEQuantConfig:
        state: WushMoELayerState | None = getattr(layer, "wush_moe_state", None)
        if state is None:
            return FusedMoEQuantConfig.make(quant_dtype=self.quant_config.format)
        return FusedMoEQuantConfig.make(
            quant_dtype=state.fmt,
            w1_scale=state.w13_scale_swizzled,
            w2_scale=state.w2_scale_swizzled,
            g1_alphas=state.w13_alphas,
            g2_alphas=state.w2_alphas,
            a1_gscale=state.a1_gs,
            a2_gscale=state.a2_gs,
        )

    # ---------------------------------------------------------------- forward

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None" = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> "torch.Tensor | UnfinalizedMoEOutput":
        state = layer.wush_moe_state
        parallel = self.moe.moe_parallel_config
        on_input = getattr(layer, "apply_router_weight_on_input", False) or getattr(
            self.moe, "apply_router_weight_on_input", False
        )
        if (
            state.shared_w13_t
            and not state.split_w13_shards
            and not on_input
            and not parallel.use_all2all_kernels
            and x.size(0) > 0
        ):
            x_in = x
            if state.hidden_size_padded > state.hidden_size:
                x_in = torch.nn.functional.pad(
                    x, (0, state.hidden_size_padded - state.hidden_size)
                )
            try:
                state.prequant_input = wush_transform_quantize_fp4(
                    x_in,
                    state.w13_transform,
                    state.group_size,
                    state.is_mxfp4,
                    state.a1_ss,
                    state.a1_gs,
                    swizzle=False,
                )
                return self.moe_kernel.apply(
                    hidden_states=x,
                    w1=layer.w13_e2m1,
                    w2=layer.w2_e2m1,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    activation=self.moe.activation,
                    global_num_experts=layer.global_num_experts,
                    expert_map=layer.expert_map,
                    apply_router_weight_on_input=on_input,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )
            finally:
                state.prequant_input = None
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.w13_e2m1,
            w2=layer.w2_e2m1,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=self.moe.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
