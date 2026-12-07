# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""WUSH FP4 quantization.

A WUSH checkpoint stores every quantized linear as packed FP4 codes
(`e2m1`, two values per byte), per-group FP8 scales (`scale_quant`, whose
dtype is the format tag), an optional input block `transform` and three fp32
scalars (`weight_global_scale`, `activation_global_scale`,
`activation_scale_scale`). The layer computes

``alpha * (dequant(quant(T x)) @ dequant(W).T)`` with ``alpha = act_gs * w_gs``

where ``T`` is the block transform applied to the activation before FP4
quantization (the weight is already stored in the transformed space).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm._custom_ops import cutlass_scaled_fp4_mm
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    StackedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils import wush_triton_ops
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    cutlass_fp4_supported,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.b12x import get_b12x_blockscaled, get_b12x_intrinsics
from vllm.utils.flashinfer import (
    flashinfer_scaled_fp4_mm,
    has_flashinfer,
    has_flashinfer_b12x_gemm,
    has_flashinfer_cutedsl,
)
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationMethods

logger = init_logger(__name__)

WUSH_FORMATS = ("mxfp4", "nvfp4")
WUSH_BACKENDS = ("auto", "flashinfer", "cutlass", "b12x", "emulation")

# scale dtype -> (format, group size)
_SCALE_FORMATS: dict[torch.dtype, tuple[str, int]] = {
    torch.float8_e8m0fnu: ("mxfp4", 32),
    torch.float8_e4m3fn: ("nvfp4", 16),
}
_FORMAT_GROUP_SIZES: dict[str, int] = {"mxfp4": 32, "nvfp4": 16}
_FORMAT_DTYPES: dict[str, torch.dtype] = {
    "mxfp4": torch.float8_e8m0fnu,
    "nvfp4": torch.float8_e4m3fn,
}

_SCALAR_NAMES = (
    "weight_global_scale",
    "activation_global_scale",
    "activation_scale_scale",
)
_QKV_SHARD_INDEX = {"q": 0, "k": 1, "v": 2}
_FLASHINFER_BACKENDS = {
    "flashinfer_cute_dsl": "cute-dsl",
    "flashinfer_b12x": "b12x",
    "flashinfer_cutlass": "cutlass",
}


def _triton_ops():
    return wush_triton_ops


def _quantize_activation(
    x: torch.Tensor,
    transform: torch.Tensor | None,
    group_size: int,
    is_mxfp4: bool,
    scale_scale: torch.Tensor,
    global_scale: torch.Tensor,
    swizzle: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if transform is not None and transform.dtype != x.dtype:
        transform = transform.to(x.dtype)
    return _triton_ops().wush_transform_quantize_fp4(
        x,
        transform,
        group_size,
        is_mxfp4,
        scale_scale,
        global_scale,
        swizzle=swizzle,
    )


def _dequantize(
    packed_u8: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _triton_ops().wush_dequantize_fp4_torch(
        packed_u8, scale, global_scale, out_dtype
    )


def _same_transform(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape:
        return False
    return torch.allclose(
        a.to(torch.float32), b.to(torch.float32), rtol=1e-6, atol=1e-8
    )


def _same_scalar(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, rtol=1e-6, atol=1e-8)


def _offsets(sizes: list[int]) -> list[tuple[int, int]]:
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    return list(zip(starts, sizes))


@dataclass(slots=True)
class _WushShard:
    """Rows of one GEMM.

    Fused layers (shards sharing transform and scales) hold a single shard
    covering the whole output; otherwise one shard per logical weight.
    """

    out_start: int
    """Offset of this shard's rows in the layer output."""
    out_size: int
    """Logical rows of this shard."""

    weight: torch.Tensor
    """Processed (padded, swizzled-scale or dequantized) weight rows."""

    scale: torch.Tensor | None
    """Per-group weight scale matching `weight` (`None` when dequantized)."""

    transform: torch.Tensor | None
    """Activation block transform, `(K_pad // G, G, G)` or `(G, G)`."""

    act_global_scale: torch.Tensor
    act_scale_scale: torch.Tensor
    weight_global_scale: torch.Tensor
    alpha: torch.Tensor
    """`(act_gs * w_gs)` as a `(1,)` fp32 tensor."""

    @property
    def out_slice(self) -> slice:
        return slice(self.out_start, self.out_start + self.out_size)


class WushConfig(QuantizationConfig):
    """Config for WUSH FP4 checkpoints (`quant_method: wush`).

    The checkpoint is self-describing: the format and group size are read from
    the dtype of each `scale_quant` unless given here.
    """

    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        fmt: str | None = None,
        group_size: int | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if fmt not in (None, *WUSH_FORMATS):
            raise ValueError(f"Unsupported WUSH format: {fmt}")
        if group_size not in (None, *_FORMAT_GROUP_SIZES.values()):
            raise ValueError(f"Unsupported WUSH group_size: {group_size}")
        if fmt and group_size and _FORMAT_GROUP_SIZES[fmt] != group_size:
            raise ValueError(f"group_size {group_size} does not match {fmt}")
        if backend not in WUSH_BACKENDS:
            raise ValueError(f"Unsupported WUSH backend: {backend}")
        self.ignored_layers = list(ignored_layers or [])
        self.format = fmt
        self.group_size = group_size
        self.backend = backend

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "WushConfig":
        return cls(
            ignored_layers=config.get("ignored_layers"),
            fmt=config.get("format"),
            group_size=config.get("group_size"),
            backend=config.get("backend", "auto"),
        )

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_name(cls) -> "QuantizationMethods":
        return "wush"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> "QuantizationMethods | None":
        if hf_quant_cfg.get("quant_method") == "wush":
            return "wush"
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        from vllm.model_executor.layers.fused_moe.routed_experts import (
            RoutedExperts,
        )
        from vllm.model_executor.layers.fused_moe.router.gate_linear import (
            GateLinear,
        )
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )

        def skipped() -> bool:
            return bool(self.ignored_layers) and is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            )

        # `GateLinear` subclasses `LinearBase`, so routers are handled first.
        if isinstance(layer, GateLinear) or prefix.endswith(
            (".gate", ".router", ".shared_expert_gate")
        ):
            return UnquantizedLinearMethod()
        if isinstance(layer, RoutedExperts):
            if skipped():
                return UnquantizedFusedMoEMethod(layer.moe_config)
            from vllm.model_executor.layers.quantization.wush_moe import (
                WushFusedMoEMethod,
            )

            return WushFusedMoEMethod(self, layer.moe_config)
        if not isinstance(layer, LinearBase):
            return None
        if skipped():
            return UnquantizedLinearMethod()
        return WushLinearMethod(self)


class WushLinearMethod(LinearMethodBase):
    """Linear method for WUSH FP4 (W4A4) layers.

    The GEMM backend is chosen once in `process_weights_after_loading`; the
    forward only quantizes the (transformed) activation and runs one FP4 GEMM
    per logical weight.
    """

    requires_unquantized_input = True

    def __init__(self, quant_config: WushConfig) -> None:
        self.quant_config = quant_config

    # ---------------------------------------------------------------- loading

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        extra_weight_attrs.pop("weight_loader", None)
        layer.requires_unquantized_input = True
        layer.wush_input_size_per_partition = input_size_per_partition
        layer.wush_output_partition_sizes = list(output_partition_sizes)
        layer.wush_output_size_per_partition = sum(output_partition_sizes)
        layer.wush_loaded: dict[str, set[int]] = {}
        layer.wush_shard_transform: dict[int, torch.Tensor] = {}
        for name in _SCALAR_NAMES:
            setattr(layer, f"_wush_shard_{name}", {})

        n = layer.wush_output_size_per_partition
        packed_k = input_size_per_partition // 2
        self._register(layer, "e2m1", torch.empty((n, packed_k), dtype=torch.uint8))
        fmt = self.quant_config.format
        if fmt:
            group_size = _FORMAT_GROUP_SIZES[fmt]
            scale = torch.empty(
                (n, input_size_per_partition // group_size),
                dtype=_FORMAT_DTYPES[fmt],
                device=layer.e2m1.device,
            )
        else:
            scale = torch.empty(0, dtype=torch.uint8)
        self._register(layer, "scale_quant", scale)
        self._register(layer, "transform", torch.empty(0, dtype=params_dtype))
        for name in _SCALAR_NAMES:
            self._register(layer, name, torch.empty((), dtype=torch.float32))

    def _register(self, layer: torch.nn.Module, name: str, data: torch.Tensor) -> None:
        param = nn.Parameter(data, requires_grad=False)
        set_weight_attrs(param, {"weight_loader": _make_loader(layer, name)})
        layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        sizes = layer.wush_output_partition_sizes
        k = layer.wush_input_size_per_partition
        total = layer.wush_output_size_per_partition
        prefix = getattr(layer, "prefix", "<wush>")
        e2m1 = layer.e2m1.data
        scale = layer.scale_quant.data

        missing = [
            f"{name}[{i}]"
            for name in ("e2m1", "scale_quant", "weight_global_scale")
            for i in range(len(sizes))
            if i not in layer.wush_loaded.get(name, set())
        ]
        if missing:
            raise ValueError(f"Missing WUSH weights for {prefix}: {missing}")
        if scale.numel() == 0:
            raise ValueError(f"scale_quant was not loaded for {prefix}")

        fmt, group_size = _SCALE_FORMATS[scale.dtype]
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
        if k % group_size != 0 or e2m1.shape != (total, k // 2):
            raise ValueError(
                f"{prefix}: bad shapes e2m1 {tuple(e2m1.shape)}, input {k}, "
                f"group {group_size}"
            )
        if scale.shape != (total, k // group_size):
            raise ValueError(
                f"{prefix}: scale_quant {tuple(scale.shape)} does not match "
                f"e2m1 {tuple(e2m1.shape)}"
            )

        count = len(sizes)
        transforms = [layer.wush_shard_transform.get(i) for i in range(count)]
        w_gs = [layer._wush_shard_weight_global_scale[i] for i in range(count)]
        a_gs = [
            layer._wush_shard_activation_global_scale.get(i, w_gs[i])
            for i in range(count)
        ]
        a_ss = [
            layer._wush_shard_activation_scale_scale.get(
                i, torch.ones((), dtype=torch.float32, device=e2m1.device)
            )
            for i in range(count)
        ]
        if any(
            i not in layer.wush_loaded.get("activation_global_scale", set())
            or i not in layer.wush_loaded.get("activation_scale_scale", set())
            for i in range(count)
        ):
            logger.warning_once(
                "WUSH: activation_global_scale / activation_scale_scale missing; "
                "defaulting to weight_global_scale / 1.0"
            )

        device = e2m1.device
        w_gs = [g.to(device) for g in w_gs]
        a_gs = [g.to(device) for g in a_gs]
        a_ss = [s.to(device) for s in a_ss]

        fused = all(_same_transform(transforms[0], t) for t in transforms[1:]) and all(
            _same_scalar(a_gs[0], g)
            and _same_scalar(a_ss[0], s)
            and _same_scalar(w_gs[0], wg)
            for g, s, wg in zip(a_gs, a_ss, w_gs)
        )
        if not fused and count > 1:
            logger.warning_once(
                "WUSH: %d-shard layers whose shards have different transforms or "
                "scales run %d separate GEMMs",
                count,
                count,
            )
        layer.wush_is_mxfp4 = fmt == "mxfp4"
        layer.wush_group_size = group_size
        layer.quant_config = self.quant_config
        layer.wush_backend = _select_backend(
            fmt == "mxfp4", self.quant_config.backend, device
        )
        logger.info_once(
            "WUSH %s layers on %s use the %s GEMM backend",
            fmt,
            device,
            layer.wush_backend,
        )
        layer.wush_shard_transform.clear()
        for name in _SCALAR_NAMES:
            getattr(layer, f"_wush_shard_{name}").clear()

        is_mx = fmt == "mxfp4"
        backend = layer.wush_backend
        if backend == "emulation":
            align_n = align_k = 1
        elif is_mx:
            align_n = align_k = 128
        else:
            align_n = align_k = 32
        k_pad = round_up(k, align_k)
        layer.wush_k_pad = k_pad

        act_dtype = layer.params_dtype
        plan = (
            [(0, total, 0)]
            if fused
            else [(offset, n, i) for i, (offset, n) in enumerate(_offsets(sizes))]
        )
        shards: list[_WushShard] = []
        weights: list[_WushShard] = []
        scales: list[_WushShard] = []
        for offset, n, i in plan:
            w = e2m1.narrow(0, offset, n)
            s = scale.narrow(0, offset, n)
            transform = _pad_transform(transforms[i], k, k_pad, group_size, act_dtype)
            alpha = (a_gs[i] * w_gs[i]).reshape(1).to(torch.float32)
            shard = _WushShard(
                offset, n, w, s, transform, a_gs[i], a_ss[i], w_gs[i], alpha
            )
            if backend == "emulation":
                shard.weight = _dequantize(w, s, w_gs[i], act_dtype)
                shard.scale = None
                weights.append(shard)
            else:
                w_pad, s_pad = _triton_ops().pad_fp4_weight_and_scales(
                    w.contiguous(),
                    s.contiguous(),
                    group_size,
                    align_n,
                    align_k,
                    swizzle=backend != "b12x",
                )
                if backend == "b12x":
                    intrinsics = get_b12x_intrinsics()
                    if intrinsics is not None and hasattr(
                        intrinsics, "swizzle_block_scale"
                    ):
                        s_pad = intrinsics.swizzle_block_scale(s_pad)
                    else:
                        s_pad = _triton_ops().swizzle_fp4_scales_torch(s_pad)
                shard.weight, shard.scale = w_pad, s_pad
                scales.append(shard)
            shards.append(shard)

        if backend == "emulation":
            replace_parameter(
                layer, "e2m1", torch.cat([sh.weight for sh in weights], dim=0)
            )
            # The dequantized weight already folds `w_gs` in, so the row-major
            # scales are no longer needed; keep the (reloadable) parameter.
            layer.scale_quant.data = torch.empty(0, dtype=scale.dtype, device=device)
        else:
            replace_parameter(
                layer, "e2m1", torch.cat([sh.weight for sh in scales], dim=0)
            )
            scale_cat = torch.cat([sh.scale for sh in scales], dim=0)
            layer.register_buffer(
                "wush_weight_scale",
                scale_cat.view(torch.uint8) if is_mx else scale_cat,
                persistent=False,
            )
            # shards reference the concatenated storage
            row = scale_row = 0
            for sh in shards:
                sh.weight = layer.e2m1.data.narrow(0, row, sh.weight.shape[0])
                sh.scale = layer.wush_weight_scale.narrow(
                    0, scale_row, sh.scale.shape[0]
                )
                row += sh.weight.shape[0]
                scale_row += sh.scale.shape[0]
        layer.wush_shards = shards
        layer.wush_is_fused = len(shards) == 1
        if backend == "b12x":
            layer.wush_b12x_blockscaled = get_b12x_blockscaled()
        # Expose shard 0 as the layer-level values.
        layer.transform.data = (
            transforms[0].clone()
            if transforms[0] is not None
            else torch.empty(0, dtype=act_dtype, device=device)
        )
        layer.weight_global_scale.data.copy_(w_gs[0])
        layer.activation_global_scale.data.copy_(a_gs[0])
        layer.activation_scale_scale.data.copy_(a_ss[0])

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_shape = x.shape[:-1] + (layer.wush_output_size_per_partition,)
        x2d = x.reshape(-1, x.shape[-1])
        if x2d.shape[0] == 0:
            out = x2d.new_empty((0, layer.wush_output_size_per_partition))
            if bias is not None:
                out = out + bias
            return out.view(out_shape)
        if layer.wush_backend == "emulation":
            out = self._apply_emulation(layer, x2d)
        else:
            out = self._apply_fp4_gemm(layer, x2d)
        if bias is not None:
            out = out + bias
        return out.view(out_shape)

    def dequantize_weight(
        self,
        layer: torch.nn.Module,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return unquantized weight `[out, in]` in the untransformed input basis.

        Used by MLA weight absorption (`split_kv_b_proj` ->
        `get_and_maybe_dequant_weights`) where the absorbed projection multiplies
        untransformed latents: `(x @ T) @ W_tilde^T == x @ (W_tilde @ T^T)^T`.
        """
        k = layer.wush_input_size_per_partition
        k_pad = layer.wush_k_pad
        group_size = layer.wush_group_size
        is_mx = layer.wush_is_mxfp4
        scale_dtype = torch.float8_e8m0fnu if is_mx else torch.float8_e4m3fn
        parts: list[torch.Tensor] = []
        for sh in layer.wush_shards:
            if layer.wush_backend == "emulation":
                w_t = sh.weight.to(torch.float32)
            else:
                assert sh.scale is not None
                n_pad = sh.weight.shape[0]
                s_unswizzled = _triton_ops().unswizzle_fp4_scales_torch(
                    sh.scale.view(scale_dtype), n_pad, k_pad // group_size
                )
                w_t = _dequantize(
                    sh.weight, s_unswizzled, sh.weight_global_scale, torch.float32
                )[: sh.out_size, :k]
            if sh.transform is not None:
                t = sh.transform
                if t.ndim == 3:
                    t = t[: k // group_size]
                w_t = _triton_ops().wush_block_transform_torch(
                    w_t, t.to(torch.float32).transpose(-1, -2)
                )
            parts.append(w_t)
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return out.to(out_dtype).contiguous()

    @staticmethod
    def _merge_outputs(
        layer: torch.nn.Module,
        shards: list[_WushShard],
        outputs: list[torch.Tensor],
    ) -> torch.Tensor:
        # A single shard (plain or fused layers) is returned as is: no extra
        # (M, total) allocation and copy.
        if len(shards) == 1:
            return outputs[0]
        out = torch.empty(
            (outputs[0].shape[0], layer.wush_output_size_per_partition),
            dtype=outputs[0].dtype,
            device=outputs[0].device,
        )
        for sh, y in zip(shards, outputs):
            out[:, sh.out_slice] = y
        return out

    def _apply_emulation(
        self, layer: torch.nn.Module, x2d: torch.Tensor
    ) -> torch.Tensor:
        shards = layer.wush_shards
        outputs = []
        for sh in shards:
            a_fp4, a_scale = _quantize_activation(
                x2d,
                sh.transform,
                layer.wush_group_size,
                layer.wush_is_mxfp4,
                sh.act_scale_scale,
                sh.act_global_scale,
                swizzle=False,
            )
            a = _dequantize(a_fp4, a_scale, sh.act_global_scale, x2d.dtype)
            w = sh.weight if sh.weight.dtype == x2d.dtype else sh.weight.to(x2d.dtype)
            outputs.append(torch.mm(a, w.t()))
        return self._merge_outputs(layer, shards, outputs)

    def _apply_fp4_gemm(
        self, layer: torch.nn.Module, x2d: torch.Tensor
    ) -> torch.Tensor:
        k = layer.wush_input_size_per_partition
        k_pad = layer.wush_k_pad
        if k_pad > k:
            x2d = torch.nn.functional.pad(x2d, (0, k_pad - k))
        backend = layer.wush_backend
        is_mx = layer.wush_is_mxfp4
        shards = layer.wush_shards
        outputs = []
        for sh in shards:
            a_fp4, a_scale = _quantize_activation(
                x2d,
                sh.transform,
                layer.wush_group_size,
                is_mx,
                sh.act_scale_scale,
                sh.act_global_scale,
                swizzle=True,
            )
            if is_mx:
                a_scale = a_scale.view(torch.uint8)
            if backend == "cutlass":
                y = cutlass_scaled_fp4_mm(
                    a_fp4, sh.weight, a_scale, sh.scale, sh.alpha, x2d.dtype
                )
            elif backend == "b12x":
                y = layer.wush_b12x_blockscaled.mm_mxfp4(
                    a_fp4, a_scale, sh.weight, sh.scale, out_dtype=x2d.dtype
                )
                y = (y * sh.alpha).to(x2d.dtype)
            else:
                y = flashinfer_scaled_fp4_mm(
                    a_fp4,
                    sh.weight,
                    a_scale,
                    sh.scale,
                    sh.alpha,
                    x2d.dtype,
                    backend=_FLASHINFER_BACKENDS[backend],
                    block_size=32 if is_mx else 16,
                    use_nvfp4=not is_mx,
                )
            outputs.append(y[:, : sh.out_size])
        return self._merge_outputs(layer, shards, outputs)


def _shard_indices(layer: torch.nn.Module, shard_id: Any) -> list[int]:
    count = len(layer.wush_output_partition_sizes)
    if shard_id is None:
        return list(range(count))
    if isinstance(shard_id, str):
        indices = [_QKV_SHARD_INDEX[shard_id]]
    elif isinstance(shard_id, tuple):
        indices = [int(s) for s in shard_id]
    else:
        indices = [int(shard_id)]
    if any(i < 0 or i >= count for i in indices) or indices != list(
        range(indices[0], indices[0] + len(indices))
    ):
        raise ValueError(f"Invalid shard id {shard_id} for a {count}-shard layer")
    return indices


def _shard_rank(layer: torch.nn.Module, index: int) -> int:
    if isinstance(layer, ReplicatedLinear):
        return 0
    if isinstance(layer, QKVParallelLinear) and index > 0:
        return layer.tp_rank // layer.num_kv_head_replicas
    return layer.tp_rank


def _load_scalar(
    layer: torch.nn.Module,
    name: str,
    param: nn.Parameter,
    loaded_weight: torch.Tensor,
    indices: list[int],
) -> None:
    if loaded_weight.numel() != 1:
        raise ValueError(f"{name} must be a scalar, got shape {loaded_weight.shape}")
    value = (
        loaded_weight.detach()
        .to(device=param.device, dtype=torch.float32)
        .reshape(())
        .clone()
    )
    shards = getattr(layer, f"_wush_shard_{name}")
    for i in indices:
        shards[i] = value
    if 0 in indices:
        param.data.copy_(value)


def _load_transform(
    layer: torch.nn.Module,
    param: nn.Parameter,
    loaded_weight: torch.Tensor,
    indices: list[int],
) -> None:
    loaded_weight = loaded_weight.detach()
    if loaded_weight.ndim == 3:
        group_size = loaded_weight.shape[-1]
        if loaded_weight.shape[1] != group_size:
            raise ValueError(f"Invalid transform shape {loaded_weight.shape}")
        k = layer.wush_input_size_per_partition
        if isinstance(layer, RowParallelLinear):
            if k % group_size != 0 or loaded_weight.shape[0] % layer.tp_size != 0:
                raise ValueError(
                    f"Cannot shard transform of shape {loaded_weight.shape} over "
                    f"tp_size {layer.tp_size} with input partition {k}"
                )
            start = layer.tp_rank * (k // group_size)
            loaded_weight = loaded_weight.narrow(0, start, k // group_size).clone()
        elif loaded_weight.shape[0] != k // group_size:
            raise ValueError(
                f"Transform {loaded_weight.shape} does not match input size {k}"
            )
    elif loaded_weight.ndim == 2:
        if loaded_weight.shape[0] != loaded_weight.shape[1]:
            raise ValueError(f"Invalid transform shape {loaded_weight.shape}")
    else:
        raise ValueError(f"Transform must be 2-D or 3-D, got {loaded_weight.ndim}-D")
    loaded_weight = loaded_weight.to(param.device)
    for i in indices:
        layer.wush_shard_transform[i] = loaded_weight.clone()
    if 0 in indices:
        param.data = loaded_weight.clone()


def _load_matrix(
    layer: torch.nn.Module,
    name: str,
    param: nn.Parameter,
    loaded_weight: torch.Tensor,
    indices: list[int],
    shard_id: Any,
) -> None:
    loaded_weight = loaded_weight.detach()
    sizes = layer.wush_output_partition_sizes
    k = layer.wush_input_size_per_partition
    total = layer.wush_output_size_per_partition

    if name == "scale_quant":
        fmt, group_size = _SCALE_FORMATS.get(loaded_weight.dtype, (None, 0))
        if group_size == 0:
            raise ValueError(
                f"scale_quant must be float8_e8m0fnu or float8_e4m3fn, got "
                f"{loaded_weight.dtype}"
            )
        if param.numel() == 0:
            if k % group_size != 0:
                raise ValueError(f"Input size {k} is not a multiple of {group_size}")
            param.data = torch.empty(
                (total, k // group_size), dtype=loaded_weight.dtype, device=param.device
            )
        elif param.dtype != loaded_weight.dtype:
            raise ValueError(
                f"{name} dtype {loaded_weight.dtype} does not match the already "
                f"allocated {param.dtype}"
            )
    cols = param.shape[1]

    if isinstance(layer, RowParallelLinear):
        if loaded_weight.shape[1] != cols:
            full = layer.input_size // (2 if name == "e2m1" else group_size)
            if loaded_weight.shape[1] != full:
                raise ValueError(
                    f"{name} has {loaded_weight.shape[1]} columns, expected {full}"
                )
            start = layer.tp_rank * cols
            loaded_weight = loaded_weight.narrow(1, start, cols)
        param.data.copy_(loaded_weight)
    elif (
        shard_id is None
        and len(indices) == len(sizes)
        and isinstance(layer, StackedColumnParallelLinear)
    ):
        # Fused on disk: either already sharded for this rank or full-width
        # concatenated shards that must be sliced per logical projection.
        if loaded_weight.shape == param.shape:
            param.data.copy_(loaded_weight)
        else:
            full_sizes = list(getattr(layer, "output_sizes", ()))
            if len(full_sizes) != len(sizes) or loaded_weight.shape != (
                sum(full_sizes),
                cols,
            ):
                raise ValueError(
                    f"{name} shape {loaded_weight.shape} does not match {param.shape}"
                )
            full_offset = 0
            local_offset = 0
            for i, (full_sz, local_sz) in enumerate(zip(full_sizes, sizes)):
                start = full_offset + _shard_rank(layer, i) * local_sz
                param.data.narrow(0, local_offset, local_sz).copy_(
                    loaded_weight.narrow(0, start, local_sz)
                )
                full_offset += full_sz
                local_offset += local_sz
    elif (
        shard_id is None
        and loaded_weight.shape[0] != total
        and not isinstance(layer, ReplicatedLinear)
    ):
        start = layer.tp_rank * total
        loaded_weight = loaded_weight.narrow(0, start, total)
        if loaded_weight.shape != param.shape:
            raise ValueError(
                f"{name} shard shape {loaded_weight.shape} does not match {param.shape}"
            )
        param.data.copy_(loaded_weight)
    else:
        for i in indices:
            offset = sum(sizes[:i])
            size = sizes[i]
            start = _shard_rank(layer, i) * size
            if start + size > loaded_weight.shape[0]:
                raise ValueError(
                    f"{name} shard {i} needs rows [{start}, {start + size}) of a "
                    f"tensor with {loaded_weight.shape[0]} rows"
                )
            param.data.narrow(0, offset, size).copy_(
                loaded_weight.narrow(0, start, size)
            )
    layer.wush_loaded.setdefault(name, set()).update(indices)


def _make_loader(layer: torch.nn.Module, name: str):
    def weight_loader(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Any = None,
        **kwargs,
    ) -> None:
        if loaded_shard_id is None:
            # `AutoWeightsLoader` calls the loader with the tensor only; a
            # `WeightsMapper` stacked rename (q/k/v -> qkv_proj, gate/up ->
            # gate_up_proj) carries the shard id on the tensor itself.
            loaded_shard_id = getattr(loaded_weight, "shard_id", None)
        indices = _shard_indices(layer, loaded_shard_id)
        if name in _SCALAR_NAMES:
            _load_scalar(layer, name, param, loaded_weight, indices)
            layer.wush_loaded.setdefault(name, set()).update(indices)
        elif name == "transform":
            _load_transform(layer, param, loaded_weight, indices)
            layer.wush_loaded.setdefault(name, set()).update(indices)
        else:
            _load_matrix(layer, name, param, loaded_weight, indices, loaded_shard_id)

    return weight_loader


def _pad_transform(
    transform: torch.Tensor | None,
    k: int,
    k_pad: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if transform is None:
        return None
    transform = transform.to(dtype)
    if transform.ndim == 3 and k_pad > k:
        pad_blocks = (k_pad - k) // group_size
        eye = torch.eye(group_size, dtype=dtype, device=transform.device)
        transform = torch.cat([transform, eye.expand(pad_blocks, -1, -1)])
    return transform.contiguous()


def _select_backend(is_mxfp4: bool, requested: str, device: torch.device) -> str:
    if device.type != "cuda" or not current_platform.is_cuda():
        return "emulation"
    capability = current_platform.get_device_capability()
    cc = -1 if capability is None else capability.to_int()
    if requested == "emulation" or cc < 100:
        return "emulation"

    if is_mxfp4:
        order = ("flashinfer_cute_dsl", "flashinfer_b12x", "b12x")
        aliases = {
            "flashinfer": ("flashinfer_cute_dsl", "flashinfer_b12x"),
            "b12x": ("flashinfer_b12x", "b12x"),
        }
    else:
        order = (
            "flashinfer_cute_dsl",
            "flashinfer_b12x",
            "flashinfer_cutlass",
            "cutlass",
        )
        aliases = {
            "flashinfer": (
                "flashinfer_cute_dsl",
                "flashinfer_b12x",
                "flashinfer_cutlass",
            ),
            "b12x": ("flashinfer_b12x",),
            "cutlass": ("cutlass",),
        }
    candidates = order if requested == "auto" else aliases.get(requested, ())
    for backend in candidates:
        if _backend_available(backend, is_mxfp4):
            return backend
    if requested != "auto":
        logger.warning_once(
            "WUSH backend %r is unavailable for %s; falling back to emulation",
            requested,
            "mxfp4" if is_mxfp4 else "nvfp4",
        )
    return "emulation"


def _backend_available(backend: str, is_mxfp4: bool) -> bool:
    if backend == "flashinfer_cute_dsl":
        return (
            current_platform.is_device_capability_family(100)
            and has_flashinfer_cutedsl()
        )
    if backend == "flashinfer_b12x":
        return (
            current_platform.is_device_capability_family(120)
            and has_flashinfer_b12x_gemm()
        )
    if backend == "flashinfer_cutlass":
        return (not is_mxfp4) and cutlass_fp4_supported() and has_flashinfer()
    if backend == "cutlass":
        return (not is_mxfp4) and cutlass_fp4_supported()
    if backend == "b12x":
        if not is_mxfp4 or not current_platform.is_device_capability_family(120):
            return False
        blockscaled = get_b12x_blockscaled()
        if blockscaled is None or get_b12x_intrinsics() is None:
            return False
        return bool(blockscaled.is_supported())
    return False
