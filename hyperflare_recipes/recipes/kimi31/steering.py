# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 steering on the post-MLP AttnRes mixture or running block sum."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import io
from pathlib import Path
import os
from types import MappingProxyType
from typing import TYPE_CHECKING

from ignition.preparation.rebuild_manifest import weight_container

if TYPE_CHECKING:
    import torch

KIMI31_DEFAULT_LAYERS = 93
KIMI31_DEFAULT_HIDDEN_SIZE = 7168
KIMI31_MAX_SUBSPACE_RANK = 3
KIMI31_MAX_STRENGTH = 4.0
KIMI31_UNIT_NORM_TOL = 2e-3
KIMI31_ORTHO_TOL = 2e-3
KIMI31_MAX_HEADER_BYTES = 64 << 20
KIMI31_SUPPORTED_FORMATS = ("flare-runtime-steering-v1", "flare-runtime-steering-v2", "flare-runtime-steering-v3")


def _sidecar_file(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"steering sidecar is not a file: {path}")
    return path


def steering_sidecar_fingerprint(path: str | Path | None) -> str | None:
    if path is None:
        return None
    with _sidecar_file(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_header(stream, size, layer_count, hidden_size):
    from hyperflare_recipes.components.steering import validate_steering_header_v3

    return validate_steering_header_v3(
        stream,
        size,
        layer_count=layer_count,
        hidden_size=hidden_size,
        allowed_read_sites=("post_attn_res_mix", "post_mlp_residual"),
        max_subspace_rank=KIMI31_MAX_SUBSPACE_RANK,
        max_header_bytes=KIMI31_MAX_HEADER_BYTES,
    )


def inspect_kimi31_sidecar_path(path: str | Path, *, layer_count: int | None = None,
                                hidden_size: int | None = None) -> tuple[str, int]:
    """Validate layout, count replicated weight bytes, and hash the same open file descriptor."""
    path = _sidecar_file(path)
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        _, _, weight_bytes = _read_header(stream, size, layer_count, hidden_size)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest, weight_bytes


def validate_kimi31_sidecar_path(path: str | Path, *, layer_count: int | None = None,
                                  hidden_size: int | None = None) -> int:
    """Validate the layout and count replicated weight bytes without reading tensor payloads."""
    path = _sidecar_file(path)
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        _, _, weight_bytes = _read_header(stream, size, layer_count, hidden_size)
    return weight_bytes


@weight_container(("basis", "read_basis", "strength", "gate_probe", "gate_params", "global_meta"))
@dataclass(frozen=True)
class Kimi31LayerSteering:
    basis: torch.Tensor
    strength: float | torch.Tensor
    read_basis: torch.Tensor | None = None
    gate_probe: torch.Tensor | None = None
    gate_tau: float | None = None
    gate_temp: float | None = None
    gate_params: torch.Tensor | None = None
    global_meta: torch.Tensor | None = None


KIMI31_STEERING_OVERLAY_NAME = "steering"
KIMI31_STEERING_OVERLAY_BUFFER = "overlay.steering"
KIMI31_SLOT_MAX_RANK = 3


def _align_up(value: int, alignment: int = 256) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def kimi31_slot_layout(
    *,
    hidden_size: int = KIMI31_DEFAULT_HIDDEN_SIZE,
    layer_count: int = KIMI31_DEFAULT_LAYERS,
    max_rank: int = KIMI31_SLOT_MAX_RANK,
) -> dict:
    """Compute exact 256B-aligned byte offsets inside the universal runtime steering overlay buffer."""
    if max_rank not in (1, 2, 3):
        raise ValueError("Kimi K3.1 steering slot max_rank must be 1, 2, or 3")
    if hidden_size <= 0 or layer_count <= 0:
        raise ValueError("hidden_size and layer_count must be positive")
    header_bytes = 256
    basis_bytes = max_rank * hidden_size * 4
    probe_bytes = hidden_size * 4
    # Per-layer tail (256 B): strength [max_rank] at +0, gate_tau at +16, gate_temp at +20.
    basis_off = 0
    read_basis_off = _align_up(basis_off + basis_bytes, 256)
    probe_off = _align_up(read_basis_off + basis_bytes, 256)
    tail_off = _align_up(probe_off + probe_bytes, 256)
    layer_stride = _align_up(tail_off + 256, 256)
    total_bytes = header_bytes + layer_count * layer_stride
    return dict(
        hidden_size=hidden_size,
        layer_count=layer_count,
        max_rank=max_rank,
        header_bytes=header_bytes,
        layer_stride=layer_stride,
        basis_rel=basis_off,
        read_basis_rel=read_basis_off,
        probe_rel=probe_off,
        strength_rel=tail_off,
        gate_tau_rel=tail_off + 16,
        gate_temp_rel=tail_off + 20,
        total_bytes=total_bytes,
    )


def kimi31_slot_bytes(
    *,
    hidden_size: int = KIMI31_DEFAULT_HIDDEN_SIZE,
    layer_count: int = KIMI31_DEFAULT_LAYERS,
    max_rank: int = KIMI31_SLOT_MAX_RANK,
) -> int:
    return int(kimi31_slot_layout(hidden_size=hidden_size, layer_count=layer_count, max_rank=max_rank)["total_bytes"])


@weight_container(("layers", "overlay_buffer"))
@dataclass(frozen=True)
class Kimi31SteeringSidecar:
    layers: Mapping[int, Kimi31LayerSteering]
    sha256: bytes
    gate_latch: bool = True
    read_site: str = "post_attn_res_mix"
    gate_mode: str = "soft"
    overlay_buffer: torch.Tensor | None = None
    overlay_buffer_name: str = KIMI31_STEERING_OVERLAY_BUFFER
    overlay_spec: dict | None = None

    @classmethod
    def allocate_slot(
        cls,
        device: torch.device | str,
        *,
        hidden_size: int = KIMI31_DEFAULT_HIDDEN_SIZE,
        layer_count: int = KIMI31_DEFAULT_LAYERS,
        max_rank: int = KIMI31_SLOT_MAX_RANK,
    ) -> Kimi31SteeringSidecar:
        """Allocate one zero-initialized runtime-replaceable steering slot covering all layers."""
        import torch
        from hyperflare_recipes.components.steering import (
            SCHEMA_V3_FORMAT,
            SCHEMA_V3_GATE_LATCH_CHOICES,
            SCHEMA_V3_GATE_MODE_CHOICES,
        )
        from ignition.preparation import contract as c
        from ignition.preparation.persistent import persistent_zeros
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        layout = kimi31_slot_layout(hidden_size=hidden_size, layer_count=layer_count, max_rank=max_rank)
        total_floats = layout["total_bytes"] // 4
        buf = persistent_zeros((total_floats,), torch.float32, device)
        record_numeric_tensor(buf)
        global_meta = buf[0:2]  # [gate_latch, gate_mode]

        layers = {}
        tensor_specs = []
        for idx in range(layer_count):
            base_b = layout["header_bytes"] + idx * layout["layer_stride"]
            basis_b = base_b + layout["basis_rel"]
            read_basis_b = base_b + layout["read_basis_rel"]
            probe_b = base_b + layout["probe_rel"]
            strength_b = base_b + layout["strength_rel"]
            tau_b = base_b + layout["gate_tau_rel"]
            temp_b = base_b + layout["gate_temp_rel"]

            basis_t = buf[basis_b // 4 : (basis_b // 4) + max_rank * hidden_size].view(max_rank, hidden_size)
            read_basis_t = buf[read_basis_b // 4 : (read_basis_b // 4) + max_rank * hidden_size].view(max_rank, hidden_size)
            probe_t = buf[probe_b // 4 : (probe_b // 4) + hidden_size]
            strength_t = buf[strength_b // 4 : (strength_b // 4) + max_rank]
            gate_params_t = buf[tau_b // 4 : (tau_b // 4) + 2]  # [gate_tau, gate_temp]

            layers[idx] = Kimi31LayerSteering(
                basis=basis_t,
                strength=strength_t,
                read_basis=read_basis_t,
                gate_probe=probe_t,
                gate_tau=None,
                gate_temp=None,
                gate_params=gate_params_t,
                global_meta=global_meta,
            )

            tensor_specs.extend((
                c.overlay_tensor(
                    f"layers.{idx}.basis",
                    offset=basis_b,
                    dtype="F32",
                    shape=(max_rank, hidden_size),
                    optional=True,
                    finite_only=True,
                    pad_leading_dim=True,
                ),
                c.overlay_tensor(
                    f"layers.{idx}.read_basis",
                    offset=read_basis_b,
                    dtype="F32",
                    shape=(max_rank, hidden_size),
                    optional=True,
                    finite_only=True,
                    pad_leading_dim=True,
                    fallback_key=f"layers.{idx}.basis",
                ),
                c.overlay_tensor(
                    f"layers.{idx}.gate_probe",
                    offset=probe_b,
                    dtype="F32",
                    shape=(hidden_size,),
                    optional=True,
                    finite_only=True,
                ),
                c.overlay_tensor(
                    f"layers.{idx}.strength",
                    offset=strength_b,
                    dtype="F32",
                    shape=(max_rank,),
                    optional=True,
                    finite_only=True,
                    pad_leading_dim=True,
                ),
                c.overlay_tensor(
                    f"layers.{idx}.gate_tau",
                    offset=tau_b,
                    dtype="F32",
                    shape=(),
                    optional=True,
                    finite_only=True,
                ),
                c.overlay_tensor(
                    f"layers.{idx}.gate_temp",
                    offset=temp_b,
                    dtype="F32",
                    shape=(),
                    optional=True,
                    finite_only=True,
                ),
            ))

        overlay_spec = c.core_overlay(
            KIMI31_STEERING_OVERLAY_NAME,
            buffer=KIMI31_STEERING_OVERLAY_BUFFER,
            nbytes=layout["total_bytes"],
            offset=0,
            required_metadata={
                "format": SCHEMA_V3_FORMAT,
                "schema_version": "3",
                "model_type": "kimi_k31",
                "hidden_size": str(hidden_size),
                "num_layers": str(layer_count),
                "read_site": "post_attn_res_mix",
            },
            tensors=tensor_specs,
            metadata_scalars=(
                c.overlay_metadata_scalar(
                    "gate_latch",
                    offset=0,
                    choices=dict(SCHEMA_V3_GATE_LATCH_CHOICES),
                    default_value=SCHEMA_V3_GATE_LATCH_CHOICES["true"],
                ),
                c.overlay_metadata_scalar(
                    "gate_mode",
                    offset=4,
                    choices=dict(SCHEMA_V3_GATE_MODE_CHOICES),
                    default_value=SCHEMA_V3_GATE_MODE_CHOICES["soft"],
                ),
            ),
        )
        slot_id = hashlib.sha256(
            f"kimi31-steering-slot-v1:{layer_count}:{hidden_size}:{max_rank}".encode()
        ).digest()
        return cls(
            MappingProxyType(layers),
            slot_id,
            gate_latch=True,
            read_site="post_attn_res_mix",
            gate_mode="soft",
            overlay_buffer=buf,
            overlay_buffer_name=KIMI31_STEERING_OVERLAY_BUFFER,
            overlay_spec=overlay_spec,
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str, *, hidden_size: int = KIMI31_DEFAULT_HIDDEN_SIZE,
             layer_count: int = KIMI31_DEFAULT_LAYERS) -> Kimi31SteeringSidecar:
        """Validate a single file image on CPU before allocating any replicated weights."""
        import torch
        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor
        from safetensors import SafetensorError
        from safetensors.torch import load

        raw = _sidecar_file(path).read_bytes()
        metadata, groups, _ = _read_header(io.BytesIO(raw), len(raw), layer_count, hidden_size)
        try:
            tensors = load(raw)
        except SafetensorError as exc:
            raise ValueError("invalid steering safetensors file") from exc
        layers = {}
        active = False
        for index, fields in sorted(groups.items()):
            values = {name: tensors[key].float() for name, key in fields.items()}
            for name, tensor in values.items():
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"layers.{index}.{name} must be finite")
            basis, strength = values["basis"], values["strength"]
            nonzero = (basis != 0).any(dim=1)
            if (nonzero & ((basis.norm(dim=1) - 1).abs() >= KIMI31_UNIT_NORM_TOL)).any():
                raise ValueError(f"layers.{index}.basis rows must be zero or unit-norm")
            if ((basis @ basis.T).fill_diagonal_(0).abs() >= KIMI31_ORTHO_TOL).any():
                raise ValueError(f"layers.{index}.basis rows must be orthogonal")
            if ((strength < 0) | (strength > KIMI31_MAX_STRENGTH)).any():
                raise ValueError(f"layers.{index}.strength must be in [0, {KIMI31_MAX_STRENGTH}]")
            if (~nonzero & (strength > 0)).any():
                raise ValueError(f"layers.{index} has positive strength on a zero basis row")
            read = values.get("read_basis")
            directions = nonzero & (strength > 0)
            if read is not None:
                directions &= (read != 0).any(dim=1)
            active |= bool(directions.any())
            probe = values.get("gate_probe")
            tau = temp = None
            if probe is not None:
                if abs(float(probe.norm()) - 1) >= KIMI31_UNIT_NORM_TOL:
                    raise ValueError(f"layers.{index}.gate_probe must be unit-norm")
                tau, temp = float(values["gate_tau"]), float(values["gate_temp"])
                if temp <= 0:
                    raise ValueError(f"layers.{index}.gate_temp must be positive")
            layers[index] = Kimi31LayerSteering(basis, strength if strength.ndim else float(strength),
                                                read, probe, tau, temp)
        if not active:
            raise ValueError("steering sidecar requires at least one active direction")

        def persist(value):
            if not isinstance(value, torch.Tensor):
                return value
            tensor = persistent_empty(value.shape, torch.float32, device).copy_(value)
            record_numeric_tensor(tensor)
            return tensor

        for index, layer in layers.items():
            layers[index] = replace(layer, basis=persist(layer.basis), strength=persist(layer.strength),
                                    read_basis=persist(layer.read_basis), gate_probe=persist(layer.gate_probe))
        return cls(MappingProxyType(layers), hashlib.sha256(raw).digest(),
                   gate_latch=metadata.get("gate_latch", "true") == "true",
                   read_site=metadata.get("read_site", "post_attn_res_mix"),
                   gate_mode=metadata.get("gate_mode", "soft"))


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    import torch

    x = x.to(torch.float32)
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(eps))


def compute_layer_gate(residual: torch.Tensor, steering: Kimi31LayerSteering | None,
                       gate_state: torch.Tensor | None, *, latch: bool, normalize_eps: float | None = None,
                       gate_mode: str = "soft") -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Latch probe responses across depth, never across token rows or draft columns."""
    import torch

    if steering is not None and steering.gate_params is not None:
        # Dynamic overlay slot mode: evaluate strictly with tensor ops (zero `.item()` calls)
        # so `torch.compile(fullgraph=True)` never freezes slot contents at trace time.
        # Negative sentinel `-1.0` encodes "no probed layer has run yet on this token".
        tau = steering.gate_params[0:1]
        temp = steering.gate_params[1:2]
        has_probe = temp > 0.0
        safe_temp = torch.where(has_probe, temp, torch.ones_like(temp))
        probe_in = residual.float() if normalize_eps is None else _normalize(residual, normalize_eps)
        projection = torch.matmul(probe_in, steering.gate_probe).unsqueeze(-1)
        soft_gate = torch.sigmoid((projection - tau) / safe_temp)
        hard_gate = (projection >= tau).to(torch.float32)
        if steering.global_meta is not None:
            dyn_latch = steering.global_meta[0:1] != 0.0
            dyn_hard = steering.global_meta[1:2] != 0.0
        else:
            dyn_latch = torch.tensor([bool(latch)], device=residual.device)
            dyn_hard = torch.tensor([gate_mode == "hard"], device=residual.device)
        local_gate = torch.where(dyn_hard, hard_gate, soft_gate)
        if gate_state is None:
            prev = torch.full_like(local_gate, -1.0)
        else:
            if gate_state.shape != local_gate.shape:
                raise ValueError("latched steering gate must have shape [tokens, 1]")
            prev = gate_state
        latched_probe = torch.where(prev >= 0.0, torch.maximum(prev, local_gate), local_gate)
        probed_gate = torch.where(dyn_latch, latched_probe, local_gate)
        probed_state = torch.where(dyn_latch, latched_probe, prev)
        unprobed_gate = torch.where(dyn_latch & (prev >= 0.0), prev, torch.ones_like(local_gate))
        eff_gate = torch.where(has_probe, probed_gate, unprobed_gate)
        new_state = torch.where(has_probe, probed_state, prev)
        return eff_gate, new_state

    if gate_mode not in ("soft", "hard"):
        raise ValueError("steering gate_mode must be 'soft' or 'hard'")
    if steering is None or steering.gate_probe is None:
        return (gate_state if latch else None), gate_state
    if steering.gate_tau is None or steering.gate_temp is None or steering.gate_temp <= 0:
        raise ValueError("a steering probe requires gate_tau and positive gate_temp")
    probe_in = residual.float() if normalize_eps is None else _normalize(residual, normalize_eps)
    projection = torch.matmul(probe_in, steering.gate_probe).unsqueeze(-1)
    if gate_mode == "hard":
        gate = (projection >= float(steering.gate_tau)).to(torch.float32)
    else:
        gate = torch.sigmoid((projection - float(steering.gate_tau)) / float(steering.gate_temp))
    if not latch:
        return gate, gate_state
    if gate_state is not None:
        if gate_state.shape != gate.shape:
            raise ValueError("latched steering gate must have shape [tokens, 1]")
        gate = torch.maximum(gate_state, gate)
    return gate, gate


def effective_layer_scale(token_scale: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
    """Keep disabled rows exactly zero even if the probe response is NaN."""
    import torch

    if gate is None:
        return token_scale
    if gate.shape not in ((token_scale.shape[0],), (token_scale.shape[0], 1)):
        raise ValueError("steering gate must have one value per token")
    gate = gate.view_as(token_scale)
    return torch.where(token_scale == 0, token_scale, torch.where(gate == 0, gate, token_scale * gate))


def _project(residual, steering, token_scale, gate_state, *, latch, gate_mode, normalize_eps, inplace):
    from hyperflare_recipes.components.steering import project_subspace_steering

    gate, state = compute_layer_gate(residual, steering, gate_state, latch=latch, normalize_eps=normalize_eps,
                                     gate_mode=gate_mode)
    scale = effective_layer_scale(token_scale, gate)
    if scale.ndim == 1:
        scale = scale.unsqueeze(1)
    steered = project_subspace_steering(
        residual, steering.basis, steering.strength, scale,
        read_input=residual if steering.read_basis is not None else None, read_basis=steering.read_basis,
        inplace=inplace,
    )
    return steered, scale, state


def steer_residual(residual: torch.Tensor, steering: Kimi31LayerSteering | None, token_scale: torch.Tensor | None,
                   gate_state: torch.Tensor | None = None, *, latch: bool = True,
                   gate_mode: str = "soft", inplace: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project the reduced BF16 block sum using the same rows for the probe and read basis."""
    if steering is None:
        return residual, gate_state
    if token_scale is None:
        raise ValueError("Kimi K3.1 steering requires per-token steering_scale")
    steered, _, state = _project(residual, steering, token_scale, gate_state, latch=latch, gate_mode=gate_mode,
                                 normalize_eps=None, inplace=inplace)
    return steered, state


def _build_steer_attnres_mixture_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _steer_attnres_mixture_kernel(
        RawPtr,
        UnsteeredPtr,
        NormPtr,
        OutPtr,
        MixedOutPtr,
        BasisPtr,
        ReadBasisPtr,
        StrengthPtr,
        strength_scalar,
        GateProbePtr,
        gate_tau,
        gate_temp,
        GateParamsPtr,
        GlobalMetaPtr,
        TokenScalePtr,
        GateInPtr,
        NewStatePtr,
        raw_stride,
        unsteered_stride,
        out_stride,
        mixed_stride,
        basis_stride,
        read_basis_stride,
        scale_stride,
        gate_in_stride,
        new_state_stride,
        strength_stride,
        eps,
        output_eps,
        HIDDEN: tl.constexpr,
        RANK: tl.constexpr,
        HAS_STRENGTH: tl.constexpr,
        STRENGTH_IS_TENSOR: tl.constexpr,
        HAS_GATE_PROBE: tl.constexpr,
        HAS_GATE_IN: tl.constexpr,
        LATCH: tl.constexpr,
        HARD_GATE: tl.constexpr,
        DYNAMIC_META: tl.constexpr,
        WRITE_STATE: tl.constexpr,
        INPLACE_OUT: tl.constexpr,
        WRITE_MIXED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        raw_base = RawPtr + row * raw_stride
        out_base = OutPtr + row * out_stride
        if INPLACE_OUT:
            unsteered_base = out_base
        else:
            unsteered_base = UnsteeredPtr + row * unsteered_stride
        if WRITE_MIXED:
            mixed_base = MixedOutPtr + row * mixed_stride

        ts = tl.load(TokenScalePtr + row * scale_stride).to(tl.float32)
        eps_f = tl.cast(eps, tl.float32)
        gate_in = tl.full((), -1.0 if DYNAMIC_META else 0.0, tl.float32)
        if HAS_GATE_IN:
            gate_in = tl.load(GateInPtr + row * gate_in_stride).to(tl.float32)

        if DYNAMIC_META:
            dyn_tau = tl.load(GateParamsPtr).to(tl.float32)
            dyn_temp = tl.load(GateParamsPtr + 1).to(tl.float32)
            dyn_latch = tl.load(GlobalMetaPtr).to(tl.float32) != 0.0
            dyn_hard = tl.load(GlobalMetaPtr + 1).to(tl.float32) != 0.0
            layer_has_probe = dyn_temp > 0.0
            s0_chk = tl.load(StrengthPtr).to(tl.float32)
            s1_chk = tl.load(StrengthPtr + strength_stride).to(tl.float32) if RANK >= 2 else tl.full((), 0.0, tl.float32)
            s2_chk = tl.load(StrengthPtr + 2 * strength_stride).to(tl.float32) if RANK == 3 else tl.full((), 0.0, tl.float32)
            layer_has_strength = (s0_chk != 0.0) | (s1_chk != 0.0) | (s2_chk != 0.0)
            skip_row = (ts == 0.0) | ((~layer_has_probe) & (~layer_has_strength))
        else:
            dyn_tau = tl.cast(gate_tau, tl.float32)
            dyn_temp = tl.cast(gate_temp, tl.float32)
            layer_has_probe = HAS_GATE_PROBE
            layer_has_strength = HAS_STRENGTH
            skip_row = ts == 0.0

        # Fast path when this token has steering disabled (steering_scale == 0.0)
        # or this slot layer is inactive (omitted from the runtime overlay).
        if skip_row:
            if WRITE_STATE:
                need_probe_state = (layer_has_probe & dyn_latch) if DYNAMIC_META else HAS_GATE_PROBE
                if need_probe_state:
                    sum_sq = tl.full((), 0.0, tl.float32)
                    dot_probe = tl.full((), 0.0, tl.float32)
                    for start in range(0, HIDDEN, BLOCK_D):
                        cols = start + tl.arange(0, BLOCK_D)
                        mask = cols < HIDDEN
                        x = tl.load(raw_base + cols, mask, other=0.0).to(tl.float32)
                        sum_sq += tl.sum(x * x, 0)
                        gp = tl.load(GateProbePtr + cols, mask, other=0.0).to(tl.float32)
                        dot_probe += tl.sum(x * gp, 0)
                    inv_rms = tl.rsqrt(sum_sq / HIDDEN + eps_f)
                    proj = (dot_probe * inv_rms).to(tl.float32)
                    if DYNAMIC_META:
                        g_hard = tl.where(proj >= dyn_tau, 1.0, 0.0).to(tl.float32)
                        g_soft = tl.sigmoid((proj - dyn_tau) / dyn_temp).to(tl.float32)
                        g = tl.where(dyn_hard, g_hard, g_soft).to(tl.float32)
                        if HAS_GATE_IN:
                            g = tl.where(gate_in >= 0.0, tl.maximum(gate_in, g), g)
                    else:
                        if HARD_GATE:
                            g = tl.where(proj >= dyn_tau, 1.0, 0.0).to(tl.float32)
                        else:
                            g = tl.sigmoid((proj - dyn_tau) / dyn_temp).to(tl.float32)
                        if LATCH and HAS_GATE_IN:
                            g = tl.maximum(gate_in, g)
                    tl.store(NewStatePtr + row * new_state_stride, g)
                else:
                    tl.store(NewStatePtr + row * new_state_stride, gate_in)
            if not INPLACE_OUT:
                src_u = unsteered_base.to(tl.pointer_type(tl.uint16))
                dst_o = out_base.to(tl.pointer_type(tl.uint16))
                for start in range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    tl.store(dst_o + cols, tl.load(src_u + cols, mask, other=0), mask)
            if WRITE_MIXED:
                src_r = raw_base.to(tl.pointer_type(tl.uint16))
                dst_m = mixed_base.to(tl.pointer_type(tl.uint16))
                for start in range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    tl.store(dst_m + cols, tl.load(src_r + cols, mask, other=0), mask)
            return

        # Pass 1: single read of raw_mixed fusing RMS + gate_probe dot + read_basis projections.
        sum_sq = tl.full((), 0.0, tl.float32)
        dot_probe = tl.full((), 0.0, tl.float32)
        c0 = tl.full((), 0.0, tl.float32)
        c1 = tl.full((), 0.0, tl.float32)
        c2 = tl.full((), 0.0, tl.float32)
        for start in range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            x = tl.load(raw_base + cols, mask, other=0.0).to(tl.float32)
            if layer_has_probe:
                sum_sq += tl.sum(x * x, 0)
                gp = tl.load(GateProbePtr + cols, mask, other=0.0).to(tl.float32)
                dot_probe += tl.sum(x * gp, 0)
            if layer_has_strength:
                rb0 = tl.load(ReadBasisPtr + cols, mask, other=0.0).to(tl.float32)
                c0 += tl.sum(x * rb0, 0)
                if RANK >= 2:
                    rb1 = tl.load(ReadBasisPtr + read_basis_stride + cols, mask, other=0.0).to(tl.float32)
                    c1 += tl.sum(x * rb1, 0)
                if RANK == 3:
                    rb2 = tl.load(ReadBasisPtr + 2 * read_basis_stride + cols, mask, other=0.0).to(tl.float32)
                    c2 += tl.sum(x * rb2, 0)

        if layer_has_probe:
            inv_rms = tl.rsqrt(sum_sq / HIDDEN + eps_f)
            proj = (dot_probe * inv_rms).to(tl.float32)
            if DYNAMIC_META:
                g_hard = tl.where(proj >= dyn_tau, 1.0, 0.0).to(tl.float32)
                g_soft = tl.sigmoid((proj - dyn_tau) / dyn_temp).to(tl.float32)
                g = tl.where(dyn_hard, g_hard, g_soft).to(tl.float32)
            else:
                if HARD_GATE:
                    g = tl.where(proj >= dyn_tau, 1.0, 0.0).to(tl.float32)
                else:
                    g = tl.sigmoid((proj - dyn_tau) / dyn_temp).to(tl.float32)
            if HAS_GATE_IN:
                if DYNAMIC_META:
                    latched_g = tl.where(gate_in >= 0.0, tl.maximum(gate_in, g), g)
                    g = tl.where(dyn_latch, latched_g, g)
                elif LATCH:
                    g = tl.maximum(gate_in, g)
            if WRITE_STATE:
                out_state = tl.where(dyn_latch, g, gate_in) if DYNAMIC_META else g
                tl.store(NewStatePtr + row * new_state_stride, out_state)
            eff_scale = tl.where(g == 0.0, 0.0, ts * g).to(tl.float32)
        else:
            if WRITE_STATE:
                tl.store(NewStatePtr + row * new_state_stride, gate_in)
            if HAS_GATE_IN:
                if DYNAMIC_META:
                    latched_scale = tl.where(gate_in < 0.0, ts, tl.where(gate_in == 0.0, 0.0, ts * gate_in))
                    eff_scale = tl.where(dyn_latch, latched_scale, ts).to(tl.float32)
                elif LATCH:
                    eff_scale = tl.where(gate_in == 0.0, 0.0, ts * gate_in).to(tl.float32)
                else:
                    eff_scale = ts
            else:
                eff_scale = ts

        skip_proj = (eff_scale == 0.0) | (~layer_has_strength) if DYNAMIC_META else (eff_scale == 0.0)
        if skip_proj:
            if not INPLACE_OUT:
                src_u = unsteered_base.to(tl.pointer_type(tl.uint16))
                dst_o = out_base.to(tl.pointer_type(tl.uint16))
                for start in range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    tl.store(dst_o + cols, tl.load(src_u + cols, mask, other=0), mask)
            if WRITE_MIXED:
                src_r = raw_base.to(tl.pointer_type(tl.uint16))
                dst_m = mixed_base.to(tl.pointer_type(tl.uint16))
                for start in range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    tl.store(dst_m + cols, tl.load(src_r + cols, mask, other=0), mask)
            return

        if HAS_STRENGTH:
            if STRENGTH_IS_TENSOR:
                c0 *= eff_scale * tl.load(StrengthPtr).to(tl.float32)
                if RANK >= 2:
                    c1 *= eff_scale * tl.load(StrengthPtr + strength_stride).to(tl.float32)
                if RANK == 3:
                    c2 *= eff_scale * tl.load(StrengthPtr + 2 * strength_stride).to(tl.float32)
            else:
                alpha = eff_scale * tl.cast(strength_scalar, tl.float32)
                c0 *= alpha
                c1 *= alpha
                c2 *= alpha

        # Pass 2: subspace projection -> BF16 rounding -> RMS sum of squares.
        sum_sq2 = tl.full((), 0.0, tl.float32)
        for start in range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            x = tl.load(raw_base + cols, mask, other=0.0).to(tl.float32)
            if HAS_STRENGTH:
                x -= c0 * tl.load(BasisPtr + cols, mask, other=0.0).to(tl.float32)
                if RANK >= 2:
                    x -= c1 * tl.load(BasisPtr + basis_stride + cols, mask, other=0.0).to(tl.float32)
                if RANK == 3:
                    x -= c2 * tl.load(BasisPtr + 2 * basis_stride + cols, mask, other=0.0).to(tl.float32)
            m = x.to(RawPtr.dtype.element_ty)
            if WRITE_MIXED:
                tl.store(mixed_base + cols, m, mask)
            mf = m.to(tl.float32)
            sum_sq2 += tl.sum(mf * mf, 0)

        # Pass 3: second BF16 rounding after RMSNorm, then gain -> OutPtr.
        inv_rms2 = tl.rsqrt(sum_sq2 / HIDDEN + output_eps)
        for start in range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            if WRITE_MIXED:
                m = tl.load(mixed_base + cols, mask, other=0.0)
            else:
                x = tl.load(raw_base + cols, mask, other=0.0).to(tl.float32)
                if HAS_STRENGTH:
                    x -= c0 * tl.load(BasisPtr + cols, mask, other=0.0).to(tl.float32)
                    if RANK >= 2:
                        x -= c1 * tl.load(BasisPtr + basis_stride + cols, mask, other=0.0).to(tl.float32)
                    if RANK == 3:
                        x -= c2 * tl.load(BasisPtr + 2 * basis_stride + cols, mask, other=0.0).to(tl.float32)
                m = x.to(RawPtr.dtype.element_ty)
            normed = (m.to(tl.float32) * inv_rms2).to(RawPtr.dtype.element_ty)
            n = tl.load(NormPtr + cols, mask, other=0.0).to(tl.float32)
            tl.store(out_base + cols, (n * normed.to(tl.float32)).to(OutPtr.dtype.element_ty), mask)

    return _steer_attnres_mixture_kernel


try:
    _steer_attnres_mixture_kernel = _build_steer_attnres_mixture_kernel()
except ImportError:
    _steer_attnres_mixture_kernel = None

_STEER_ATTNRES_MIXTURE_KERNEL = _steer_attnres_mixture_kernel


def steer_attnres_mixture(raw_mixed: torch.Tensor, unsteered_output: torch.Tensor, norm: torch.Tensor, *,
                          eps: float, output_eps: float, steering: Kimi31LayerSteering, token_scale: torch.Tensor,
                          gate_state: torch.Tensor | None = None, latch: bool = True,
                          gate_mode: str = "soft", inplace_output: bool = False,
                          return_mixed: bool = True,
                          state_out: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Project the raw mixture without feeding the correction back into the block history."""
    import torch

    basis_2d = steering.basis.unsqueeze(0) if steering.basis.ndim == 1 else steering.basis
    read_basis = steering.read_basis
    if read_basis is not None and read_basis.ndim == 1:
        read_basis = read_basis.unsqueeze(0)
    rank = int(basis_2d.shape[0]) if basis_2d.ndim == 2 else 0
    rows, hidden = (int(raw_mixed.shape[0]), int(raw_mixed.shape[1])) if raw_mixed.ndim == 2 else (0, 0)
    if state_out is not None and (
        state_out.device != raw_mixed.device
        or state_out.dtype != torch.float32
        or state_out.shape != (rows, 1)
        or (rows > 1 and state_out.stride(0) == 0)
    ):
        raise ValueError("steering state_out must be a non-broadcast FP32 [tokens, 1] tensor on the input device")
    can_fuse = (
        raw_mixed.device.type == "cuda"
        and raw_mixed.ndim == 2
        and hidden > 0
        and unsteered_output.shape == raw_mixed.shape
        and raw_mixed.dtype == torch.bfloat16
        and unsteered_output.dtype == torch.bfloat16
        and raw_mixed.stride(1) == 1
        and unsteered_output.stride(1) == 1
        and norm.ndim == 1
        and norm.shape[0] == hidden
        and norm.is_contiguous()
        and norm.device == raw_mixed.device
        and basis_2d.ndim == 2
        and basis_2d.shape[1] == hidden
        and basis_2d.dtype == torch.float32
        and basis_2d.stride(1) == 1
        and basis_2d.device == raw_mixed.device
        and rank in (1, 2, 3)
        and (
            read_basis is None
            or (
                read_basis.ndim == 2
                and read_basis.shape == (rank, hidden)
                and read_basis.dtype == torch.float32
                and read_basis.stride(1) == 1
                and read_basis.device == raw_mixed.device
            )
        )
        and (
            steering.gate_probe is None
            or (
                steering.gate_probe.ndim == 1
                and steering.gate_probe.shape[0] == hidden
                and steering.gate_probe.dtype == torch.float32
                and steering.gate_probe.is_contiguous()
                and steering.gate_probe.device == raw_mixed.device
            )
        )
        and token_scale.device == raw_mixed.device
        and token_scale.dtype == torch.float32
        and token_scale.shape in ((rows,), (rows, 1))
        and (
            gate_state is None
            or (
                gate_state.device == raw_mixed.device
                and gate_state.dtype == torch.float32
                and gate_state.shape == (rows, 1)
            )
        )
        and gate_mode in ("soft", "hard")
        and (
            steering.gate_params is not None
            or steering.gate_probe is None
            or (steering.gate_tau is not None and steering.gate_temp is not None and steering.gate_temp > 0)
        )
        and (
            (steering.gate_params is None and steering.global_meta is None)
            or (
                steering.gate_params is not None
                and steering.global_meta is not None
                and steering.gate_params.device == raw_mixed.device
                and steering.global_meta.device == raw_mixed.device
                and steering.gate_params.dtype == torch.float32
                and steering.global_meta.dtype == torch.float32
                and steering.gate_params.is_contiguous()
                and steering.global_meta.is_contiguous()
                and steering.gate_params.shape == (2,)
                and steering.global_meta.shape == (2,)
                and isinstance(steering.strength, torch.Tensor)
            )
        )
    )
    if can_fuse and _STEER_ATTNRES_MIXTURE_KERNEL is not None:
        dynamic_meta = steering.gate_params is not None
        tensor_strength = isinstance(steering.strength, torch.Tensor)
        if tensor_strength:
            if (
                steering.strength.device != raw_mixed.device
                or steering.strength.dtype != torch.float32
                or steering.strength.ndim != 1
                or steering.strength.shape[0] not in (1, rank)
            ):
                can_fuse = False
        if can_fuse:
            out = unsteered_output if inplace_output else torch.empty_like(unsteered_output)
            mixed_out = torch.empty_like(raw_mixed) if return_mixed else None
            write_state = (steering.gate_probe is not None and bool(latch)) or dynamic_meta
            if write_state:
                new_state = (
                    state_out
                    if state_out is not None
                    else torch.empty((rows, 1), dtype=torch.float32, device=raw_mixed.device)
                )
            else:
                new_state = gate_state
            if rows > 0 and hidden > 0:
                block_d = min(1024, 1 << (hidden - 1).bit_length())
                num_warps = 8 if block_d >= 1024 else 4
                fused_read_basis = basis_2d if read_basis is None else read_basis
                strength_ptr = steering.strength if tensor_strength else basis_2d
                strength_scalar = 0.0 if tensor_strength else float(steering.strength)
                strength_stride = (
                    int(steering.strength.stride(0))
                    if tensor_strength and steering.strength.numel() > 1
                    else 0
                )
                has_strength = tensor_strength or strength_scalar != 0.0
                has_probe = steering.gate_probe is not None
                probe_ptr = steering.gate_probe if has_probe else basis_2d
                gate_params_ptr = steering.gate_params if dynamic_meta else token_scale
                global_meta_ptr = steering.global_meta if dynamic_meta else token_scale
                gate_in_ptr = gate_state if gate_state is not None else token_scale
                new_state_ptr = new_state if write_state else token_scale
                unsteered_ptr = out if inplace_output else unsteered_output
                mixed_out_ptr = mixed_out if return_mixed else raw_mixed
                torch.library.wrap_triton(_STEER_ATTNRES_MIXTURE_KERNEL)[(rows,)](
                    raw_mixed,
                    unsteered_ptr,
                    norm,
                    out,
                    mixed_out_ptr,
                    basis_2d,
                    fused_read_basis,
                    strength_ptr,
                    strength_scalar,
                    probe_ptr,
                    0.0 if (dynamic_meta or not has_probe) else float(steering.gate_tau),
                    1.0 if (dynamic_meta or not has_probe) else float(steering.gate_temp),
                    gate_params_ptr,
                    global_meta_ptr,
                    token_scale,
                    gate_in_ptr,
                    new_state_ptr,
                    raw_mixed.stride(0),
                    0 if inplace_output else unsteered_output.stride(0),
                    out.stride(0),
                    0 if not return_mixed else mixed_out.stride(0),
                    basis_2d.stride(0),
                    fused_read_basis.stride(0),
                    token_scale.stride(0),
                    0 if gate_state is None else gate_state.stride(0),
                    0 if not write_state else new_state.stride(0),
                    strength_stride,
                    float(eps),
                    float(output_eps),
                    HIDDEN=hidden,
                    RANK=rank,
                    HAS_STRENGTH=has_strength,
                    STRENGTH_IS_TENSOR=tensor_strength,
                    HAS_GATE_PROBE=has_probe,
                    HAS_GATE_IN=gate_state is not None,
                    LATCH=bool(latch),
                    HARD_GATE=(gate_mode == "hard"),
                    DYNAMIC_META=dynamic_meta,
                    WRITE_STATE=write_state,
                    INPLACE_OUT=bool(inplace_output),
                    WRITE_MIXED=bool(return_mixed),
                    BLOCK_D=block_d,
                    num_warps=num_warps,
                )
            return out, mixed_out, new_state

    mixed, scale, state = _project(raw_mixed, steering, token_scale, gate_state, latch=latch, gate_mode=gate_mode,
                                   normalize_eps=eps, inplace=False)
    # Match AttnRes rounding before the gain. Disabled rows retain the reducer's own rounding.
    normalized = _normalize(mixed, output_eps).to(raw_mixed.dtype)
    output = (norm.float() * normalized.float()).to(unsteered_output.dtype)
    active = scale != 0.0
    if steering.gate_params is not None and isinstance(steering.strength, torch.Tensor):
        active = active & (steering.strength != 0.0).any()
    final_out = torch.where(active, output, unsteered_output, out=unsteered_output if inplace_output else None)
    final_mixed = torch.where(active, mixed, raw_mixed) if return_mixed else None
    if state_out is not None and state is not None:
        if state is not state_out:
            state_out.copy_(state)
        state = state_out
    return final_out, final_mixed, state
