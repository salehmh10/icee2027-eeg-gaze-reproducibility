"""G5 raw-EEG conditional flow field and explicit Euler sampling.

Unlike G1--G4's discrete diffusion v-prediction head, this network predicts
dx/dt on x_t = (1-t)*noise + t*EEG, with continuous t in [0, 1]. The caller
owns the flow-matching target, data normalization and any auxiliary objectives.
Base and full G5 use this exact same architecture and fresh initialization.

All six default blocks preserve the electrode and temporal-patch axes. Time
and identity modulate the ordinary attention/MLP path; a separate Fourier-gaze
adapter adds a conditional residual. Spatial attention also receives the
existing low-rank gaze/identity bias and optional explicit sensor geometry.
These architectural branches do not establish physiological disentanglement.
The overlapping decoder follows G4, without G4's FFT branch or scale pyramid.

CPU forward calls validate values. CUDA callers must validate data and generate
continuous times before timed execution: forward checks metadata without
synchronizing every training or sampling step. Construction does no file I/O.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .c_generator_models import (
    _AxisAttention, _SinusoidalTime, _SpatialConditionBias, _integer, _real,
)


class _FlowConditions(nn.Module):
    def __init__(self, num_subjects: int, width: int) -> None:
        super().__init__()
        self.time_embedding = _SinusoidalTime(width)
        self.time_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.subject_embedding = nn.Embedding(num_subjects, width)
        self.subject_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer("gaze_frequencies", math.pi * torch.tensor([1., 2., 4., 8.]))
        self.gaze_projection = nn.Sequential(nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor, gaze: torch.Tensor, subjects: torch.Tensor):
        dtype = self.time_projection[0].weight.dtype
        gaze = gaze.to(dtype=dtype)
        angles = gaze[:, :, None] * self.gaze_frequencies.to(dtype=dtype)[None, None, :]
        features = torch.cat((gaze, angles.sin().flatten(1), angles.cos().flatten(1)), dim=1)
        # 1000 changes only the embedding's frequency range, not the number of
        # noise levels or the continuous mathematical interval [0, 1].
        time = self.time_projection(self.time_embedding(t.float() * 1000.).to(dtype=dtype))
        subject = self.subject_projection(self.subject_embedding(subjects))
        return time + subject, self.gaze_projection(features)


class _FlowBlock(nn.Module):
    """Factorized attention plus an explicit, separately modulated gaze path."""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.temporal_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.spatial_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.temporal_attention = _AxisAttention(width, heads, dropout)
        self.spatial_attention = _AxisAttention(width, heads, dropout)
        self.context_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * width, width), nn.Dropout(dropout))
        self.gaze_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.gaze_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        self.gaze_response = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                           nn.Linear(width, width), nn.Dropout(dropout))
        for modulation in (self.context_modulation, self.gaze_modulation):
            nn.init.normal_(modulation[-1].weight, std=0.001)
            nn.init.zeros_(modulation[-1].bias)

    def forward(self, x, context, gaze_condition, spatial_bias):
        ts, tb, ss, sb, ms, mb = self.context_modulation(context)[:, None, None, :].chunk(6, -1)
        x = x + self.temporal_attention(self.temporal_norm(x) * (1. + ts) + tb)
        spatial = self.spatial_norm(x) * (1. + ss) + sb
        x = x + self.spatial_attention(spatial.transpose(1, 2), spatial_bias).transpose(1, 2)
        x = x + self.mlp(self.mlp_norm(x) * (1. + ms) + mb)
        scale, shift, gate = self.gaze_modulation(gaze_condition)[:, None, None, :].chunk(3, -1)
        response = self.gaze_response(self.gaze_norm(x) * (1. + scale.tanh()) + shift)
        return x + 0.1 * (1. + gate.tanh()) * response


class GazeResponseFlowGenerator(nn.Module):
    model_name = "g5"

    def __init__(self, num_subjects: int, *, channels: int = 128, time_samples: int = 500,
                 width: int = 192, heads: int = 6, depth: int = 6, patch_size: int = 25,
                 interaction_rank: int = 8, subject_bias_bound: float = 0.5,
                 dropout: float = 0.0, use_geometry: bool = True,
                 activation_checkpointing: bool = True,
                 electrode_coordinates: torch.Tensor | None = None) -> None:
        super().__init__()
        self.num_subjects = _integer(num_subjects, "num_subjects")
        self.channels = _integer(channels, "channels")
        self.time_samples = _integer(time_samples, "time_samples")
        self.width = _integer(width, "width", 4)
        self.depth = _integer(depth, "depth")
        heads = _integer(heads, "heads")
        self.patch_size = _integer(patch_size, "patch_size", 2)
        rank = _integer(interaction_rank, "interaction_rank")
        bound = _real(subject_bias_bound, "subject_bias_bound")
        dropout = _real(dropout, "dropout")
        if self.width % 2 or self.width % heads or dropout >= 1:
            raise ValueError("G5 requires even width divisible by heads and dropout < 1")
        if self.time_samples % self.patch_size:
            raise ValueError("G5 patch_size must divide time_samples")
        if not isinstance(use_geometry, bool) or not isinstance(activation_checkpointing, bool):
            raise TypeError("use_geometry and activation_checkpointing must be boolean")
        if use_geometry != (electrode_coordinates is not None):
            raise ValueError("Geometry requires use_geometry=True and explicit electrode_coordinates together")
        self.use_geometry = use_geometry
        self.activation_checkpointing = activation_checkpointing
        self.patch_count = self.time_samples // self.patch_size
        self.patch_embedding = nn.Linear(self.patch_size, self.width)
        self.electrode_embedding = nn.Parameter(torch.empty(1, self.channels, 1, self.width))
        self.temporal_embedding = nn.Parameter(torch.empty(1, 1, self.patch_count, self.width))
        nn.init.normal_(self.electrode_embedding, std=0.02)
        nn.init.normal_(self.temporal_embedding, std=0.02)
        self.condition_encoder = _FlowConditions(self.num_subjects, self.width)
        self.spatial_condition = _SpatialConditionBias(
            self.channels, heads, rank, self.num_subjects, self.width, bound)
        self._set_geometry(electrode_coordinates, heads)
        self.blocks = nn.ModuleList([_FlowBlock(self.width, heads, dropout) for _ in range(self.depth)])
        self.output_norm = nn.LayerNorm(self.width)
        self.output_projection = nn.Linear(self.width, 2 * self.patch_size)
        window = torch.hann_window(2 * self.patch_size, periodic=False).clamp_min(1e-3)
        self.overlap_length = (self.patch_count + 1) * self.patch_size
        divisor = F.fold(window[None, :, None].expand(1, -1, self.patch_count),
                         output_size=(1, self.overlap_length), kernel_size=(1, 2 * self.patch_size),
                         stride=(1, self.patch_size))
        self.register_buffer("overlap_window", window)
        self.register_buffer("overlap_divisor", divisor.reshape(1, 1, self.overlap_length))
        local_width = max(8, self.width // 4)
        self.local_refinement = nn.Sequential(nn.Conv1d(2, local_width, 7, padding=3), nn.SiLU(),
                                              nn.Conv1d(local_width, 1, 7, padding=3))

    def _set_geometry(self, electrode_coordinates, heads):
        if not self.use_geometry:
            self.register_buffer("electrode_coordinates", None)
            self.register_buffer("geometry_distance_scale", None)
            self.register_buffer("geometry_distances", None)
            self.register_parameter("geometry_strength", None)
            return
        if not isinstance(electrode_coordinates, torch.Tensor) or not electrode_coordinates.is_floating_point():
            raise TypeError("electrode_coordinates must be a floating-point tensor")
        coordinates = electrode_coordinates.detach().to(device="cpu", dtype=torch.float32).clone()
        if coordinates.shape != (self.channels, 3) or not torch.isfinite(coordinates).all() or self.channels < 2:
            raise ValueError("electrode_coordinates must be finite [channels,3], with at least two channels")
        centered = coordinates - coordinates.mean(0, keepdim=True)
        distances = torch.cdist(centered, centered)
        separations = distances[~torch.eye(self.channels, dtype=torch.bool)]
        if not torch.isfinite(separations).all() or torch.any(separations <= 0):
            raise ValueError("electrode_coordinates must contain distinct locations")
        scale = separations.median()
        self.register_buffer("electrode_coordinates", coordinates)
        self.register_buffer("geometry_distance_scale", scale)
        self.register_buffer("geometry_distances", (distances / scale).square())
        self.geometry_strength = nn.Parameter(torch.zeros(heads))

    def _validate(self, x, t, gaze, subjects):
        for name, tensor in (("x", x), ("t", t), ("gaze", gaze), ("subjects", subjects)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.channels, self.time_samples):
            raise ValueError(f"x must have shape [B, {self.channels}, {self.time_samples}]")
        batch = x.shape[0]
        if batch < 1 or not x.is_floating_point():
            raise ValueError("x must contain a nonempty floating-point batch")
        if tuple(t.shape) != (batch,) or not t.is_floating_point():
            raise ValueError("t must contain continuous floating-point times [B]")
        if tuple(gaze.shape) != (batch, 2) or not gaze.is_floating_point():
            raise ValueError("gaze must be floating-point normalized [B,2]")
        if tuple(subjects.shape) != (batch,) or subjects.dtype != torch.long:
            raise ValueError("subjects must be torch.long training-ID indices [B]")
        if any(value.device != x.device for value in (t, gaze, subjects)):
            raise ValueError("All four inputs must be on the same device")
        if x.device.type == "cpu":
            if not all(torch.isfinite(value).all() for value in (x, t, gaze)):
                raise ValueError("EEG, continuous time and gaze must be finite")
            if torch.any(t < 0) or torch.any(t > 1):
                raise ValueError("continuous flow time must be in [0,1]")
            if torch.any(subjects < 0) or torch.any(subjects >= self.num_subjects):
                raise ValueError("subject IDs outside configured training mapping")

    def _decode(self, tokens, state):
        batch, channels = tokens.shape[:2]
        patches = self.output_projection(self.output_norm(tokens))
        patches = patches * self.overlap_window.to(dtype=patches.dtype)
        columns = patches.reshape(batch * channels, self.patch_count, -1).transpose(1, 2)
        folded = F.fold(columns, output_size=(1, self.overlap_length),
                        kernel_size=(1, 2 * self.patch_size), stride=(1, self.patch_size))
        waveform = folded.reshape(batch * channels, 1, self.overlap_length)
        waveform = waveform / self.overlap_divisor.to(dtype=waveform.dtype)
        start = self.patch_size // 2
        waveform = waveform[..., start:start + self.time_samples]
        local_input = torch.cat((waveform, state.reshape(batch * channels, 1, self.time_samples).to(waveform.dtype)), dim=1)
        return (waveform + 0.1 * self.local_refinement(local_input)).reshape(batch, channels, self.time_samples)

    def forward(self, x, t, gaze, subject_ids):
        self._validate(x, t, gaze, subject_ids)
        patches = x.reshape(x.shape[0], self.channels, self.patch_count, self.patch_size)
        tokens = self.patch_embedding(patches)
        tokens = tokens + self.electrode_embedding.to(tokens.dtype) + self.temporal_embedding.to(tokens.dtype)
        context, gaze_condition = self.condition_encoder(t, gaze, subject_ids)
        bias = self.spatial_condition(gaze, subject_ids)
        if self.use_geometry:
            bias = bias - F.softplus(self.geometry_strength)[None, :, None, None] * self.geometry_distances
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, context, gaze_condition, bias, use_reentrant=False,
                                    preserve_rng_state=True)
            else:
                tokens = block(tokens, context, gaze_condition, bias)
        return self._decode(tokens, x)


def build_g5(num_subjects: int, config: Mapping | None = None, *, electrode_coordinates=None) -> nn.Module:
    """Construct a fresh G5; base/full differ in external losses, never layers."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    options = dict(config or {})
    allowed = {"channels", "time_samples", "width", "heads", "depth", "patch_size",
               "interaction_rank", "subject_bias_bound", "dropout", "use_geometry",
               "activation_checkpointing"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown G5 configuration keys: {sorted(unknown)}")
    return GazeResponseFlowGenerator(num_subjects, electrode_coordinates=electrode_coordinates, **options)


@torch.no_grad()
def flow_sample(model: nn.Module, noise: torch.Tensor, gaze: torch.Tensor, subjects: torch.Tensor,
                steps: int = 50, boundary: Callable[[], None] | None = None) -> torch.Tensor:
    """Integrate noise (t=0) to EEG (t=1) with ``steps`` FP32 Euler evaluations.

    The final field evaluation is at (steps-1)/steps; the final state is at 1.
    No DDIM/DDPM schedule, clipping, classifier-free guidance or fresh noise is
    hidden here. ``boundary`` runs after every update for safe cooling control.
    The model's original training/evaluation state is restored even on failure.
    """
    steps = _integer(steps, "steps")
    if boundary is not None and not callable(boundary):
        raise TypeError("boundary must be callable or None")
    if not isinstance(noise, torch.Tensor) or noise.ndim != 3 or noise.shape[0] < 1 or not noise.is_floating_point():
        raise ValueError("noise must be a nonempty floating-point [B,C,T] tensor")
    if not isinstance(gaze, torch.Tensor) or tuple(gaze.shape) != (noise.shape[0], 2) or not gaze.is_floating_point():
        raise ValueError("gaze must be floating-point [B,2]")
    if not isinstance(subjects, torch.Tensor) or tuple(subjects.shape) != (noise.shape[0],) or subjects.dtype != torch.long:
        raise ValueError("subjects must be torch.long [B]")
    if gaze.device != noise.device or subjects.device != noise.device:
        raise ValueError("Sampling inputs must be on the same device")
    if not torch.isfinite(noise).all() or not torch.isfinite(gaze).all():
        raise ValueError("Sampling noise and gaze must be finite")
    if any(parameter.is_floating_point() and parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("flow_sample requires FP32 model parameters; AMP training keeps FP32 master weights")
    was_training = model.training
    model.eval()
    try:
        state = noise.detach().to(dtype=torch.float32).clone()
        condition = gaze.to(dtype=torch.float32)
        dt = 1. / steps
        with torch.autocast(device_type=noise.device.type, enabled=False):
            for index in range(steps):
                t = torch.full((noise.shape[0],), index / steps, device=noise.device, dtype=torch.float32)
                velocity = model(state, t, condition, subjects)
                if velocity.shape != state.shape or not velocity.is_floating_point():
                    raise ValueError("Flow model must return a floating-point velocity with the state's shape")
                state = state + dt * velocity.float()
                if boundary is not None:
                    boundary()
        if not torch.isfinite(state).all():
            raise FloatingPointError("Flow integration produced nonfinite EEG")
        return state
    finally:
        model.train(was_training)
