"""Proposed G4: a multiscale raw-waveform / noisy-frequency denoiser.

The default six factorized blocks run at 20, 10, then 20 temporal patches.
Frequency tokens are computed ONLY from the current noisy input x_t; no clean
EEG, target spectrum, pretrained encoder, or fitted preprocessing enters this
model. Two bidirectional exchanges operate per electrode at the coarse scale.
Overlapping output patches and a local convolutional correction avoid isolated
patch reconstructions. Geometry and gaze/identity spatial bias follow G3.

This is a proposed adaptation, not a faithful reproduction of a named paper or
an empirically established improvement. Its forward output is a velocity head;
the caller owns the 1000-level diffusion schedule and optimization objective.
Construction performs no file access or training. As in the frozen generators,
CUDA input values must be validated by the caller before timed training; CPU
calls additionally reject nonfinite/out-of-range values for clear diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn
from torch.nn import functional as F

from .c_generator_models import (
    _FactorizedBlock, _InputContract, _SinusoidalTime, _SpatialConditionBias,
    _integer, _real,
)


class _SeparateConditions(nn.Module):
    def __init__(self, num_subjects: int, width: int):
        super().__init__()
        self.time_embedding = _SinusoidalTime(width)
        self.time_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        # The normalized numeric coordinates and four fixed Fourier scales.
        self.register_buffer("gaze_frequencies", math.pi * torch.tensor([1., 2., 4., 8.]))
        self.gaze_projection = nn.Sequential(nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width))
        self.subject_embedding = nn.Embedding(num_subjects, width)
        self.subject_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t, gaze, subjects):
        dtype = self.time_projection[0].weight.dtype
        gaze = gaze.to(dtype=dtype)
        angles = gaze[:, :, None] * self.gaze_frequencies.to(dtype=dtype)[None, None, :]
        encoded_gaze = torch.cat((gaze, angles.sin().flatten(1), angles.cos().flatten(1)), dim=1)
        return (self.time_projection(self.time_embedding(t).to(dtype=dtype)),
                self.gaze_projection(encoded_gaze),
                self.subject_projection(self.subject_embedding(subjects)))


class _ConditionedFactorizedBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.condition_mix = nn.Linear(3 * width, width)
        self.block = _FactorizedBlock(width, heads, dropout)
        # Small, nonzero adaptive modulation exposes all conditions from the
        # first forward pass without making a zero-gated initialization claim.
        nn.init.normal_(self.block.modulation[-1].weight, std=0.001)

    def forward(self, tokens, conditions, spatial_bias):
        mixed = self.condition_mix(torch.cat(conditions, dim=-1))
        return self.block(tokens, mixed, spatial_bias)


class _NoisyFrequencyEncoder(nn.Module):
    def __init__(self, width, tokens):
        super().__init__()
        self.tokens = tokens
        self.encoder = nn.Sequential(nn.Conv1d(2, width, 3, padding=1), nn.SiLU(),
                                     nn.Conv1d(width, width, 3, padding=1), nn.SiLU())
        self.position = nn.Parameter(torch.empty(1, 1, tokens, width))
        nn.init.normal_(self.position, std=0.02)

    def forward(self, noisy):
        batch, channels, _ = noisy.shape
        # CUDA half FFT requires special lengths; EEG length 500 is not one.
        # FFT and the real/imaginary representation are always built in FP32.
        with torch.autocast(device_type=noisy.device.type, enabled=False):
            spectrum = torch.fft.rfft(noisy.float(), dim=-1, norm="ortho")
            paired = torch.stack((spectrum.real, spectrum.imag), dim=2)
        encoded = self.encoder(paired.reshape(batch * channels, 2, -1))
        encoded = F.adaptive_avg_pool1d(encoded, self.tokens).transpose(1, 2)
        encoded = encoded.reshape(batch, channels, self.tokens, -1)
        return encoded + self.position.to(dtype=encoded.dtype)


class _CrossDomainExchange(nn.Module):
    """Per-electrode bidirectional attention; never joint C*P by C*P attention."""
    def __init__(self, width, frequency_width, heads, dropout):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.dropout = dropout
        self.time_norm = nn.LayerNorm(width)
        self.frequency_norm = nn.LayerNorm(frequency_width)
        self.condition = nn.Linear(3 * width, width + frequency_width)
        self.time_query = nn.Linear(width, width)
        self.frequency_key_value = nn.Linear(frequency_width, 2 * width)
        self.time_output = nn.Linear(width, width)
        self.frequency_query = nn.Linear(frequency_width, width)
        self.time_key_value = nn.Linear(width, 2 * width)
        self.frequency_output = nn.Linear(width, frequency_width)

    def _attend(self, query, key, value):
        batch, channels, count, width = query.shape
        def heads(tensor):
            return tensor.reshape(batch * channels, tensor.shape[2], self.heads, self.head_width).transpose(1, 2)
        result = F.scaled_dot_product_attention(
            heads(query), heads(key), heads(value),
            dropout_p=self.dropout if self.training else 0.0)
        return result.transpose(1, 2).reshape(batch, channels, count, width)

    def forward(self, temporal, frequency, conditions):
        time_shift, frequency_shift = self.condition(torch.cat(conditions, dim=-1)).split(
            [temporal.shape[-1], frequency.shape[-1]], dim=-1)
        t = self.time_norm(temporal) + time_shift[:, None, None, :]
        f = self.frequency_norm(frequency) + frequency_shift[:, None, None, :]
        tk, tv = self.time_key_value(t).chunk(2, dim=-1)
        frequency = frequency + self.frequency_output(self._attend(self.frequency_query(f), tk, tv))
        # The return path uses the updated frequency tokens, so both attention
        # directions affect the denoiser even in the final exchange.
        updated = self.frequency_norm(frequency) + frequency_shift[:, None, None, :]
        fk, fv = self.frequency_key_value(updated).chunk(2, dim=-1)
        temporal = temporal + self.time_output(self._attend(self.time_query(t), fk, fv))
        return temporal, frequency


class MultiScaleTimeFrequencyGenerator(_InputContract):
    model_name = "g4"

    def __init__(self, num_subjects, *, channels=128, time_samples=500, num_timesteps=1000,
                 width=192, heads=6, depth=6, patch_size=25, frequency_width=64,
                 frequency_tokens=32, interaction_rank=8, subject_bias_bound=0.5,
                 dropout=0.0, use_geometry=True, electrode_coordinates=None):
        super().__init__(channels, time_samples, num_subjects, num_timesteps)
        width = _integer(width, "width", 6)
        heads = _integer(heads, "heads")
        depth = _integer(depth, "depth", 3)
        self.patch_size = _integer(patch_size, "patch_size", 2)
        frequency_width = _integer(frequency_width, "frequency_width", 2)
        frequency_tokens = _integer(frequency_tokens, "frequency_tokens", 2)
        rank = _integer(interaction_rank, "interaction_rank")
        bound = _real(subject_bias_bound, "subject_bias_bound")
        dropout = _real(dropout, "dropout")
        if width % 2 or width % heads or width % 3 or depth % 3 or dropout >= 1:
            raise ValueError("G4 requires even width divisible by heads and three, depth divisible by three, dropout < 1")
        if self.time_samples % self.patch_size:
            raise ValueError("patch_size must divide time_samples")
        self.patch_count = self.time_samples // self.patch_size
        if self.patch_count < 2 or self.patch_count % 2:
            raise ValueError("G4 requires an even number of temporal patches")
        if frequency_tokens > self.time_samples // 2 + 1:
            raise ValueError("frequency_tokens cannot exceed available real-FFT bins")
        if not isinstance(use_geometry, bool):
            raise TypeError("use_geometry must be boolean")
        if use_geometry != (electrode_coordinates is not None):
            raise ValueError("Geometry requires use_geometry=True and explicit electrode_coordinates together")
        self.width, self.depth, self.stage_depth = width, depth, depth // 3
        self.use_geometry = use_geometry
        self.condition_encoder = _SeparateConditions(self.num_subjects, width)
        self.patch_embedding = nn.Linear(self.patch_size, width)
        # Centers stay aligned with non-overlapping raw patches; wider branches
        # see adjacent patches. For default p=25 these kernels are25,75,125.
        kernels = (self.patch_size, 3 * self.patch_size, 5 * self.patch_size)
        self.temporal_stem = nn.ModuleList([
            nn.Conv1d(1, width // 3, kernel, stride=self.patch_size,
                      padding=(kernel - self.patch_size) // 2) for kernel in kernels])
        self.electrode_embedding = nn.Parameter(torch.empty(1, self.channels, 1, width))
        self.temporal_embedding = nn.Parameter(torch.empty(1, 1, self.patch_count, width))
        nn.init.normal_(self.electrode_embedding, std=0.02)
        nn.init.normal_(self.temporal_embedding, std=0.02)
        self.spatial_condition = _SpatialConditionBias(self.channels, heads, rank, self.num_subjects, width, bound)
        self._set_geometry(electrode_coordinates, heads)
        self.blocks = nn.ModuleList([_ConditionedFactorizedBlock(width, heads, dropout) for _ in range(depth)])
        self.downsample = nn.Linear(2 * width, width)
        self.upsample = nn.Linear(width, 2 * width)
        self.skip_fusion = nn.Linear(2 * width, width)
        self.frequency_encoder = _NoisyFrequencyEncoder(frequency_width, frequency_tokens)
        self.exchanges = nn.ModuleList([_CrossDomainExchange(width, frequency_width, heads, dropout)
                                        for _ in range(2)])
        self.output_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, 2 * self.patch_size)
        window = torch.hann_window(2 * self.patch_size, periodic=False).clamp_min(1e-3)
        self.overlap_length = (self.patch_count + 1) * self.patch_size
        weights = window[None, :, None].expand(1, -1, self.patch_count)
        divisor = F.fold(weights, output_size=(1, self.overlap_length),
                         kernel_size=(1, 2 * self.patch_size), stride=(1, self.patch_size))
        self.register_buffer("overlap_window", window)
        self.register_buffer("overlap_divisor", divisor.reshape(1, 1, self.overlap_length))
        local_width = max(8, width // 4)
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
        distances = torch.cdist(coordinates - coordinates.mean(0, keepdim=True),
                                coordinates - coordinates.mean(0, keepdim=True))
        separations = distances[~torch.eye(self.channels, dtype=torch.bool)]
        if not torch.isfinite(separations).all() or torch.any(separations <= 0):
            raise ValueError("electrode_coordinates must contain distinct locations")
        scale = separations.median()
        self.register_buffer("electrode_coordinates", coordinates)
        self.register_buffer("geometry_distance_scale", scale)
        self.register_buffer("geometry_distances", (distances / scale).square())
        self.geometry_strength = nn.Parameter(torch.zeros(heads))

    def _validate(self, x, timesteps, gaze, subjects):
        self._check_inputs(x, timesteps, gaze, subjects)
        if x.device.type == "cpu":
            if not all(torch.isfinite(value).all() for value in (x, timesteps, gaze)):
                raise ValueError("EEG, timestep and gaze inputs must be finite")
            if torch.any(timesteps < 0) or torch.any(timesteps >= self.num_timesteps):
                raise ValueError("timesteps outside configured diffusion schedule")
            if torch.any(subjects < 0) or torch.any(subjects >= self.num_subjects):
                raise ValueError("subject IDs outside configured subject mapping")

    def _decode(self, tokens, noisy):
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
        local_input = torch.cat((waveform, noisy.reshape(batch * channels, 1, self.time_samples).to(waveform.dtype)), dim=1)
        return (waveform + 0.1 * self.local_refinement(local_input)).reshape(batch, channels, self.time_samples)

    def forward(self, x, timesteps, gaze, subject_ids):
        self._validate(x, timesteps, gaze, subject_ids)
        batch = x.shape[0]
        raw = x.reshape(batch, self.channels, self.patch_count, self.patch_size)
        stem_input = x.reshape(batch * self.channels, 1, self.time_samples)
        stem = torch.cat([F.silu(branch(stem_input)) for branch in self.temporal_stem], dim=1)
        stem = stem.transpose(1, 2).reshape(batch, self.channels, self.patch_count, self.width)
        tokens = self.patch_embedding(raw) + stem
        tokens = tokens + self.electrode_embedding.to(tokens.dtype) + self.temporal_embedding.to(tokens.dtype)
        conditions = self.condition_encoder(timesteps, gaze, subject_ids)
        bias = self.spatial_condition(gaze, subject_ids)
        if self.use_geometry:
            bias = bias - F.softplus(self.geometry_strength)[None, :, None, None] * self.geometry_distances
        for block in self.blocks[:self.stage_depth]:
            tokens = block(tokens, conditions, bias)
        skip = tokens
        tokens = self.downsample(tokens.reshape(batch, self.channels, self.patch_count // 2, 2 * self.width))
        frequency = self.frequency_encoder(x)
        tokens, frequency = self.exchanges[0](tokens, frequency, conditions)
        for block in self.blocks[self.stage_depth:2 * self.stage_depth]:
            tokens = block(tokens, conditions, bias)
        tokens, frequency = self.exchanges[1](tokens, frequency, conditions)
        tokens = self.upsample(tokens).reshape(batch, self.channels, self.patch_count, self.width)
        tokens = self.skip_fusion(torch.cat((tokens, skip), dim=-1))
        for block in self.blocks[2 * self.stage_depth:]:
            tokens = block(tokens, conditions, bias)
        return self._decode(tokens, x)


def build_g4(num_subjects, config: Mapping | None = None, *, electrode_coordinates=None):
    """Build an unfitted G4; unknown fields fail rather than being ignored."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    options = dict(config or {})
    allowed = {"channels", "time_samples", "num_timesteps", "width", "heads", "depth", "patch_size",
               "frequency_width", "frequency_tokens", "interaction_rank", "subject_bias_bound", "dropout", "use_geometry"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown G4 configuration keys: {sorted(unknown)}")
    return MultiScaleTimeFrequencyGenerator(num_subjects, electrode_coordinates=electrode_coordinates, **options)
