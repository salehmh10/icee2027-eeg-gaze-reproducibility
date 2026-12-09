"""Provisional Part C generators for an explicitly launched resource pilot.

Construction never reads files, loads checkpoints, fits preprocessing, or starts
training. The caller supplies normalized EEG/gaze and contiguous known-subject
indices. Forward maps ``(x, timesteps, gaze, subject_ids)`` to an x-shaped tensor;
the caller defines the diffusion schedule, v target, objective and optimizer.
Timesteps must be in [0, num_timesteps), gaze must be finite, and subject indices
must be in [0, num_subjects). Validate these values before timing: forward checks
metadata only, without device-to-host reductions that would distort the pilot.

G1/G2 follow the *topology* of the earlier resting-EEG U-Net: widths
64/128/256/256, two residual blocks per level, GroupNorm and deep attention.
They are new adaptations, not checkpoint-compatible reproductions. G1 adds the
joint time/gaze/identity condition; G2 uses its scale/shift modulation. Inputs
are right-padded to a multiple of eight and outputs cropped, so 500 stays 500.

G3 preserves electrode and temporal-patch axes, alternating attention along
them. Its spatial logits include a shared gaze bias and a bounded subject/gaze
interaction. This is an experimental computational design, not evidence of
physiological disentanglement or a demonstrated novelty/performance claim.
Optional geometry requires explicit coordinates in the input channel order;
learned electrode embeddings are identifiers, not invented physical positions.
No execution or empirical validation is implied by this source implementation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn import functional as F


MODEL_NAMES = ("g1", "g2", "g3")


def _integer(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value: object, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return value


def _groups(channels: int) -> int:
    return next(group for group in range(min(8, channels), 0, -1)
                if channels % group == 0)


class _InputContract(nn.Module):
    def __init__(self, channels: int, time_samples: int, num_subjects: int,
                 num_timesteps: int) -> None:
        super().__init__()
        self.channels = _integer(channels, "channels")
        self.time_samples = _integer(time_samples, "time_samples")
        self.num_subjects = _integer(num_subjects, "num_subjects")
        self.num_timesteps = _integer(num_timesteps, "num_timesteps", 2)

    def _check_inputs(self, x: torch.Tensor, timesteps: torch.Tensor,
                      gaze: torch.Tensor, subject_ids: torch.Tensor) -> None:
        for name, tensor in (("x", x), ("timesteps", timesteps),
                             ("gaze", gaze), ("subject_ids", subject_ids)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.channels, self.time_samples):
            raise ValueError(f"x must have shape [B, {self.channels}, {self.time_samples}]")
        batch = x.shape[0]
        if batch < 1 or not x.is_floating_point():
            raise ValueError("x must contain a nonempty floating-point batch")
        if tuple(timesteps.shape) != (batch,) or tuple(subject_ids.shape) != (batch,):
            raise ValueError("timesteps and subject_ids must have shape [B]")
        if timesteps.dtype == torch.bool or timesteps.is_complex():
            raise TypeError("timesteps must be real numeric values")
        if tuple(gaze.shape) != (batch, 2) or not gaze.is_floating_point():
            raise ValueError("gaze must be floating-point normalized [B, 2]")
        if subject_ids.dtype != torch.long:
            raise TypeError("subject_ids must be torch.long contiguous training-ID indices")
        if any(tensor.device != x.device for tensor in (timesteps, gaze, subject_ids)):
            raise ValueError("All four inputs must be on the same device")


class _SinusoidalTime(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        if width < 4 or width % 2:
            raise ValueError("time embedding width must be even and >= 4")
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(width // 2, dtype=torch.float32)
            / (width // 2 - 1)
        )
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        angles = timesteps.float()[:, None] * self.frequencies.float()[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class _ConditionEncoder(nn.Module):
    def __init__(self, num_subjects: int, width: int, time_width: int,
                 subject_width: int) -> None:
        super().__init__()
        self.time_embedding = _SinusoidalTime(time_width)
        self.time_projection = nn.Sequential(
            nn.Linear(time_width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.gaze_projection = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.subject_embedding = nn.Embedding(num_subjects, subject_width)
        self.subject_projection = nn.Sequential(
            nn.Linear(subject_width, width), nn.SiLU(), nn.Linear(width, width),
        )

    def forward(self, timesteps: torch.Tensor, gaze: torch.Tensor,
                subject_ids: torch.Tensor) -> torch.Tensor:
        dtype = self.time_projection[0].weight.dtype
        return (
            self.time_projection(self.time_embedding(timesteps).to(dtype=dtype))
            + self.gaze_projection(gaze.to(dtype=dtype))
            + self.subject_projection(self.subject_embedding(subject_ids))
        )


class _Residual1D(nn.Module):
    def __init__(self, incoming: int, outgoing: int, condition_dim: int,
                 dropout: float, adaptive: bool) -> None:
        super().__init__()
        self.adaptive = adaptive
        self.norm1 = nn.GroupNorm(_groups(incoming), incoming)
        self.conv1 = nn.Conv1d(incoming, outgoing, 3, padding=1)
        self.condition = nn.Sequential(
            nn.SiLU(), nn.Linear(condition_dim, outgoing * (2 if adaptive else 1)),
        )
        self.norm2 = nn.GroupNorm(_groups(outgoing), outgoing)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Identity() if incoming == outgoing else nn.Conv1d(incoming, outgoing, 1)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        modulation = self.condition(condition).unsqueeze(-1)
        if self.adaptive:
            scale, shift = modulation.chunk(2, dim=1)
            h = self.norm2(h) * (1.0 + scale) + shift
        else:
            h = self.norm2(h + modulation)
        return self.skip(x) + self.conv2(self.dropout(F.silu(h)))


class _TemporalAttention1D(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_groups(width), width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.norm(x).transpose(1, 2)
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return x + attended.transpose(1, 2)


class ConditionalUNet1D(_InputContract):
    """Shared provisional G1/G2 topology; only residual conditioning differs."""

    def __init__(self, num_subjects: int, *, adaptive: bool, channels: int = 128,
                 time_samples: int = 500, num_timesteps: int = 1000,
                 widths: tuple[int, ...] = (64, 128, 256, 256),
                 condition_dim: int = 256, subject_embedding_dim: int = 128,
                 residual_blocks: int = 2, attention_levels: tuple[int, ...] = (2, 3),
                 attention_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__(channels, time_samples, num_subjects, num_timesteps)
        if not isinstance(widths, (tuple, list)) or not widths:
            raise ValueError("widths must be a nonempty sequence")
        widths = tuple(_integer(value, "widths") for value in widths)
        condition_dim = _integer(condition_dim, "condition_dim")
        subject_embedding_dim = _integer(subject_embedding_dim, "subject_embedding_dim")
        residual_blocks = _integer(residual_blocks, "residual_blocks")
        attention_heads = _integer(attention_heads, "attention_heads")
        if not isinstance(attention_levels, (tuple, list)):
            raise ValueError("attention_levels must be a sequence of level indices")
        attention_levels = {_integer(level, "attention_levels", 0) for level in attention_levels}
        if any(level >= len(widths) for level in attention_levels):
            raise ValueError("attention_levels contains an absent level")
        if any(widths[level] % attention_heads for level in attention_levels | {len(widths) - 1}):
            raise ValueError("Every attended width must be divisible by attention_heads")
        dropout = _real(dropout, "dropout")
        if dropout >= 1:
            raise ValueError("dropout must be less than one")
        self.model_name = "g2" if adaptive else "g1"
        self.pad_multiple = 2 ** (len(widths) - 1)
        self.condition_encoder = _ConditionEncoder(
            self.num_subjects, condition_dim, widths[0], subject_embedding_dim,
        )
        self.input_projection = nn.Conv1d(self.channels, widths[0], 3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.down_attention = nn.ModuleList()
        self.downsample = nn.ModuleList()
        for level, width in enumerate(widths):
            self.down_blocks.append(nn.ModuleList([
                _Residual1D(width, width, condition_dim, dropout, adaptive)
                for _ in range(residual_blocks)
            ]))
            self.down_attention.append(
                _TemporalAttention1D(width, attention_heads)
                if level in attention_levels else nn.Identity()
            )
            if level < len(widths) - 1:
                self.downsample.append(nn.Conv1d(width, widths[level + 1], 4, 2, 1))
        self.mid1 = _Residual1D(widths[-1], widths[-1], condition_dim, dropout, adaptive)
        self.mid_attention = _TemporalAttention1D(widths[-1], attention_heads)
        self.mid2 = _Residual1D(widths[-1], widths[-1], condition_dim, dropout, adaptive)
        self.up_blocks = nn.ModuleList()
        self.up_attention = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for level in reversed(range(len(widths))):
            width = widths[level]
            self.up_blocks.append(nn.ModuleList([
                _Residual1D(width * 2, width, condition_dim, dropout, adaptive),
                *[_Residual1D(width, width, condition_dim, dropout, adaptive)
                  for _ in range(residual_blocks - 1)],
            ]))
            self.up_attention.append(
                _TemporalAttention1D(width, attention_heads)
                if level in attention_levels else nn.Identity()
            )
            if level > 0:
                self.upsample.append(nn.ConvTranspose1d(width, widths[level - 1], 4, 2, 1))
        self.output_projection = nn.Sequential(
            nn.GroupNorm(_groups(widths[0]), widths[0]), nn.SiLU(),
            nn.Conv1d(widths[0], self.channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor,
                gaze: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        self._check_inputs(x, timesteps, gaze, subject_ids)
        condition = self.condition_encoder(timesteps, gaze, subject_ids)
        padding = (-self.time_samples) % self.pad_multiple
        h = self.input_projection(F.pad(x, (0, padding)))
        skips = []
        for level, blocks in enumerate(self.down_blocks):
            for block in blocks:
                h = block(h, condition)
            h = self.down_attention[level](h)
            skips.append(h)
            if level < len(self.downsample):
                h = self.downsample[level](h)
        h = self.mid2(self.mid_attention(self.mid1(h, condition)), condition)
        for level, blocks in enumerate(self.up_blocks):
            h = torch.cat((h, skips.pop()), dim=1)
            for block in blocks:
                h = block(h, condition)
            h = self.up_attention[level](h)
            if level < len(self.upsample):
                h = self.upsample[level](h)
        return self.output_projection(h)[..., :self.time_samples]


class _SpatialConditionBias(nn.Module):
    """Shared gaze-dependent edges plus bounded subject-by-gaze correction.

    Each branch contracts learned per-electrode Q/K bases with an R-dimensional
    gaze gate. The second gate is the elementwise product of separate gaze and
    identity gates. Its final tanh bounds every added logit by subject_bound;
    this is not a bound on generated amplitudes or a disentanglement guarantee.
    Biases are shared across temporal patches and blocks to limit pilot size.
    """

    def __init__(self, channels: int, heads: int, rank: int, num_subjects: int,
                 width: int, subject_bound: float) -> None:
        super().__init__()
        self.heads = heads
        self.rank = rank
        self.subject_bound = subject_bound
        self.shared_query = nn.Parameter(torch.empty(heads, channels, rank))
        self.shared_key = nn.Parameter(torch.empty(heads, channels, rank))
        self.subject_query = nn.Parameter(torch.empty(heads, channels, rank))
        self.subject_key = nn.Parameter(torch.empty(heads, channels, rank))
        for parameter in (self.shared_query, self.shared_key,
                          self.subject_query, self.subject_key):
            nn.init.normal_(parameter, std=rank ** -0.25)
        self.gaze_gate = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 2 * heads * rank),
        )
        self.subject_gate = nn.Embedding(num_subjects, heads * rank)
        nn.init.normal_(self.subject_gate.weight, std=0.02)

    def forward(self, gaze: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        gates = self.gaze_gate(gaze.to(dtype=self.gaze_gate[0].weight.dtype))
        shared_gate, interaction_gate = gates.reshape(-1, 2, self.heads, self.rank).unbind(1)
        identity_gate = self.subject_gate(subject_ids).reshape(-1, self.heads, self.rank)
        shared = torch.einsum(
            "hcr,bhr,hdr->bhcd", self.shared_query, shared_gate.tanh(), self.shared_key,
        ) / math.sqrt(self.rank)
        interaction = torch.einsum(
            "hcr,bhr,hdr->bhcd", self.subject_query,
            interaction_gate.tanh() * identity_gate.tanh(), self.subject_key,
        ) / math.sqrt(self.rank)
        return shared + self.subject_bound * interaction.tanh()


class _AxisAttention(nn.Module):
    """SDPA on one axis, folding independent groups into its batch dimension.

    Four-dimensional Q/K/V permit PyTorch's eligible optimized SDPA kernels.
    A supplied spatial mask can still affect backend choice; the pilot must
    measure that cost. No backend or measured memory bound is assumed here.
    """

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, tokens: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        # tokens [B, groups, positions, D]; q/k/v [B*groups, H, positions, Dh].
        batch, groups, positions, width = tokens.shape
        qkv = self.qkv(tokens).reshape(batch * groups, positions, 3, self.heads, self.head_width)
        query, key, value = (part.transpose(-3, -2) for part in qkv.unbind(dim=2))
        if bias is not None:
            # Materialize only per-patch C*C masks, never joint (C*P)*(C*P).
            bias = bias.to(dtype=query.dtype).unsqueeze(1).expand(
                batch, groups, self.heads, positions, positions,
            ).reshape(batch * groups, self.heads, positions, positions)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.output(attended.transpose(-3, -2).reshape(batch, groups, positions, width))


class _FactorizedBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.temporal_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.spatial_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.temporal_attention = _AxisAttention(width, heads, dropout)
        self.spatial_attention = _AxisAttention(width, heads, dropout)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * width, width), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor,
                spatial_bias: torch.Tensor) -> torch.Tensor:
        ts, tb, ss, sb, ms, mb = self.modulation(condition)[:, None, None, :].chunk(6, dim=-1)
        h = self.temporal_norm(x) * (1.0 + ts) + tb
        x = x + self.temporal_attention(h)
        h = self.spatial_norm(x) * (1.0 + ss) + sb
        x = x + self.spatial_attention(h.transpose(1, 2), spatial_bias).transpose(1, 2)
        return x + self.mlp(self.mlp_norm(x) * (1.0 + ms) + mb)


class ElectrodeFactorizedGenerator(_InputContract):
    """G3: compact electrode-preserving, condition-biased patch Transformer."""

    def __init__(self, num_subjects: int, *, channels: int = 128,
                 time_samples: int = 500, num_timesteps: int = 1000,
                 width: int = 128, depth: int = 4, heads: int = 4,
                 patch_size: int = 25, interaction_rank: int = 8,
                 subject_bias_bound: float = 0.5, dropout: float = 0.0,
                 use_geometry: bool = False,
                 electrode_coordinates: torch.Tensor | None = None) -> None:
        super().__init__(channels, time_samples, num_subjects, num_timesteps)
        width = _integer(width, "width", 4)
        depth = _integer(depth, "depth")
        heads = _integer(heads, "heads")
        self.patch_size = _integer(patch_size, "patch_size")
        interaction_rank = _integer(interaction_rank, "interaction_rank")
        subject_bias_bound = _real(subject_bias_bound, "subject_bias_bound")
        dropout = _real(dropout, "dropout")
        if dropout >= 1 or width % heads or width % 2:
            raise ValueError("G3 requires dropout < 1, even width, and width divisible by heads")
        if self.time_samples % self.patch_size:
            raise ValueError("G3 patch_size must divide time_samples; no partial patches")
        if not isinstance(use_geometry, bool):
            raise TypeError("use_geometry must be boolean")
        if use_geometry != (electrode_coordinates is not None):
            raise ValueError("Geometry requires use_geometry=True and explicit electrode_coordinates together")
        self.model_name = "g3"
        self.use_geometry = use_geometry
        self.patch_count = self.time_samples // self.patch_size
        self.patch_embedding = nn.Linear(self.patch_size, width)
        self.electrode_embedding = nn.Parameter(torch.empty(1, self.channels, 1, width))
        self.temporal_embedding = nn.Parameter(torch.empty(1, 1, self.patch_count, width))
        nn.init.normal_(self.electrode_embedding, std=0.02)
        nn.init.normal_(self.temporal_embedding, std=0.02)
        self.condition_encoder = _ConditionEncoder(self.num_subjects, width, width, width)
        self.spatial_condition = _SpatialConditionBias(
            self.channels, heads, interaction_rank, self.num_subjects, width, subject_bias_bound,
        )
        if use_geometry:
            if not isinstance(electrode_coordinates, torch.Tensor) or not electrode_coordinates.is_floating_point():
                raise TypeError("electrode_coordinates must be an explicitly supplied floating-point tensor")
            coordinates = electrode_coordinates.detach().to(device="cpu", dtype=torch.float32).clone()
            if coordinates.shape != (self.channels, 3) or not bool(torch.isfinite(coordinates).all()):
                raise ValueError(f"electrode_coordinates must be finite [{self.channels}, 3]")
            if self.channels < 2:
                raise ValueError("Geometry requires at least two electrode locations")
            # Nominal template coordinates are not participant digitization.
            # Remove translation/units with one median inter-electrode distance;
            # no template, physical unit or channel map is inferred here.
            centered = coordinates - coordinates.mean(dim=0, keepdim=True)
            pairwise = torch.cdist(centered, centered)
            off_diagonal = ~torch.eye(self.channels, dtype=torch.bool)
            separations = pairwise[off_diagonal]
            if not bool(torch.isfinite(separations).all()) or bool((separations <= 0).any()):
                raise ValueError("electrode_coordinates must contain distinct channel locations")
            distance_scale = separations.median()
            distances = (pairwise / distance_scale).square()
            self.register_buffer("electrode_coordinates", coordinates)
            self.register_buffer("geometry_distance_scale", distance_scale)
            self.register_buffer("geometry_distances", distances)
            self.geometry_strength = nn.Parameter(torch.zeros(heads))
        else:
            self.register_buffer("electrode_coordinates", None)
            self.register_buffer("geometry_distance_scale", None)
            self.register_buffer("geometry_distances", None)
            self.register_parameter("geometry_strength", None)
        self.blocks = nn.ModuleList([_FactorizedBlock(width, heads, dropout) for _ in range(depth)])
        self.output_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, self.patch_size)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor,
                gaze: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        self._check_inputs(x, timesteps, gaze, subject_ids)
        tokens = x.reshape(x.shape[0], self.channels, self.patch_count, self.patch_size)
        tokens = self.patch_embedding(tokens)
        tokens = tokens + self.electrode_embedding.to(dtype=tokens.dtype) + self.temporal_embedding.to(dtype=tokens.dtype)
        condition = self.condition_encoder(timesteps, gaze, subject_ids)
        bias = self.spatial_condition(gaze, subject_ids)
        if self.use_geometry:
            bias = bias - F.softplus(self.geometry_strength)[None, :, None, None] * self.geometry_distances
        for block in self.blocks:
            tokens = block(tokens, condition, bias)
        return self.output_projection(self.output_norm(tokens)).reshape(
            x.shape[0], self.channels, self.time_samples,
        )


def build_generator(model_name: str, num_subjects: int,
                    config: Mapping[str, object] | None = None, *,
                    electrode_coordinates: torch.Tensor | None = None) -> nn.Module:
    """Build one unfitted pilot model; no file access, optimization or sampling.

    ``config`` contains the selected constructor's keyword arguments (excluding
    num_subjects, adaptive and electrode_coordinates). Unknown keys raise rather
    than silently changing the experimental setup. Names are g1/g2/g3 ignoring
    case. Supply G3 geometry separately as a tensor with verified channel order.
    """
    if not isinstance(model_name, str) or model_name.lower() not in MODEL_NAMES:
        raise ValueError(f"model_name must be one of {MODEL_NAMES}")
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    name = model_name.lower()
    options = dict(config or {})
    common = {"channels", "time_samples", "num_timesteps", "dropout"}
    allowed = common | (
        {"width", "depth", "heads", "patch_size", "interaction_rank",
         "subject_bias_bound", "use_geometry"}
        if name == "g3" else
        {"widths", "condition_dim", "subject_embedding_dim", "residual_blocks",
         "attention_levels", "attention_heads"}
    )
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} configuration keys: {sorted(unknown)}")
    if name == "g3":
        return ElectrodeFactorizedGenerator(
            num_subjects, electrode_coordinates=electrode_coordinates, **options,
        )
    if electrode_coordinates is not None:
        raise ValueError("G1/G2 do not accept electrode coordinates")
    return ConditionalUNet1D(num_subjects, adaptive=name == "g2", **options)
