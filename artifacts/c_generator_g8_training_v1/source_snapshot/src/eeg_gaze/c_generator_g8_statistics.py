"""G8 statistics hierarchy: joint conditional prior, then a statistics-aware G6.

Feature extraction consumes the same frozen TRAIN-normalized EEG as G6, not
raw microvolts. The runner must fit feature mean/scale using only the exact
authorized TRAIN rows, and pass standardized features to both stages. Nothing
in this module fits a reference, reads EEG/checkpoints, or starts optimization.

Stage one maximizes a joint conditional density of real standardized statistics.
Stage two conditions ordinary waveform flow matching on *that same target's*
real statistics. Pairing an independently drawn prior statistic with a real EEG
target is not a valid paired training objective and is deliberately not offered.
At inference the prior is sampled once per trajectory. Its imperfect fit creates
a train/inference statistics mismatch; real-statistic training does not prove
that sampled statistics are on support or that generated EEG realizes them.

All G6 state-dict keys remain unchanged; new waveform parameters start with
``g8_`` and zero gates initially preserve a loaded G6 field exactly. Loading and
verifying the epoch-30 source is the external runner's responsibility. The base
G6 implementation and its checkpoints are never modified here.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .c_generator_g5_model import flow_sample
from .c_generator_g5_response import BANDS, fixed_features
from .c_generator_g6_model import MultiTokenGazeFlowGenerator, _CrossAttention


STATISTICS_VERSION = "g8_log_rms_bandpower_projected_covariance_v1"


def _positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def statistics_feature_spec(channels=128, sample_rate=500, geometry=True):
    """Serializable, fixed feature contract; normalization belongs to the runner.

    The ten covariance entries are the upper triangle of a four-mode projected
    covariance, not ten eigenvalues or all pairwise channel correlations.
    Geometry is constant plus centered XYZ; without geometry the mathematical
    DCT basis is for synthetic tests only, matching the existing G6 features.
    """
    _positive_int(channels, "channels", 4)
    if isinstance(sample_rate, bool) or not math.isfinite(sample_rate) or sample_rate < 100:
        raise ValueError("sample_rate must be finite and >= 100 Hz")
    if type(geometry) is not bool:
        raise TypeError("geometry must be a Boolean")
    return {
        "version": STATISTICS_VERSION,
        "channels": channels,
        "sample_rate": float(sample_rate),
        "feature_count": 6 * channels + 10,
        "feature_order": ["channel_log_rms", "band_then_channel_log_power",
                          "asinh_spatial_projected_covariance_upper_triangle"],
        "bands_hz": [list(band) for band in BANDS],
        "power_floor": 1e-8,
        "spatial_basis": "constant_and_centered_xyz" if geometry else "test_only_dct_basis",
        "input_units": "frozen_global_per_channel_training_standardization",
        "feature_normalization": "subtract TRAIN mean, divide TRAIN population std with runner-bound floor",
        "joint_density": "conditional affine coupling, no PCA or independent per-feature sampling",
    }


def statistical_features(eeg: torch.Tensor, geometry=None, sample_rate=500) -> torch.Tensor:
    """Differentiable FP32 [B,C,T] -> [B,6*C+10] compact fixed statistics.

    Log RMS retains amplitude; band power uses the full, demeaned, Hann-windowed
    signal. These summaries do not retain waveform phase or signed means and
    must not replace the raw waveform path. The covariance transform is asinh.
    This function never centers/scales features across a batch or fits anything.
    """
    if isinstance(sample_rate, bool) or not math.isfinite(sample_rate):
        raise ValueError("sample_rate must be finite")
    base = fixed_features(eeg, geometry=geometry, sample_rate=sample_rate)
    channels = eeg.shape[1]
    log_rms = base[:, channels:2 * channels].log()
    return torch.cat((log_rms, base[:, 2 * channels:]), dim=1)


class _PriorConditions(nn.Module):
    """Continuous two-axis gaze Fourier features and a learned TRAIN subject ID."""

    def __init__(self, num_subjects, width):
        super().__init__()
        self.register_buffer("frequencies", math.pi * torch.tensor([1., 2., 4., 8.]))
        self.gaze = nn.Sequential(nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width))
        self.subject = nn.Embedding(num_subjects, width)
        self.fuse = nn.Sequential(nn.SiLU(), nn.Linear(width, width))

    def forward(self, gaze, subjects):
        angles = gaze.float()[:, :, None] * self.frequencies[None, None, :]
        features = torch.cat((gaze.float(), angles.sin().flatten(1), angles.cos().flatten(1)), 1)
        return self.fuse(self.gaze(features) + self.subject(subjects))


class _AffineCoupling(nn.Module):
    """Data->base affine transform with a known exact triangular log Jacobian."""

    def __init__(self, dimension, condition_width, hidden, parity, log_scale_bound):
        super().__init__()
        mask = ((torch.arange(dimension) + parity) % 2 == 0).float()
        self.register_buffer("mask", mask)
        self.log_scale_bound = log_scale_bound
        self.network = nn.Sequential(
            nn.Linear(dimension + condition_width, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2 * dimension))
        # Identity initialization gives a stable density; these are fresh
        # parameters, not weights borrowed from the waveform generator.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def _parameters_for(self, value, condition):
        shift, raw_scale = self.network(torch.cat((value * self.mask, condition), -1)).chunk(2, -1)
        active = 1. - self.mask
        return shift * active, self.log_scale_bound * raw_scale.tanh() * active

    def forward(self, value, condition):
        shift, log_scale = self._parameters_for(value, condition)
        return (value - shift) * (-log_scale).exp(), -log_scale.sum(-1)

    def inverse(self, value, condition):
        # Masked coordinates are unchanged, so the same network parameters
        # are recovered without an iterative inverse or mutable cached state.
        shift, log_scale = self._parameters_for(value, condition)
        return value * log_scale.exp() + shift


class ConditionalStatisticsPrior(nn.Module):
    """Full-dimensional conditional RealNVP density on TRAIN-standardized stats.

    Alternating masks mix both feature partitions. Independent normal base noise
    is transformed jointly; there is no per-feature marginal resampling, PCA,
    clipping, covariance PSD projection, or claim of guaranteed physical support.
    Loss/Jacobian arithmetic intentionally stays FP32 under an outer AMP scope.
    """

    def __init__(self, num_subjects, feature_dim, *, layers=4, hidden=128,
                 condition_width=64, log_scale_bound=1.5):
        super().__init__()
        self.num_subjects = _positive_int(num_subjects, "num_subjects")
        self.feature_dim = _positive_int(feature_dim, "feature_dim", 2)
        layers = _positive_int(layers, "layers", 2)
        hidden = _positive_int(hidden, "hidden", 4)
        condition_width = _positive_int(condition_width, "condition_width", 4)
        if (isinstance(log_scale_bound, bool) or not math.isfinite(log_scale_bound)
                or not 0 < log_scale_bound <= 3):
            raise ValueError("log_scale_bound must be finite in (0, 3]")
        self.g8_prior_conditions = _PriorConditions(num_subjects, condition_width)
        self.g8_couplings = nn.ModuleList([
            _AffineCoupling(feature_dim, condition_width, hidden, i % 2, float(log_scale_bound))
            for i in range(layers)])

    def _validate(self, gaze, subject_ids, statistics=None):
        if (not isinstance(gaze, torch.Tensor) or gaze.ndim != 2 or gaze.shape[1] != 2
                or gaze.shape[0] < 1 or not gaze.is_floating_point()):
            raise ValueError("gaze must be nonempty floating-point [B,2]")
        if (not isinstance(subject_ids, torch.Tensor) or subject_ids.shape != (len(gaze),)
                or subject_ids.dtype != torch.long or subject_ids.device != gaze.device):
            raise ValueError("subject_ids must be same-device torch.long [B]")
        parameter = next(self.parameters())
        if parameter.device != gaze.device or parameter.dtype != torch.float32:
            raise ValueError("Statistics prior requires same-device FP32 master parameters")
        if statistics is not None:
            if (not isinstance(statistics, torch.Tensor) or not statistics.is_floating_point()
                    or statistics.shape != (len(gaze), self.feature_dim)
                    or statistics.device != gaze.device):
                raise ValueError("statistics must be same-device floating-point [B,feature_dim]")
        if gaze.device.type == "cpu":
            if not torch.isfinite(gaze).all():
                raise ValueError("gaze must be finite")
            if torch.any(subject_ids < 0) or torch.any(subject_ids >= self.num_subjects):
                raise ValueError("subject_ids outside the TRAIN subject mapping")
            if statistics is not None and not torch.isfinite(statistics).all():
                raise ValueError("statistics must be finite")

    def to_base(self, statistics, gaze, subject_ids):
        """Return (base_noise [B,F], log|d base / d statistics| [B])."""
        self._validate(gaze, subject_ids, statistics)
        with torch.autocast(device_type=gaze.device.type, enabled=False):
            condition = self.g8_prior_conditions(gaze, subject_ids)
            value = statistics.float()
            log_det = value.new_zeros(len(value))
            for layer in self.g8_couplings:
                value, contribution = layer(value, condition)
                log_det = log_det + contribution
        return value, log_det

    def from_base(self, base_noise, gaze, subject_ids):
        """Invert an explicit base draw; useful for deterministic replay/audits."""
        self._validate(gaze, subject_ids, base_noise)
        with torch.autocast(device_type=gaze.device.type, enabled=False):
            condition = self.g8_prior_conditions(gaze, subject_ids)
            value = base_noise.float()
            for layer in reversed(self.g8_couplings):
                value = layer.inverse(value, condition)
        return value

    def log_prob(self, statistics, gaze, subject_ids):
        base, log_det = self.to_base(statistics, gaze, subject_ids)
        return -.5 * (base.square() + math.log(2. * math.pi)).sum(-1) + log_det

    def nll(self, statistics, gaze, subject_ids):
        """Mean joint negative log likelihood, not a per-feature mean."""
        return -self.log_prob(statistics, gaze, subject_ids).mean()

    def forward(self, statistics, gaze, subject_ids):
        return self.log_prob(statistics, gaze, subject_ids)

    @torch.no_grad()
    def sample(self, gaze, subject_ids, *, generator):
        """One joint draw per row from the caller-owned reproducible RNG."""
        self._validate(gaze, subject_ids)
        if not isinstance(generator, torch.Generator):
            raise TypeError("An explicit torch.Generator is required")
        base = torch.randn((len(gaze), self.feature_dim), device=gaze.device,
                           dtype=torch.float32, generator=generator)
        result = self.from_base(base, gaze, subject_ids)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Statistics prior produced nonfinite statistics")
        return result


def build_statistics_prior(num_subjects, feature_dim, config: Mapping | None = None):
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    options = dict(config or {})
    allowed = {"layers", "hidden", "condition_width", "log_scale_bound"}
    if set(options) - allowed:
        raise ValueError(f"Unknown statistics-prior settings: {sorted(set(options) - allowed)}")
    return ConditionalStatisticsPrior(num_subjects, feature_dim, **options)


class _StatisticsAdapter(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = _CrossAttention(width, width, heads)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, tokens, statistics_tokens):
        batch, channels, patches, width = tokens.shape
        residual = self.attention(self.norm(tokens).reshape(batch, channels * patches, width),
                                  statistics_tokens).reshape_as(tokens)
        return tokens + self.gate.tanh() * residual


class StatisticsConditionedG6(MultiTokenGazeFlowGenerator):
    """G6 plus fresh zero-gated statistical-token cross-attention per block."""

    model_name = "g8_statistics"

    def __init__(self, num_subjects, *, statistics_dim=None, statistics_tokens=4, **kwargs):
        super().__init__(num_subjects, **kwargs)
        self.statistics_dim = _positive_int(
            6 * self.channels + 10 if statistics_dim is None else statistics_dim,
            "statistics_dim", 2)
        self.statistics_tokens = _positive_int(statistics_tokens, "statistics_tokens", 2)
        self.g8_statistics_encoder = nn.Sequential(
            nn.Linear(self.statistics_dim, self.width), nn.SiLU(),
            nn.Linear(self.width, self.statistics_tokens * self.width))
        self.g8_statistics_slots = nn.Parameter(
            torch.randn(1, self.statistics_tokens, self.width) * .02)
        self.g8_statistics_adapters = nn.ModuleList([
            _StatisticsAdapter(self.width, kwargs.get("heads", 6)) for _ in range(self.depth)])

    def _validate_statistics(self, statistics, batch, device):
        if (not isinstance(statistics, torch.Tensor) or not statistics.is_floating_point()
                or statistics.shape != (batch, self.statistics_dim) or statistics.device != device):
            raise ValueError("statistics must be same-device floating-point [B,statistics_dim]")
        if device.type == "cpu" and not torch.isfinite(statistics).all():
            raise ValueError("statistics must be finite")

    def forward(self, x, t, gaze, subject_ids, *, statistics):
        self._validate(x, t, gaze, subject_ids)
        self._validate_statistics(statistics, len(x), x.device)
        patches = x.reshape(len(x), self.channels, self.patch_count, self.patch_size)
        tokens = self.patch_embedding(patches)
        tokens = tokens + self.electrode_embedding.to(tokens.dtype) + self.temporal_embedding.to(tokens.dtype)
        context, global_gaze, gaze_tokens = self.condition_encoder(t, gaze, subject_ids)
        bands = self.band_stem(x, self.electrode_embedding, context)
        bias = self.spatial_condition(gaze, subject_ids)
        if self.use_geometry:
            bias = bias - F.softplus(self.geometry_strength)[None, :, None, None] * self.geometry_distances
        statistics_tokens = self.g8_statistics_encoder(statistics.to(
            dtype=self.g8_statistics_encoder[0].weight.dtype)).reshape(
                len(x), self.statistics_tokens, self.width)
        statistics_tokens = statistics_tokens + self.g8_statistics_slots.to(statistics_tokens.dtype)
        for block, adapter in zip(self.blocks, self.g8_statistics_adapters):
            args = (tokens, context, global_gaze, bias, gaze_tokens, bands)
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, *args, use_reentrant=False, preserve_rng_state=True)
                tokens = checkpoint(adapter, tokens, statistics_tokens, use_reentrant=False,
                                    preserve_rng_state=True)
            else:
                tokens = adapter(block(*args), statistics_tokens)
        return self._decode(tokens, x)

    def bind_statistics(self, statistics):
        return BoundStatisticsFlow(self, statistics)


def build_statistics_g8(num_subjects, config: Mapping | None = None, *, electrode_coordinates=None):
    """Construct only. External strict G6 transfer verifies source identity/epoch."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    options = dict(config or {})
    allowed = {"channels", "time_samples", "width", "heads", "depth", "patch_size",
               "interaction_rank", "subject_bias_bound", "dropout", "use_geometry",
               "activation_checkpointing", "gaze_tokens", "band_width", "band_heads",
               "band_every", "sample_rate", "statistics_dim", "statistics_tokens"}
    if set(options) - allowed:
        raise ValueError(f"Unknown G8 statistics settings: {sorted(set(options) - allowed)}")
    return StatisticsConditionedG6(num_subjects, electrode_coordinates=electrode_coordinates, **options)


class BoundStatisticsFlow(nn.Module):
    """Explicit trajectory-local snapshot compatible with G6's four-input APIs.

    No sampling happens in ``forward``. Separate wrappers can be interleaved
    without mutating per-batch state in their shared base model. Statistics are
    detached/cloned because they are a fixed external trajectory condition;
    gradients through the waveform model remain available for auxiliary rollout.
    """

    def __init__(self, model: StatisticsConditionedG6, statistics: torch.Tensor):
        super().__init__()
        if not isinstance(model, StatisticsConditionedG6):
            raise TypeError("model must be a StatisticsConditionedG6")
        if not isinstance(statistics, torch.Tensor) or statistics.ndim != 2:
            raise ValueError("statistics must be [B,statistics_dim]")
        model._validate_statistics(statistics, len(statistics), next(model.parameters()).device)
        if len(statistics) < 1:
            raise ValueError("statistics must contain a nonempty batch")
        self.model = model
        self.register_buffer("statistics", statistics.detach().clone(), persistent=False)
        self.training = model.training

    def forward(self, x, t, gaze, subject_ids):
        return self.model(x, t, gaze, subject_ids, statistics=self.statistics)


@torch.no_grad()
def sample_statistics_g8(model, prior, noise, gaze, subject_ids, *, generator, steps=100,
                         boundary: Callable[[], None] | None = None, return_statistics=False):
    """Draw statistics once, then integrate a fixed-condition waveform trajectory.

    Noise for the waveform is explicit and separate from the statistics draw.
    An optional returned statistics snapshot lets the caller save the exact
    trajectory condition for reproducibility or later condition-realization tests.
    """
    if type(return_statistics) is not bool:
        raise TypeError("return_statistics must be a Boolean")
    if not isinstance(model, StatisticsConditionedG6) or not isinstance(prior, ConditionalStatisticsPrior):
        raise TypeError("Expected StatisticsConditionedG6 and ConditionalStatisticsPrior")
    if model.statistics_dim != prior.feature_dim or model.num_subjects != prior.num_subjects:
        raise ValueError("Waveform and statistics prior dimensions/subject mapping must match")
    statistics = prior.sample(gaze, subject_ids, generator=generator)
    bound = BoundStatisticsFlow(model, statistics)
    waveform = flow_sample(bound, noise, gaze, subject_ids, steps=steps, boundary=boundary)
    return (waveform, statistics) if return_statistics else waveform
