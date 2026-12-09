"""Part B architectures; construction and execution are user-controlled.

Inputs are floating tensors [batch, channels, time]. They must already be in
the preprocessing space used to fit the supplied training-only projection.
This module does not filter, scale, center targets, or fit that projection.
Every model returns ``xy`` in original screen pixels; ``gain_gaussian`` also
returns diagonal ``log_variance`` in log(pixel squared).

``spatial_filter_cnn`` follows the layout in Tables 1--2 of Fuhl et al.,
"One step closer to EEG based eye tracking":
https://arxiv.org/html/2303.06039v1
It is a documented adaptation, not an exact reproduction of author software:
128 retained EEG channels replace 129; the dense input depends on configured
time_samples; temporal convolutions use same padding; width-changing skips
use learned 1x1 projections. The paper does not specify that skip mapping or
all BatchNorm settings. Here PyTorch BatchNorm uses eps=1e-5 and momentum=0.1.
All convolution biases are enabled. No original code was copied. Training
policy, preprocessing, and the subject-disjoint split are defined elsewhere.

The other variants are new compact experimental controls, not Fuhl models.
Their names describe an operational projection: neither the ocular proxies
nor the residual are claimed to be pure physiological sources. The gain-field
fusion is computationally motivated by eye-position-dependent multiplicative
responses reported by Andersen, Essick and Siegel (1985):
https://pubmed.ncbi.nlm.nih.gov/4048942/
It does not establish a mapping from these scalp features to cortical areas.

No execution or empirical validation is implied by this implementation.
"""

from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import nn


model_names = (
    "spatial_filter_cnn",
    "ocular_only",
    "residual_only",
    "concat",
    "gain_field",
    "gain_gaussian",
)
MODEL_NAMES = model_names

# Diagonal variance of each pixel-coordinate error, not radial uncertainty.
# Initial sigma=200 px; clamping limits sigma to [1, 1000] px.
INITIAL_LOG_VARIANCE = math.log(200.0 ** 2)
MIN_LOG_VARIANCE = math.log(1.0 ** 2)
MAX_LOG_VARIANCE = math.log(1000.0 ** 2)


def _positive_integer(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


class _InputContract(nn.Module):
    def __init__(self, channels: int, time_samples: int) -> None:
        super().__init__()
        self.channels = channels
        self.time_samples = time_samples

    def _check_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError("EEG input must be a torch.Tensor")
        if x.ndim != 3 or tuple(x.shape[1:]) != (
            self.channels, self.time_samples
        ):
            raise ValueError(
                "Expected EEG [batch, channels, time] with trailing shape "
                f"({self.channels}, {self.time_samples}), got {tuple(x.shape)}"
            )
        if x.shape[0] < 1:
            raise ValueError("EEG batch must contain at least one sample")
        if not x.is_floating_point():
            raise TypeError("EEG input must have a floating-point dtype")


class _SpatialResidualBlock(nn.Module):
    """Table 1 layout with an explicit, adapted width-changing shortcut."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=9, padding=4),
            nn.BatchNorm1d(out_channels, eps=1e-5, momentum=0.1),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=1),
            nn.BatchNorm1d(out_channels, eps=1e-5, momentum=0.1),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nn.ReLU()
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.activation(self.main(x) + self.shortcut(x)))


class SpatialFilterCNN(_InputContract):
    """Fuhl Table 2 structure adapted to the configured channel/time counts.

    Conv(C -> 16, k=1), BN, ReLU; residual widths 32 and 64; flatten,
    Linear(64 * floor(T/4), 256), ReLU, Linear(256, 2). Each residual block
    halves time using floor-mode average pooling. Build a new instance when
    changing T; a checkpoint is tied to its configured input shape.
    """

    def __init__(self, channels: int, time_samples: int) -> None:
        super().__init__(channels, time_samples)
        self.model_name = "spatial_filter_cnn"
        self.spatial = nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=1),
            nn.BatchNorm1d(16, eps=1e-5, momentum=0.1),
            nn.ReLU(),
        )
        self.temporal = nn.Sequential(
            _SpatialResidualBlock(16, 32),
            _SpatialResidualBlock(32, 64),
        )
        self.readout = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(64 * (time_samples // 4), 256),
            nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self._check_input(x)
        return {"xy": self.readout(self.temporal(self.spatial(x)))}


def _projection_tensor(value: object, name: str) -> torch.Tensor:
    """Clone fitted values into non-trainable, checkpointed CPU buffers."""
    try:
        tensor = torch.as_tensor(value).detach().to(
            device="cpu", dtype=torch.float32
        ).clone()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid projection field {name!r}") from exc
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Projection field {name!r} contains NaN or infinity")
    return tensor.contiguous()


class _FixedOcularProjection(nn.Module):
    """Apply, never fit, a training-derived linear ocular proxy projection.

    p = W @ x; centered_p = p - proxy_mean
    ocular_estimate = coefficients @ centered_p + eeg_mean
    residual = x - ocular_estimate

    The ocular encoder uses centered_p directly, avoiding a redundant
    reconstruction of K proxies into C channels. The residual encoder uses
    residual. Means are vectors in the same transformed space as x.
    """

    def __init__(self, projection: dict, channels: int) -> None:
        super().__init__()
        required = ("proxy_matrix", "eeg_mean", "proxy_mean", "coefficients")
        missing = [name for name in required if name not in projection]
        if missing:
            raise ValueError(f"Projection is missing fields: {missing}")
        values = {
            name: _projection_tensor(projection[name], name) for name in required
        }
        matrix = values["proxy_matrix"]
        if matrix.ndim != 2 or matrix.shape[1] != channels:
            raise ValueError(f"proxy_matrix must have shape [K, {channels}]")
        self.proxy_count = int(matrix.shape[0])
        if not 1 <= self.proxy_count <= channels:
            raise ValueError("Projection must contain between 1 and C proxies")
        expected = {
            "eeg_mean": (channels,),
            "proxy_mean": (self.proxy_count,),
            "coefficients": (channels, self.proxy_count),
        }
        for name, shape in expected.items():
            if tuple(values[name].shape) != shape:
                raise ValueError(f"{name} must have shape {shape}")
        for name, tensor in values.items():
            self.register_buffer(name, tensor)

    def centered_proxies(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("kc,bct->bkt", self.proxy_matrix, x) - (
            self.proxy_mean[None, :, None]
        )

    def residual(
        self, x: torch.Tensor, centered_proxies: torch.Tensor
    ) -> torch.Tensor:
        estimate = torch.einsum(
            "ck,bkt->bct", self.coefficients, centered_proxies
        ) + self.eeg_mean[None, :, None]
        return x - estimate


class _SeparableTemporalBlock(nn.Module):
    def __init__(self, width: int, kernel: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(
                width, width, kernel_size=kernel, padding=kernel // 2,
                stride=2, groups=width, bias=False,
            ),
            nn.Conv1d(width, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width, eps=1e-5, momentum=0.1),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _TinyTemporalEncoder(nn.Module):
    """Fixed-width encoder; no input-wise normalization or feature fitting."""

    def __init__(self, input_channels: int, embedding_dim: int = 64) -> None:
        super().__init__()
        width = 32
        self.layers = nn.Sequential(
            nn.Conv1d(input_channels, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width, eps=1e-5, momentum=0.1),
            nn.ELU(),
            _SeparableTemporalBlock(width, 31),
            _SeparableTemporalBlock(width, 15),
            _SeparableTemporalBlock(width, 7),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(start_dim=1),
            nn.Linear(width * 4, embedding_dim),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ProjectedGazeModel(_InputContract):
    """Small ablations with separate fixed projection and learned encoders.

    Single-branch variants construct and execute only the requested encoder.
    Both fusion controls predict ocular coarse XY plus a learned correction.
    The concat and gain_field encoders/readout sizes are identical; at an
    embedding size of 64, the gain fusion has only 128 more parameters than
    concat. Actual full-model counts must be reported by manual preflight.
    Gaussian uncertainty adds its own 64 -> 2 head and is a separate ablation.
    """

    def __init__(
        self, model_name: str, channels: int, time_samples: int, projection: dict
    ) -> None:
        super().__init__(channels, time_samples)
        self.model_name = model_name
        self.projection = _FixedOcularProjection(projection, channels)
        embedding = 64
        self.ocular_encoder = (
            None if model_name == "residual_only"
            else _TinyTemporalEncoder(self.projection.proxy_count, embedding)
        )
        self.residual_encoder = (
            None if model_name == "ocular_only"
            else _TinyTemporalEncoder(channels, embedding)
        )
        if model_name in ("ocular_only", "residual_only"):
            self.single_head = nn.Linear(embedding, 2)
            return

        self.coarse_head = nn.Linear(embedding, 2)
        self.delta_head = nn.Linear(embedding, 2)
        if model_name == "concat":
            self.fusion = nn.Sequential(
                nn.Linear(2 * embedding, 2 * embedding),
                nn.ELU(),
                nn.Linear(2 * embedding, embedding),
                nn.ELU(),
            )
        else:
            self.film = nn.Linear(embedding, 2 * embedding)
            # Start with identity modulation; learn gain and additive offset.
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            self.fusion = nn.Sequential(
                nn.Linear(embedding, 2 * embedding),
                nn.ELU(),
                nn.Linear(2 * embedding, embedding),
                nn.ELU(),
            )
        if model_name == "gain_gaussian":
            self.variance_head = nn.Linear(embedding, 2)
            nn.init.zeros_(self.variance_head.weight)
            nn.init.constant_(self.variance_head.bias, INITIAL_LOG_VARIANCE)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self._check_input(x)
        proxies = self.projection.centered_proxies(x)
        if self.model_name == "ocular_only":
            # The unused residual and residual encoder are not evaluated.
            return {"xy": self.single_head(self.ocular_encoder(proxies))}

        residual = self.projection.residual(x, proxies)
        residual_features = self.residual_encoder(residual)
        if self.model_name == "residual_only":
            return {"xy": self.single_head(residual_features)}

        ocular_features = self.ocular_encoder(proxies)
        if self.model_name == "concat":
            fused = self.fusion(torch.cat(
                (ocular_features, residual_features), dim=1
            ))
        else:
            gain, offset = self.film(ocular_features).chunk(2, dim=1)
            # A bounded multiplicative change around identity, plus a learned
            # additive context; this is not a physiological source model.
            modulated = residual_features * (1.0 + 0.5 * torch.tanh(gain))
            fused = self.fusion(modulated + offset)

        output = {
            "xy": self.coarse_head(ocular_features) + self.delta_head(fused)
        }
        if self.model_name == "gain_gaussian":
            output["log_variance"] = self.variance_head(fused).clamp(
                min=MIN_LOG_VARIANCE, max=MAX_LOG_VARIANCE
            )
        return output


def build_model(
    model_name: str, *, channels: int = 128, time_samples: int = 500,
    projection: dict | None = None,
) -> nn.Module:
    """Construct one architecture without reading data or starting training.

    ``projection`` is required for every variant except spatial_filter_cnn.
    Its four tensors/arrays must be fitted from permitted training data after
    the same transformations applied to model input. Provenance/split checks
    belong to the data layer and runner, not to a numeric projection dict.

    ``time_samples`` is a construction-time setting (for example 500 or 250),
    not permission to load a checkpoint with a different preprocessing mode.
    Returned weights/buffers initially reside on CPU; the runner owns device,
    random seed, dtype, optimizer, loss, and checkpoint policy.
    """
    if model_name not in model_names:
        raise ValueError(f"Unknown Part B model {model_name!r}; choose {model_names}")
    channels = _positive_integer(channels, "channels")
    time_samples = _positive_integer(time_samples, "time_samples", minimum=32)
    if model_name == "spatial_filter_cnn":
        if projection is not None:
            raise ValueError("spatial_filter_cnn does not consume a projection")
        return SpatialFilterCNN(channels, time_samples)
    if not isinstance(projection, dict):
        raise ValueError(f"{model_name} requires a fitted projection dictionary")
    return ProjectedGazeModel(model_name, channels, time_samples, projection)
