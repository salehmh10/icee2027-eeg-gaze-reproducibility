"""Route 4: controlled spatial/temporal and amplitude-aware gaze models.

This is a new experimental family, not a reproduction or a demonstrated SOTA.
Inputs are [batch, E1..E128, time] EEG tensors; outputs are continuous [x, y]
in the original pixel coordinate system. No subject identity, measured EOG,
previous gaze, target quantization, or validation-fitted state is used here.

The full EEG trunk is retained in every variant. Ocular-site contrasts are
additional operational features; they are not source-separated EOG, and the
full trunk is not described as a cortical or residual source. Multiplicative
conditioning is a computational hypothesis, not evidence of cortical gain
fields. Construction never reads files, fits preprocessing, or starts training.

Controlled variants ``concat``, ``offset``, and ``gain`` have exactly the same
modules and parameter counts. The only difference is the location/operation
of the conditional modulation. With the same initialization seed they start
with the same function because their conditioner is initialized to zero.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn


VARIANTS = ("backbone", "amplitude", "concat", "offset", "gain", "population")
CONDITIONAL_VARIANTS = ("concat", "offset", "gain", "population")
OCULAR_SITE_NAMES = ("E8", "E14", "E17", "E21", "E25", "E125", "E126", "E127", "E128")


def _positive_integer(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _dropout_probability(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("dropout must be a finite number in [0, 1)")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError("dropout must be a finite number in [0, 1)")
    return value


def _rms_scale_tensor(value: list[float] | None, channels: int) -> torch.Tensor:
    """Bind the caller's fixed training-fitted channel scale; never estimate it."""
    if value is None:
        return torch.ones(channels, dtype=torch.float32)
    if not isinstance(value, (list, tuple)) or len(value) != channels:
        raise ValueError("rms_scale must have one positive training-fitted value per channel")
    if any(isinstance(v, bool) or not isinstance(v, Real)
           or not math.isfinite(float(v)) or float(v) <= 0 for v in value):
        raise ValueError("rms_scale must contain positive finite numbers")
    scale = torch.tensor(value, dtype=torch.float32)
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("rms_scale must remain positive and finite in float32")
    return scale


def _ocular_contrasts(channels: int, rms_scale: torch.Tensor) -> torch.Tensor:
    """Scale-compensated features from eight fixed orthonormal Helmert rows.

    E-labels must match the canonical E1..E128 order. Contrasts do not assign
    horizontal/vertical physiological axes and are never fitted to labels.
    For input x_raw / rms_scale, multiply raw contrasts by rms_scale and
    normalize each complete row. This retains zero-sum original-unit weights
    and shared-reference cancellation despite per-channel input scaling.
    The published site list motivates the selection, not a pure-EOG claim:
    https://doi.org/10.1371/journal.pone.0292330
    """
    if channels != 128:
        raise ValueError("Ocular contrasts require 128 channels ordered E1..E128")
    sites = [int(name[1:]) - 1 for name in OCULAR_SITE_NAMES]
    matrix = torch.zeros((8, channels), dtype=torch.float32)
    for row in range(8):
        size = row + 1
        denominator = math.sqrt(size * (size + 1))
        matrix[row, sites[:size]] = 1.0 / denominator
        matrix[row, sites[size]] = -size / denominator
    weighted = matrix.to(dtype=torch.float64) * rms_scale.to(dtype=torch.float64)[None, :]
    weighted = weighted / torch.linalg.vector_norm(weighted, dim=1, keepdim=True)
    return weighted.to(dtype=torch.float32)


class _MultiscaleResidualBlock(nn.Module):
    """Parallel signed temporal filters followed by learned channel mixing."""

    def __init__(self, width: int, kernels: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(width, width, kernel_size=kernel, padding=kernel // 2,
                      groups=width, bias=False)
            for kernel in kernels
        ])
        self.mix = nn.Sequential(
            nn.Conv1d(width * len(kernels), width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width),
            nn.Dropout(dropout),
        )
        self.activation = nn.GELU()
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.mix(torch.cat([branch(x) for branch in self.branches], dim=1))
        return self.pool(self.activation(x + mixed))


class _TemporalEncoder(nn.Module):
    """Learned spatial filters plus three multiscale temporal residual blocks.

    Eight ordered pooled bins retain coarse temporal position instead of a
    single global average. The embedding head size is independent of input
    sample count, making future sample-rate comparisons less confounded.
    BatchNorm is ordinary learned running-statistic normalization inside the
    network. It is not input-wise EEG standardization; raw amplitudes are
    explicitly available through the separate amplitude bypass when enabled.
    """

    def __init__(self, channels: int, width: int, embedding: int,
                 kernels: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[
            _MultiscaleResidualBlock(width, kernels, dropout) for _ in range(3)
        ])
        self.embedding = nn.Sequential(
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(start_dim=1),
            nn.Linear(8 * width, embedding),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(self.blocks(self.stem(x)))


class _DirectHead(nn.Module):
    def __init__(self, embedding: int, dropout: float) -> None:
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(embedding, embedding), nn.GELU(), nn.Dropout(dropout))
        self.xy = nn.Linear(embedding, 2)
        # Same initial XY=0 prediction for the direct and default residual
        # population heads; this prevents a hidden center-prior head advantage.
        nn.init.zeros_(self.xy.weight)
        nn.init.zeros_(self.xy.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.xy(self.hidden(features))


class _PopulationHead(nn.Module):
    """Training-derived fixed anchors and a continuous weighted readout.

    The caller must supply a 5x5 Cartesian grid fitted only from permitted
    training labels and bind that fit in run provenance. Anchors are buffers,
    not learned centroids, stimulus labels, or classes. Softmax weights are
    basis weights, not calibrated uncertainty. No labels are snapped to them.

    The default unbounded residual permits predictions outside the grid hull.
    Disabling that residual deliberately creates a bounded-readout ablation,
    with a different parameter count and initial output. It is not the default
    matched gain-versus-population comparison.
    """

    def __init__(self, embedding: int, dropout: float,
                 anchors: list[list[float]], residual: bool) -> None:
        super().__init__()
        if not isinstance(anchors, list) or len(anchors) != 25:
            raise ValueError("Population anchors must be a list of 25 [x, y] pixel pairs")
        converted = []
        for point in anchors:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Each population anchor must contain exactly x and y")
            if any(isinstance(value, bool) or not isinstance(value, Real)
                   or not math.isfinite(float(value)) for value in point):
                raise ValueError("Population anchor coordinates must be finite numbers")
            converted.append((float(point[0]), float(point[1])))
        xs, ys = {p[0] for p in converted}, {p[1] for p in converted}
        if len(xs) != 5 or len(ys) != 5 or set(converted) != {(x, y) for x in xs for y in ys}:
            raise ValueError("Population anchors must form a complete 5x5 Cartesian grid")
        anchor_tensor = torch.tensor(converted, dtype=torch.float32)
        if not bool(torch.isfinite(anchor_tensor).all()):
            raise ValueError("Population anchors overflow float32")
        self.register_buffer("anchors", anchor_tensor)
        self.hidden = nn.Sequential(nn.Linear(embedding, embedding), nn.GELU(), nn.Dropout(dropout))
        self.logits = nn.Linear(embedding, len(converted))
        self.residual = nn.Linear(embedding, 2) if residual else None
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        if self.residual is not None:
            nn.init.zeros_(self.residual.weight)
            with torch.no_grad():
                # Uniform anchors plus this intercept start at XY=0 up to
                # roundoff, as the direct head. The intercept is learned.
                self.residual.bias.copy_(-anchor_tensor.mean(dim=0))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.hidden(features)
        output = torch.softmax(self.logits(hidden), dim=-1) @ self.anchors
        if self.residual is not None:
            output = output + self.residual(hidden)
        return output


class Route4GazeModel(nn.Module):
    """One registered Route 4 variant; no preprocessing or data access here."""

    def __init__(self, *, variant: str, channels: int, samples: int, width: int,
                 embedding: int, kernels: tuple[int, ...], dropout: float,
                 anchors: list[list[float]] | None, population_residual: bool,
                 rms_scale: list[float] | None) -> None:
        super().__init__()
        self.variant = variant
        self.model_name = f"research_route4_{variant}"
        self.channels, self.samples = channels, samples
        self.register_buffer("rms_scale", _rms_scale_tensor(rms_scale, channels))
        self.eeg_encoder = _TemporalEncoder(channels, width, embedding, kernels, dropout)
        self.amplitude_encoder = None
        self.base_merge = None
        self.proxy_encoder = None
        self.conditioner = None
        self.fusion = None

        if variant != "backbone":
            self.amplitude_encoder = nn.Sequential(
                nn.Linear(2 * channels, embedding), nn.GELU(),
                nn.Linear(embedding, embedding), nn.GELU(),
            )
            self.base_merge = nn.Sequential(nn.Linear(2 * embedding, embedding), nn.GELU())

        if variant in CONDITIONAL_VARIANTS:
            self.register_buffer("proxy_matrix", _ocular_contrasts(channels, self.rms_scale))
            self.proxy_encoder = _TemporalEncoder(8, width, embedding, kernels, dropout)
            self.conditioner = nn.Linear(embedding, 2 * embedding)
            self.fusion = nn.Sequential(
                nn.Linear(2 * embedding, 2 * embedding), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(2 * embedding, embedding), nn.GELU(),
            )
            nn.init.zeros_(self.conditioner.weight)
            nn.init.zeros_(self.conditioner.bias)

        self.head = (
            _PopulationHead(embedding, dropout, anchors, population_residual)
            if variant == "population" else _DirectHead(embedding, dropout)
        )
        self.trainable_parameter_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.design_metadata = {
            "family": "research_route4_v1", "variant": variant,
            "channels": channels, "samples": samples, "width": width,
            "embedding_dim": embedding, "kernels": list(kernels), "dropout": dropout,
            "output_units": "original screen pixels", "uses_subject_identity": False,
            "rms_scale": self.rms_scale.tolist(),
            "proxy_scale_compensated": variant in CONDITIONAL_VARIANTS,
            "trainable_parameter_count": self.trainable_parameter_count,
            "parameter_count_by_component": {
                name: sum(p.numel() for p in child.parameters() if p.requires_grad)
                for name, child in self.named_children()
            },
            "population_residual": population_residual if variant == "population" else None,
            "anchors_fit_scope": "caller must prove training-only fit" if variant == "population" else None,
            "proxy_interpretation": "fixed EEG contrasts, not isolated physiological sources",
            "validation_status": "implementation prepared; no empirical claim",
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or x.ndim != 3:
            raise ValueError("Route 4 input must be a tensor [batch, channels, samples]")
        if x.shape[0] < 1 or tuple(x.shape[1:]) != (self.channels, self.samples):
            raise ValueError(f"Expected nonempty input [batch, {self.channels}, {self.samples}]")
        if not x.is_floating_point():
            raise TypeError("Route 4 EEG input must use a floating-point dtype")
        base = self.eeg_encoder(x)

        if self.amplitude_encoder is not None:
            # These are input features, not normalization statistics: never
            # divide EEG by its own mean/RMS or remove its signed window mean.
            # They use the already training-scaled input units. A fixed,
            # positive scale is invertible; no window amplitude is discarded.
            mean = x.mean(dim=-1)
            rms = torch.sqrt(x.square().mean(dim=-1) + 1e-8)
            amplitude = self.amplitude_encoder(torch.cat((mean, rms), dim=-1))
            base = self.base_merge(torch.cat((base, amplitude), dim=-1))

        if self.proxy_encoder is not None:
            proxy = torch.einsum("kc,bct->bkt", self.proxy_matrix, x)
            context = self.proxy_encoder(proxy)
            conditional, offset = self.conditioner(context).chunk(2, dim=-1)
            conditional = 0.5 * torch.tanh(conditional)
            if self.variant == "concat":
                # Same conditioner budget, but modulation acts on context.
                fused_input = torch.cat((base, context + conditional + offset), dim=-1)
            elif self.variant == "offset":
                # All conditioner parameters are active; no dummy parameters.
                fused_input = torch.cat((base + conditional + offset, context), dim=-1)
            else:
                # Gain and population differ only in their output head.
                fused_input = torch.cat((base * (1.0 + conditional) + offset, context), dim=-1)
            base = self.fusion(fused_input)
        return self.head(base)


def build_route4_model(spec: dict, *, channels: int, samples: int,
                       anchors: list[list[float]] | None = None) -> nn.Module:
    """Build on CPU; caller owns RNG seed, device, optimizer and data protocol.

    Recognized fields: variant (required), width=64, embedding_dim=128,
    dropout=0.1, kernels=[31,15,7], population_residual=True, rms_scale=None.
    The caller must pass its training-fitted channel scales for inputs divided
    by those scales. None means original-unit inputs; no fit occurs here.
    Other fields may be runner metadata and are not interpreted here.
    Anchors are mandatory only for population; passing them to another
    variant raises rather than silently ignoring fitted target information.
    """
    if not isinstance(spec, dict):
        raise TypeError("Route 4 spec must be a dictionary")
    variant = spec.get("variant")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Route 4 variant {variant!r}; choose {VARIANTS}")
    channels = _positive_integer(channels, "channels")
    samples = _positive_integer(samples, "samples", minimum=64)
    width = _positive_integer(spec.get("width", 64), "width", minimum=8)
    embedding = _positive_integer(spec.get("embedding_dim", 128), "embedding_dim", minimum=8)
    dropout = _dropout_probability(spec.get("dropout", 0.1))
    raw_kernels = spec.get("kernels", [31, 15, 7])
    if not isinstance(raw_kernels, (list, tuple)) or not raw_kernels:
        raise ValueError("kernels must be a nonempty list of distinct positive odd sizes")
    kernels = tuple(_positive_integer(value, "kernel", minimum=3) for value in raw_kernels)
    if len(set(kernels)) != len(kernels) or any(value % 2 == 0 for value in kernels):
        raise ValueError("kernels must contain distinct odd sizes >= 3")
    population_residual = spec.get("population_residual", True)
    if not isinstance(population_residual, bool):
        raise TypeError("population_residual must be Boolean")
    if variant == "population" and anchors is None:
        raise ValueError("Population variant requires training-fitted 5x5 anchors")
    if variant != "population" and anchors is not None:
        raise ValueError("Only the population variant consumes anchors")
    return Route4GazeModel(
        variant=variant, channels=channels, samples=samples, width=width,
        embedding=embedding, kernels=kernels, dropout=dropout, anchors=anchors,
        population_residual=population_residual, rms_scale=spec.get("rms_scale"),
    )
