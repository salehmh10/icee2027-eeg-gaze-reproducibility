"""TRAIN-referenced, differentiable feature score for a separate G8 fine-tune.

Features reproduce the existing validation Welch definition in FP32: 500 Hz,
250-point periodic Hann, 125-point overlap, constant detrending per segment,
one-sided density and arithmetic segment averaging. Five bands retain the
existing integration-bin definitions. This module fits no statistics, reads no
files and supplies no extra information to the generator's conditioning path.

The caller supplies frozen TRAIN-only floors and per-subject feature scales.
Amplitude and five band families receive equal total squared weight in ONE
joint energy score; its pairwise term is not a free reward for extra variance.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .c_generator_models import _integer
from .c_generator_validation_metrics import BANDS


FEATURE_VERSION = "g8_train_subject_scaled_joint_log_std_welch_bands_v1"
FAMILY_NAMES = ("log10_temporal_std", *("log10_" + name + "_power" for name, _, _ in BANDS))


def _normalization(normalization, *, channels, device):
    if not isinstance(normalization, Mapping):
        raise ValueError("normalization must supply frozen eeg_mean and eeg_std")
    try:
        mean = torch.as_tensor(normalization["eeg_mean"], dtype=torch.float32, device=device)
        scale = torch.as_tensor(normalization["eeg_std"], dtype=torch.float32, device=device)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("normalization must supply numeric eeg_mean and eeg_std") from exc
    if mean.shape != (channels,) or scale.shape != (channels,):
        raise ValueError("Normalization channels must match EEG")
    if device.type == "cpu" and (not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                                  or torch.any(scale <= 0)):
        raise ValueError("Normalization must be finite with positive eeg_std")
    return mean, scale


def matched_features(eeg_normalized: torch.Tensor, normalization: Mapping) -> dict[str, torch.Tensor]:
    """Return original-unit temporal std [B,C] and Welch power [B,C,5].

    Exactly one inverse normalization is applied before feature extraction.
    The calculation follows the existing SciPy definition, within FP32 floating
    point precision; it does not promise bit-identical FFT implementations.
    No logarithmic floor is applied here, allowing a TRAIN-only reference builder
    to determine and freeze its floor before calling ``TargetedFeatureLoss``.
    """
    eeg = eeg_normalized
    if (not isinstance(eeg, torch.Tensor) or not eeg.is_floating_point() or eeg.ndim != 3
            or min(eeg.shape[:2]) < 1 or eeg.shape[-1] != 500):
        raise ValueError("eeg_normalized must be nonempty floating-point [B,C,500]")
    if eeg.device.type == "cpu" and not torch.isfinite(eeg).all():
        raise ValueError("EEG must be finite")
    mean, scale = _normalization(normalization, channels=eeg.shape[1], device=eeg.device)
    with torch.autocast(device_type=eeg.device.type, enabled=False):
        values = eeg.float() * scale[None, :, None] + mean[None, :, None]
        # torch.std supplies a finite zero derivative for a constant signal;
        # sqrt(mean(centered**2)) would create an undefined gradient at zero.
        temporal_std = torch.std(values, dim=-1, correction=0)
        segments = values.unfold(-1, 250, 125)
        segments = segments - segments.mean(dim=-1, keepdim=True)
        window = torch.hann_window(250, periodic=True, dtype=torch.float32, device=eeg.device)
        spectrum = torch.fft.rfft(segments * window, dim=-1)
        density = spectrum.abs().square() / (500. * window.square().sum())
        one_sided = torch.full((126,), 2., dtype=torch.float32, device=eeg.device)
        one_sided[0] = one_sided[-1] = 1.
        density = (density * one_sided).mean(dim=-2)
        powers = []
        for name, low, high in BANDS:
            # Welch's 250-point FFT at 500 Hz has exactly 2-Hz bins.
            first = int(math.ceil(low / 2.))
            last = int(math.floor(high / 2.)) + 1 if name == "gamma" else int(math.ceil(high / 2.))
            powers.append(density[..., first:last].sum(dim=-1) * 2.)
        return {"std": temporal_std, "bandpower": torch.stack(powers, dim=-1)}


def _reference_tensor(reference, key):
    try:
        value = torch.as_tensor(reference[key], dtype=torch.float32, device="cpu").detach().clone()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Reference requires numeric {key}") from exc
    if not torch.isfinite(value).all() or torch.any(value <= 0):
        raise ValueError(f"Reference {key} must contain finite positive values")
    return value


class TargetedFeatureLoss(nn.Module):
    """Frozen TRAIN-only feature transforms and a single joint energy score.

    Required reference fields are ``subject_indices`` [S], ``amplitude_floor``
    [C], ``bandpower_floor`` [C,5], and ``feature_scale`` [S,C,6]. Scales correspond
    to log10 temporal std followed by log10 powers in the existing band order.
    Subject indices may be nonconsecutive; rows retain their supplied identity.
    The constructor validates values, but provenance is the caller's contract.

    ``features`` accepts normalized EEG. ``score`` accepts FEATURE tensors,
    not EEG, and one subject index per feature row. There are no trainable
    parameters. Move the module to the generation device once to avoid copies.
    """

    def __init__(self, reference: Mapping, normalization: Mapping):
        super().__init__()
        if not isinstance(reference, Mapping):
            raise ValueError("reference must be a frozen TRAIN feature mapping")
        amplitude = _reference_tensor(reference, "amplitude_floor")
        power = _reference_tensor(reference, "bandpower_floor")
        scales = _reference_tensor(reference, "feature_scale")
        try:
            subject_indices = torch.as_tensor(reference["subject_indices"], device="cpu")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Reference requires integer subject_indices") from exc
        integer_types = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        if (subject_indices.ndim != 1 or not len(subject_indices)
                or subject_indices.dtype not in integer_types or torch.any(subject_indices < 0)
                or len(torch.unique(subject_indices)) != len(subject_indices)):
            raise ValueError("subject_indices must be unique nonnegative integers")
        if amplitude.ndim != 1 or not len(amplitude):
            raise ValueError("amplitude_floor must have shape [C>=1]")
        self.channels = len(amplitude)
        if power.shape != (self.channels, 5) or scales.shape != (len(subject_indices), self.channels, 6):
            raise ValueError("Reference floor/scale shapes must be [C,5] and [S,C,6]")
        mean, eeg_scale = _normalization(normalization, channels=self.channels, device=torch.device("cpu"))
        order = torch.argsort(subject_indices)
        self.register_buffer("subject_indices", subject_indices[order].long())
        self.register_buffer("feature_scale", scales[order])
        self.register_buffer("amplitude_floor", amplitude)
        self.register_buffer("bandpower_floor", power)
        self.register_buffer("eeg_mean", mean.detach().clone())
        self.register_buffer("eeg_std", eeg_scale.detach().clone())

    def features(self, eeg_normalized: torch.Tensor) -> torch.Tensor:
        raw = matched_features(eeg_normalized, {"eeg_mean": self.eeg_mean, "eeg_std": self.eeg_std})
        amplitude_floor = self.amplitude_floor.to(device=eeg_normalized.device)
        power_floor = self.bandpower_floor.to(device=eeg_normalized.device)
        return torch.cat((torch.log10(torch.maximum(raw["std"], amplitude_floor))[..., None],
                          torch.log10(torch.maximum(raw["bandpower"], power_floor))), dim=-1)

    def score(self, real: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
              subjects: torch.Tensor) -> torch.Tensor:
        """Joint feature energy score with fixed equal-weight feature families."""
        for value in (real, first, second):
            if (not isinstance(value, torch.Tensor) or not value.is_floating_point()
                    or value.ndim != 3 or value.shape[0] < 1
                    or value.shape[1:] != (self.channels, 6)):
                raise ValueError("score requires floating-point features [B,C,6]")
        if real.shape != first.shape or first.shape != second.shape:
            raise ValueError("Feature tensors must have matching shapes")
        if any(value.device != real.device for value in (first, second)):
            raise ValueError("Feature tensors must share a device")
        if (not isinstance(subjects, torch.Tensor) or subjects.dtype != torch.long
                or subjects.shape != (len(real),) or subjects.device != real.device):
            raise ValueError("subjects must be torch.long [B] on the feature device")
        if real.device.type == "cpu" and not all(torch.isfinite(value).all() for value in (real, first, second)):
            raise ValueError("Features must be finite")
        ids = self.subject_indices.to(device=real.device)
        matches = subjects[:, None] == ids[None, :]
        if not matches.any(dim=1).all():
            raise ValueError("Reference does not cover every requested subject")
        positions = matches.long().argmax(dim=1)
        scale = self.feature_scale.to(device=real.device)[positions]
        with torch.autocast(device_type=real.device.type, enabled=False):
            def distance(left, right):
                difference = ((left.float() - right.float()) / scale).flatten(1)
                return torch.linalg.vector_norm(difference, dim=-1) / math.sqrt(self.channels * 6)
            return (.5 * (distance(first, real) + distance(second, real) - distance(first, second))).mean()

    def forward(self, real: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
                subjects: torch.Tensor) -> torch.Tensor:
        """Alias of ``score``; arguments remain feature tensors, not EEG."""
        return self.score(real, first, second, subjects)


def differentiable_rollout(model: nn.Module, noise: torch.Tensor, gaze: torch.Tensor,
                           subjects: torch.Tensor, steps: int = 16,
                           boundary: Callable[[], None] | None = None) -> torch.Tensor:
    """FP32 Euler surrogate with gradients through every state and field call.

    Checkpoint the complete update, using non-reentrant checkpointing, without
    truncating or detaching trajectory gradients. Model training/evaluation mode
    is left to the caller. Original gaze and subject tensors are reused unchanged
    at every step. ``boundary`` runs only during forward after complete steps;
    backward recomputation never repeats it. No noise is sampled internally.
    """
    steps = _integer(steps, "steps")
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if boundary is not None and not callable(boundary):
        raise TypeError("boundary must be callable or None")
    if (not isinstance(noise, torch.Tensor) or noise.ndim != 3 or min(noise.shape) < 1
            or not noise.is_floating_point()):
        raise ValueError("noise must be nonempty floating-point [B,C,T]")
    if (not isinstance(gaze, torch.Tensor) or gaze.shape != (len(noise), 2)
            or not gaze.is_floating_point() or gaze.device != noise.device):
        raise ValueError("gaze must be floating-point [B,2] on the noise device")
    if (not isinstance(subjects, torch.Tensor) or subjects.shape != (len(noise),)
            or subjects.dtype != torch.long or subjects.device != noise.device):
        raise ValueError("subjects must be torch.long [B] on the noise device")
    if noise.device.type == "cpu" and (not torch.isfinite(noise).all() or not torch.isfinite(gaze).all()):
        raise ValueError("Noise and gaze must be finite")
    for value in (*model.parameters(), *model.buffers()):
        if value.device != noise.device or value.is_floating_point() and value.dtype != torch.float32:
            raise ValueError("Model must have FP32 parameters/buffers on the noise device")
    state, condition = noise.float(), gaze.float()
    for index in range(steps):
        time = torch.full((len(noise),), index / steps, dtype=torch.float32, device=noise.device)

        def update(current, given_gaze, identity, time_value=time):
            with torch.autocast(device_type=current.device.type, enabled=False):
                velocity = model(current, time_value, given_gaze, identity)
                if (not isinstance(velocity, torch.Tensor) or velocity.shape != current.shape
                        or not velocity.is_floating_point() or velocity.device != current.device):
                    raise ValueError("Flow model must return matching floating-point velocity")
                return current + velocity.float() / steps

        state = checkpoint(update, state, condition, subjects, use_reentrant=False, preserve_rng_state=True)
        if boundary is not None:
            boundary()
    return state
