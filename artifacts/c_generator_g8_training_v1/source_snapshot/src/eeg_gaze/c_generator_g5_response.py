"""Fixed EEG statistics and TRAIN-only conditional response regularization.

This module has no learned feature encoder, predictor teacher, or waveform
pairing.  A four-row regularized batch contains two independent recordings at
each of two nominal gaze cells of one person.  Measured continuous gaze remains
the actual model condition and the reference query for every individual row.

The penalty uses endpoint estimates from the ordinary flow training forward
pass.  It is a cheap training surrogate, not a certificate of generated-sample
quality.  Two-row feature variances are noisy: their small penalty is only a
diversity safeguard, and fully sampled signals must be assessed separately.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch


FEATURE_VERSION = "g5_fixed_eeg_statistics_v1"
REFERENCE_VERSION = "g5_train_kernel_response_v1"
BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))


def feature_spec(channels=128, sample_rate=500, geometry=True):
    """Serializable feature definition; geometry coordinates are bound by caller."""
    if channels < 4 or sample_rate < 100:
        raise ValueError("At least four channels and sample rate >=100 Hz required")
    return {
        "version": FEATURE_VERSION, "channels": int(channels),
        "sample_rate": float(sample_rate), "feature_count": 7 * int(channels) + 10,
        "bands_hz": [list(band) for band in BANDS], "log_power_floor": 1e-8,
        "feature_order": ["channel_signed_mean", "channel_rms", "band_then_channel_log_power",
                          "asinh_spatial_projected_covariance_upper_triangle"],
        "spatial_basis": "constant_and_centered_xyz" if geometry else "test_only_dct_basis",
        "input_units": "frozen_global_per_channel_training_standardization",
    }


def _spatial_basis(eeg, geometry):
    channels = eeg.shape[1]
    if geometry is None:
        # Useful for small synthetic unit tests; production passes actual bound
        # HydroCel template geometry. These are mathematical modes, not sensors.
        positions = torch.arange(channels, device=eeg.device, dtype=torch.float32) + 0.5
        basis = torch.cos(positions[:, None] * torch.arange(4, device=eeg.device)[None, :]
                          * (torch.pi / channels))
    else:
        coordinates = torch.as_tensor(geometry, device=eeg.device, dtype=torch.float32)
        if coordinates.shape != (channels, 3):
            raise ValueError("geometry must have shape [channels, 3]")
        if coordinates.device.type == "cpu" and not torch.isfinite(coordinates).all():
            raise ValueError("geometry must be finite")
        centered = coordinates - coordinates.mean(dim=0, keepdim=True)
        basis = torch.cat((torch.ones_like(centered[:, :1]), centered), dim=1)
    # No decomposition/autograd through geometry. Unit column norm removes
    # coordinate units. Correlated physical axes are retained intentionally.
    return basis / basis.square().sum(dim=0, keepdim=True).clamp_min(1e-12).sqrt()


def fixed_features(eeg: torch.Tensor, geometry=None, sample_rate=500) -> torch.Tensor:
    """Differentiable [B,C,T] -> [B,7*C+10] deterministic float32 features.

    Demeaned Hann-window periodograms use density units; the last band includes
    its upper endpoint.  Means retain signed topography, RMS retains amplitude,
    and ten spatial covariance summaries retain broad inter-electrode structure.
    GPU callers validate their scalar loss once per step rather than perform a
    device synchronization for every feature. CPU invalid input fails explicitly.
    """
    if not isinstance(eeg, torch.Tensor) or not eeg.is_floating_point():
        raise TypeError("eeg must be a floating-point tensor")
    if eeg.ndim != 3 or eeg.shape[1] < 4 or eeg.shape[2] < 32:
        raise ValueError("eeg must be [batch, channels>=4, time>=32]")
    if sample_rate < 100:
        raise ValueError("sample_rate must be >=100 Hz")
    if eeg.device.type == "cpu" and not torch.isfinite(eeg).all():
        raise ValueError("eeg must be finite")
    # FFT in FP32 is intentional under AMP, including sequence lengths such as
    # 500 that cannot be transformed in CUDA half precision.
    with torch.autocast(device_type=eeg.device.type, enabled=False):
        x = eeg.float()
        mean = x.mean(dim=-1)
        rms = (x.square().mean(dim=-1) + 1e-8).sqrt()
        centered = x - mean[..., None]
        window = torch.hann_window(x.shape[-1], device=x.device, dtype=torch.float32)
        spectrum = torch.fft.rfft(centered * window, dim=-1)
        density = spectrum.abs().square() / (float(sample_rate) * window.square().sum())
        # Positive frequency bins except DC/Nyquist get the one-sided factor.
        one_sided = torch.full((density.shape[-1],), 2.0, device=x.device)
        one_sided[0] = 1.0
        if x.shape[-1] % 2 == 0:
            one_sided[-1] = 1.0
        density = density * one_sided
        frequencies = torch.fft.rfftfreq(x.shape[-1], 1.0 / sample_rate, device=x.device)
        band_features = []
        for index, (low, high) in enumerate(BANDS):
            # Integer frequency slicing avoids GPU mask nonzero synchronization.
            first = int(np.ceil(low * x.shape[-1] / sample_rate))
            last = int(np.ceil(high * x.shape[-1] / sample_rate))
            if index == len(BANDS) - 1:
                last = int(np.floor(high * x.shape[-1] / sample_rate)) + 1
            if first >= last or last > frequencies.numel():
                raise ValueError("Input sequence too short for the configured bands")
            power = density[..., first:last].sum(dim=-1) * (sample_rate / x.shape[-1])
            band_features.append(torch.log(power + 1e-8))
        modes = torch.einsum("bct,ck->bkt", centered, _spatial_basis(x, geometry))
        covariance = torch.matmul(modes, modes.transpose(-1, -2)) / x.shape[-1]
        row, col = torch.triu_indices(4, 4, device=x.device)
        spatial = torch.asinh(covariance[:, row, col])
        return torch.cat((mean, rms, *band_features, spatial), dim=1)


def _numpy_finite(value, name, dtype=np.float64):
    array = np.asarray(value, dtype=dtype)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _integer_vector(value, name):
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return array.astype(np.int64, copy=False)


@dataclass(frozen=True)
class ResponseReference:
    """Frozen training features; no validation/test rows or labels are accepted."""

    features: np.ndarray
    gaze: np.ndarray
    subject_indices: np.ndarray
    source_indices: np.ndarray
    nominal_cells: np.ndarray
    feature_scale: np.ndarray
    bandwidth: float = 0.30
    shrinkage: float = 8.0
    min_effective_count: float = 4.0

    @property
    def scale(self):
        return self.feature_scale

    def target(self, gaze, subject_indices, *, chunk_size=256):
        """Kernel/shrinkage conditional moments at measured continuous gaze.

        All queries use same-person TRAIN rows only. The isotropic bandwidth is
        in the frozen axis-standardized coordinate system. An empirical person
        prior stabilizes sparse cells; effective sample count and distance reduce
        reliability for poorly supported coordinates. No gaze coordinates are
        replaced by nominal cell centers. No nearest held-out labels are read.
        """
        query = _numpy_finite(gaze, "gaze")
        subjects = _integer_vector(subject_indices, "subject_indices")
        if query.shape != (len(subjects), 2) or chunk_size < 1:
            raise ValueError("gaze must be [N,2] and chunk_size must be positive")
        means = np.empty((len(subjects), self.features.shape[1]), dtype=np.float32)
        variances = np.empty_like(means)
        reliability = np.empty(len(subjects), dtype=np.float32)
        for subject in np.unique(subjects):
            source_mask = self.subject_indices == subject
            if not np.any(source_mask):
                raise ValueError(f"No TRAIN reference for subject index {subject}")
            training_xy = self.gaze[source_mask].astype(np.float64)
            training_features = self.features[source_mask].astype(np.float64)
            prior_mean = training_features.mean(axis=0)
            prior_variance = training_features.var(axis=0)
            query_rows = np.flatnonzero(subjects == subject)
            for offset in range(0, len(query_rows), chunk_size):
                rows = query_rows[offset:offset + chunk_size]
                distances = np.square(query[rows, None, :] - training_xy[None, :, :]).sum(axis=-1)
                log_weights = -0.5 * distances / self.bandwidth**2
                # Shift for numeric stability; support below accounts for the
                # absolute nearest distance, so distant queries are not trusted.
                weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
                total = weights.sum(axis=1, keepdims=True)
                normalized = weights / total
                effective = total[:, 0] ** 2 / np.square(weights).sum(axis=1)
                local_mean = normalized @ training_features
                local_variance = np.maximum(normalized @ np.square(training_features)
                                            - np.square(local_mean), 0.0)
                # Weighted sample variance correction (well defined with >=2
                # effective rows), before shrinkage to the person-level prior.
                correction = np.maximum(1.0 - np.square(normalized).sum(axis=1), 1e-6)
                local_variance /= correction[:, None]
                fraction = effective / (effective + self.shrinkage)
                means[rows] = fraction[:, None] * local_mean + (1 - fraction[:, None]) * prior_mean
                variances[rows] = (fraction[:, None] * local_variance
                                   + (1 - fraction[:, None]) * prior_variance)
                support = np.exp(-0.5 * distances.min(axis=1) / self.bandwidth**2)
                reliability[rows] = (fraction * np.minimum(effective / self.min_effective_count, 1.0)
                                     * support).astype(np.float32)
        variance_floor = np.square(self.feature_scale) * 1e-4
        return {"mean": means, "variance": np.maximum(variances, variance_floor).astype(np.float32),
                "reliability": reliability}

    def to_arrays(self):
        """Plain arrays for an allow_pickle=False NPZ cache, bound by the runner."""
        return {
            "version": np.asarray(REFERENCE_VERSION), "features": self.features,
            "gaze": self.gaze, "subject_indices": self.subject_indices,
            "source_indices": self.source_indices, "nominal_cells": self.nominal_cells,
            "feature_scale": self.feature_scale,
            "bandwidth": np.asarray(self.bandwidth), "shrinkage": np.asarray(self.shrinkage),
            "min_effective_count": np.asarray(self.min_effective_count),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping, *, allowed_train_indices):
        if str(np.asarray(arrays["version"]).item()) != REFERENCE_VERSION:
            raise ValueError("Unsupported response-reference version")
        result = fit_response_reference(
            arrays["features"], arrays["gaze"], arrays["subject_indices"], arrays["source_indices"],
            nominal_cells=arrays["nominal_cells"], allowed_train_indices=allowed_train_indices,
            bandwidth=float(np.asarray(arrays["bandwidth"]).item()),
            shrinkage=float(np.asarray(arrays["shrinkage"]).item()),
            min_effective_count=float(np.asarray(arrays["min_effective_count"]).item()),
        )
        if not np.array_equal(result.feature_scale, arrays["feature_scale"]):
            raise ValueError("Cached feature normalization differs from its TRAIN features")
        return result


def fit_response_reference(features, gaze, subject_indices, source_indices, *,
                           allowed_train_indices, nominal_cells, bandwidth=0.30,
                           shrinkage=8.0, min_effective_count=4.0):
    """Fit only an exact once-each explicitly authorized TRAIN index set.

    Caller obtains allowed_train_indices from the verified frozen C split. This
    API deliberately has no validation/test fit mode and cannot silently fit a
    subset, duplicate, or additional row. The source provenance is cached intact.
    """
    values = _numpy_finite(features, "features", np.float32)
    coordinates = _numpy_finite(gaze, "gaze", np.float32)
    subjects = _integer_vector(subject_indices, "subject_indices")
    indices = _integer_vector(source_indices, "source_indices")
    allowed = _integer_vector(allowed_train_indices, "allowed_train_indices")
    cells = _integer_vector(nominal_cells, "nominal_cells")
    count = len(indices)
    if (values.ndim != 2 or count < 2 or values.shape[0] != count or values.shape[1] < 1
            or coordinates.shape != (count, 2) or len(subjects) != count or len(cells) != count):
        raise ValueError("Reference rows/features/coordinates/metadata must align")
    if (len(allowed) != count or len(np.unique(indices)) != count
            or len(np.unique(allowed)) != count or not np.array_equal(np.sort(indices), np.sort(allowed))):
        raise ValueError("Reference must fit exactly the authorized unique TRAIN source indices")
    if np.any(subjects < 0) or np.any(indices < 0) or np.any(cells < -1):
        raise ValueError("Invalid subject/source/cell indices")
    if (not np.isfinite([bandwidth, shrinkage, min_effective_count]).all()
            or bandwidth <= 0 or shrinkage < 0 or min_effective_count <= 0):
        raise ValueError("Invalid reference bandwidth, shrinkage or minimum effective count")
    for subject in np.unique(subjects):
        if np.sum(subjects == subject) < 2:
            raise ValueError("Every subject needs at least two TRAIN rows")
    scale = values.astype(np.float64).std(axis=0)
    positive = scale[scale > 0]
    floor = max(1e-4, float(np.median(positive)) * 1e-3 if len(positive) else 1e-4)
    scale = np.maximum(scale, floor).astype(np.float32)
    # Detached copies prevent cache references from being mutated by caller.
    return ResponseReference(values.copy(), coordinates.copy(), subjects.copy(), indices.copy(),
                             cells.copy(), scale, float(bandwidth), float(shrinkage),
                             float(min_effective_count))


def response_regularization(clean_estimate, target_mean, target_variance, reliability, *,
                            grouped, t, feature_scale, geometry=None, subject_indices=None,
                            nominal_cells=None, absolute_weight=0.05, relative_weight=1.0,
                            variance_weight=0.05, sample_rate=500):
    """Return ``(loss, tensor_metrics)`` for one ordered two-cell/two-row batch.

    Rows are [cell A replicate 1, cell A replicate 2, cell B replicate 1,
    cell B replicate 2] of one person. Group means are compared to group means
    of the continuously queried references. This does not pair real waveforms
    across different gaze conditions. Unbiased two-row sample variance is noisy
    and its log-moment penalty intentionally receives a small weight.

    Finite small-batch squared-mean matching has variance-dependent bias; this
    is an explicitly approximate regularizer. The variance term limits the
    tendency toward stereotyped conditional outputs but is not proof against
    collapse. Production generation diagnostics are still mandatory.
    """
    if not isinstance(grouped, bool):
        raise TypeError("grouped must be a Boolean")
    zero = clean_estimate.sum() * 0.0
    names = ("relative", "absolute", "variance", "gate", "reliability", "weighted_total")
    if not grouped:
        return zero, {name: zero.detach() for name in names}
    if clean_estimate.ndim != 3 or clean_estimate.shape[0] != 4:
        raise ValueError("Grouped response loss requires exactly four EEG rows")
    if subject_indices is None or nominal_cells is None:
        raise ValueError("Grouped loss requires explicit CPU subject and cell metadata")
    subjects = _integer_vector(subject_indices, "subject_indices")
    cells = _integer_vector(nominal_cells, "nominal_cells")
    if (subjects.shape != (4,) or cells.shape != (4,) or len(np.unique(subjects)) != 1
            or cells[0] != cells[1] or cells[2] != cells[3] or cells[0] == cells[2]
            or np.any(cells < 0)):
        raise ValueError("Grouped loss needs one subject and ordered [cell A,A,cell B,B]")
    weights = np.asarray([absolute_weight, relative_weight, variance_weight], dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Response component weights must be finite and nonnegative")
    features = fixed_features(clean_estimate, geometry, sample_rate)
    device = features.device
    means = torch.as_tensor(target_mean, dtype=torch.float32, device=device).detach()
    variances = torch.as_tensor(target_variance, dtype=torch.float32, device=device).detach()
    strength = torch.as_tensor(reliability, dtype=torch.float32, device=device).detach()
    scale = torch.as_tensor(feature_scale, dtype=torch.float32, device=device).detach()
    time = torch.as_tensor(t, dtype=torch.float32, device=device).detach()
    if (means.shape != features.shape or variances.shape != features.shape
            or strength.shape != (4,) or scale.shape != (features.shape[1],) or time.numel() != 1):
        raise ValueError("Response targets, normalization, reliability and scalar time must align")
    if device.type == "cpu":
        if (not all(torch.isfinite(value).all() for value in (means, variances, strength, scale, time))
                or torch.any(variances < 0) or torch.any(scale <= 0)
                or torch.any(strength < 0) or torch.any(strength > 1)
                or torch.any(time < 0) or torch.any(time > 1)):
            raise ValueError("Response statistics must be finite and have valid ranges")
    normalized = features / scale
    reference = means / scale
    grouped_features = normalized.reshape(2, 2, -1)
    grouped_reference = reference.reshape(2, 2, -1)
    group_mean = grouped_features.mean(dim=1)
    reference_mean = grouped_reference.mean(dim=1)
    response_error = (group_mean[1] - group_mean[0]) - (reference_mean[1] - reference_mean[0])
    # Smooth-L1 limits the influence of noisy or outlying small-cell references.
    relative = torch.nn.functional.smooth_l1_loss(response_error, torch.zeros_like(response_error))
    absolute = torch.nn.functional.smooth_l1_loss(group_mean, reference_mean)
    # Correct comparison for two nearby but non-identical continuous conditions:
    # E[unbiased pair variance] = average marginal variance + half mean-gap².
    reference_variance = (variances / scale.square()).reshape(2, 2, -1).mean(dim=1)
    reference_variance = reference_variance + 0.5 * (grouped_reference[:, 0] - grouped_reference[:, 1]).square()
    estimated_variance = 0.5 * (grouped_features[:, 0] - grouped_features[:, 1]).square()
    variance = torch.nn.functional.smooth_l1_loss(torch.log1p(estimated_variance),
                                                torch.log1p(reference_variance))
    # Clean estimates at t near data are more reliable than extrapolations from
    # t near pure noise. Smooth gate is zero below .5 and one from .9 onward.
    fraction = ((time.reshape(()) - 0.5) / 0.4).clamp(0.0, 1.0)
    gate = fraction.square() * (3.0 - 2.0 * fraction)
    confidence = strength.reshape(2, 2).mean(dim=1).min()
    total = gate * confidence * (relative_weight * relative + absolute_weight * absolute
                                 + variance_weight * variance)
    return total, {"relative": relative.detach(), "absolute": absolute.detach(),
                   "variance": variance.detach(), "gate": gate.detach(),
                   "reliability": confidence.detach(), "weighted_total": total.detach()}
