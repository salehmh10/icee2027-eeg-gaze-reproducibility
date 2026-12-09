"""Read-only, CPU diagnostics for a fixed G8 validation sampler panel.

Only cached bandpower and temporal standard deviation are consumed. The real
panel determines the log floor and channel/band scaling once. Subject labels
are embedding indices, with original identifiers supplied by subject_to_index.
No model, source EEG, files, significance test, or winner selection is used.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .c_generator_validation_metrics import BANDS


SCHEMA_VERSION = 1
QUANTILE_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)


def _number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _ratio(numerator, denominator):
    if not np.isfinite(denominator) or denominator <= np.finfo(np.float64).tiny:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        return _number(numerator / denominator)


def _features(features, name):
    if not isinstance(features, Mapping):
        raise ValueError(f"{name} must be a mapping of feature arrays")
    try:
        power = np.asarray(features["bandpower"], dtype=np.float64)
        amplitude = np.asarray(features["std"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} requires numeric bandpower and std") from exc
    if (power.ndim != 3 or power.shape[0] < 1 or power.shape[1] < 1
            or power.shape[-1] != 5 or not np.isfinite(power).all()
            or np.any(power < 0)):
        raise ValueError(f"{name} bandpower must be finite nonnegative [N>=1,C>=1,5]")
    if (amplitude.shape != power.shape[:2] or not np.isfinite(amplitude).all()
            or np.any(amplitude < 0)):
        raise ValueError(f"{name} std must be finite nonnegative [N,C]")
    return {"bandpower": power, "std": amplitude}


def _subjects(subjects, count, subject_to_index):
    labels = np.asarray(subjects)
    if labels.shape != (count,) or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("subjects must be matching nonnegative integer embedding indices")
    if not isinstance(subject_to_index, Mapping) or not subject_to_index:
        raise ValueError("subject_to_index must be a nonempty mapping")
    inverse = {}
    names = set()
    for subject, index in subject_to_index.items():
        if (isinstance(index, bool) or not isinstance(index, Integral) or index < 0
                or int(index) in inverse or str(subject) in names):
            raise ValueError("subject_to_index requires unique IDs and unique nonnegative integer indices")
        inverse[int(index)] = str(subject)
        names.add(str(subject))
    if any(int(index) not in inverse for index in np.unique(labels)):
        raise ValueError("subject_to_index does not cover every panel subject index")
    return labels, inverse


def _quantiles(values):
    return [_number(x) for x in np.quantile(np.asarray(values), QUANTILE_LEVELS)]


def _center(values, labels):
    result = values.copy()
    for subject in np.unique(labels):
        rows = labels == subject
        result[rows] -= result[rows].mean(axis=0)
    return result


def _variance(real, compared, total_real_sum_squares):
    real_sum = float(np.sum(real * real))
    compared_sum = float(np.sum(compared * compared))
    return {
        "real_mean_squared_centered_feature": _number(real_sum / real.size),
        "compared_mean_squared_centered_feature": _number(compared_sum / compared.size),
        "ratio": _ratio(compared_sum / compared.size, real_sum / real.size),
        "real_denominator_weight": _ratio(real_sum, total_real_sum_squares),
    }


def _iqr_coverage(real, compared):
    # Axis zero is windows. Form each channel/band's IQR before aggregating.
    rq = np.quantile(real, (0.05, 0.25, 0.75, 0.95), axis=0)
    fq = np.quantile(compared, (0.25, 0.75), axis=0)
    real_iqr, compared_iqr = rq[2] - rq[1], fq[1] - fq[0]
    valid = real_iqr > np.finfo(np.float64).tiny
    with np.errstate(over="ignore", invalid="ignore"):
        ratios = compared_iqr[valid] / real_iqr[valid]
    ratios = ratios[np.isfinite(ratios)]
    return {
        "real_mean_per_feature_iqr": _number(real_iqr.mean()),
        "compared_mean_per_feature_iqr": _number(compared_iqr.mean()),
        "ratio_of_mean_iqr": _ratio(compared_iqr.mean(), real_iqr.mean()),
        "mean_per_feature_iqr_ratio": _number(ratios.mean()) if ratios.size else None,
        "median_per_feature_iqr_ratio": _number(np.median(ratios)) if ratios.size else None,
        "valid_reference_feature_count": int(valid.sum()),
        "finite_ratio_feature_count": int(ratios.size),
        "total_feature_count": int(real_iqr.size),
        "compared_fraction_inside_real_5_to_95_interval": float(np.mean(
            (compared >= rq[0]) & (compared <= rq[3]))),
    }


def _amplitude(values):
    # Quantile interpolation avoids summing two large middle values first.
    medians = np.quantile(values, 0.5, axis=1)
    ordered = np.sort(medians)
    quartile_count = max(1, int(np.ceil(len(ordered) / 4)))
    low = float(np.sum(ordered[:quartile_count] / quartile_count))
    high = float(np.sum(ordered[-quartile_count:] / quartile_count))
    positive = ordered[ordered > 0]
    gap = None
    if len(positive) >= 2:
        gaps = np.diff(np.log10(positive))
        index = int(np.argmax(gaps))
        gap = {"log10_gap": _number(gaps[index]),
               "lower_value_original_units": float(positive[index]),
               "upper_value_original_units": float(positive[index + 1])}
    with np.errstate(over="ignore", invalid="ignore"):
        variance = _number(np.var(medians))
    return {
        "per_window_median_channel_temporal_std_original_units": medians.tolist(),
        "quantiles_original_units": _quantiles(medians),
        "population_variance_original_units_squared": variance,
        "lower_quartile_window_count": quartile_count,
        "upper_quartile_window_count": quartile_count,
        "lower_quartile_mean_original_units": low,
        "upper_quartile_mean_original_units": high,
        "upper_to_lower_quartile_mean_ratio": _ratio(high, low),
        "largest_adjacent_positive_log10_gap": gap,
        "zero_window_count": int(np.sum(medians == 0)),
        "interpretation": "Descriptive ordered amplitude spread only; no outlier, mode, or recording-state classification.",
    }


def _panel_report(real_log, compared_log, real_std, compared_std, labels, inverse, scale):
    real_centered = _center(real_log, labels) / scale
    compared_centered = _center(compared_log, labels) / scale
    total_real = float(np.sum(real_centered * real_centered))
    total_fake = float(np.sum(compared_centered * compared_centered))
    pooled = _variance(real_centered, compared_centered, total_real)
    pooled["within_subject_standardized_log_band_variance_ratio"] = pooled["ratio"]
    pooled["global_standardized_log_band_variance_ratio"] = _ratio(
        (compared_log / scale).var(axis=0).mean(), (real_log / scale).var(axis=0).mean())
    per_band = {}
    for band, (name, _, _) in enumerate(BANDS):
        r, f = real_centered[:, :, band], compared_centered[:, :, band]
        per_band[name] = {
            "variance": _variance(r, f, total_real),
            "centered_standardized_feature_quantiles": {
                "real": _quantiles(r), "compared": _quantiles(f)},
        }
    per_subject, ratios = {}, []
    for index in np.unique(labels):
        rows = labels == index
        r, f = real_centered[rows], compared_centered[rows]
        variance = _variance(r, f, total_real)
        if variance["ratio"] is not None:
            ratios.append(variance["ratio"])
        subject_bands = {}
        for band, (name, _, _) in enumerate(BANDS):
            rb, fb = r[:, :, band], f[:, :, band]
            subject_bands[name] = {
                "variance": _variance(rb, fb, total_real),
                "centered_standardized_feature_quantiles": {
                    "real": _quantiles(rb), "compared": _quantiles(fb)},
                "iqr_coverage": _iqr_coverage(rb, fb),
            }
        per_subject[inverse[int(index)]] = {
            "subject_id": inverse[int(index)], "subject_index": int(index),
            "window_count": int(rows.sum()), "variance": variance,
            "per_band": subject_bands,
            "centered_standardized_feature_quantiles": {
                "real": _quantiles(r), "compared": _quantiles(f)},
            "iqr_coverage": _iqr_coverage(r, f),
            "amplitude": {"real": _amplitude(real_std[rows]),
                          "compared": _amplitude(compared_std[rows])},
        }
    return {
        "pooled": pooled,
        "macro_subject": {
            "mean_variance_ratio": _number(np.mean(ratios)) if ratios else None,
            "median_variance_ratio": _number(np.median(ratios)) if ratios else None,
            "valid_subject_count": len(ratios),
            "undefined_subject_count": len(per_subject) - len(ratios),
            "subjects_with_ratio_below_one": sum(value < 1 for value in ratios),
        },
        "per_band": per_band, "per_subject": per_subject,
        "zero_reference_variance": bool(total_real <= np.finfo(np.float64).tiny),
        "compared_total_centered_sum_squares": _number(total_fake),
    }


def distribution_report(real_features, fake_features, subjects, subject_to_index, *,
                        reference_features=None):
    """Describe within-person dispersion, using only real-panel feature scales.

    All panels must have the same [N,C,5] shape and subject-index row ordering.
    The optional second real panel shares IDs, not necessarily measured gaze or
    waveforms; the caller must establish this metadata alignment. Ratios use
    population variance (ddof=0). Undefined ratios are JSON null, never NaN.
    """
    real, fake = _features(real_features, "real"), _features(fake_features, "compared")
    if real["bandpower"].shape != fake["bandpower"].shape:
        raise ValueError("Real and compared feature panel shapes must match")
    reference = None
    if reference_features is not None:
        reference = _features(reference_features, "reference")
        if reference["bandpower"].shape != real["bandpower"].shape:
            raise ValueError("Second real reference feature panel shape must match")
    n, channels, _ = real["bandpower"].shape
    labels, inverse = _subjects(subjects, n, subject_to_index)
    positive = real["bandpower"][real["bandpower"] > 0]
    power_floor = max(float(np.quantile(positive, 0.5)) * 1e-12 if positive.size else 0.0,
                      np.finfo(np.float64).tiny)
    real_log = 10.0 * np.log10(np.maximum(real["bandpower"], power_floor))
    fake_log = 10.0 * np.log10(np.maximum(fake["bandpower"], power_floor))
    scale = real_log.std(axis=0)
    scale_floor = max(float(np.median(scale)) * 0.01, 1e-6)
    scale = np.maximum(scale, scale_floor)
    report = _panel_report(real_log, fake_log, real["std"], fake["std"], labels, inverse, scale)
    reference_report = None
    if reference is not None:
        reference_log = 10.0 * np.log10(np.maximum(reference["bandpower"], power_floor))
        reference_report = _panel_report(real_log, reference_log, real["std"],
                                         reference["std"], labels, inverse, scale)
    return {
        "schema_version": SCHEMA_VERSION, "sample_count": n, "channel_count": channels,
        "subject_count": int(len(np.unique(labels))),
        "scaling": {
            "source": "first real panel only; held fixed for compared and second real panels",
            "bandpower_floor": power_floor, "feature_scale_floor_db": scale_floor,
            "channel_band_scale_db": scale.tolist(),
            "definition": "10*log10(max(power, real_floor)); per-channel/band global real std with floor max(median(std)*0.01,1e-6)",
        },
        "definitions": {
            "variance": "Subtract each panel's own subject/channel/band mean, divide by fixed real scale, then mean squared residual over windows and features (ddof=0).",
            "real_denominator_weight": "Cell real centered sum of squares / total real centered sum of squares; subject weights sum to one when real variance is positive.",
            "macro_subject": "Equal weight for each subject with a defined variance ratio; distinct from pooled, variance-weighted ratio.",
            "feature_quantiles": "Quantiles of flattened own-subject-centered, real-standardized channel/band values in the stated group; not quantiles of per-window channel averages.",
            "iqr_coverage": "Compute 25th-to-75th percentile width across windows for each channel/band before aggregation. Real 5th-to-95th interval coverage is a descriptive feature-cell fraction, not conditional coverage.",
            "amplitude_quantiles": "Quantiles across windows of median-over-channels temporal std, in original EEG units.",
            "quantile_levels": list(QUANTILE_LEVELS),
        },
        **report, "real_real_reference": reference_report,
        "automatic_winner_selection": False,
        "limitations": [
            "Across-window variation includes gaze and recording variation; one sample per condition does not measure repeated-condition diversity.",
            "Pooled variance can be dominated by high-variance individuals; inspect subject weights and macro summaries together.",
            "A ratio near one alone does not establish correct distribution shape, gaze conditioning, or downstream predictor utility.",
            "Amplitude gaps are descriptive evidence only; no outlier removal, bimodality declaration, or recording-state attribution is performed.",
            "The real reference panel must share subject row ordering; matched nominal cells do not imply identical continuous gaze or paired waveform targets.",
            "No significance test, untouched-test evaluation, learned feature fit, or checkpoint selection is performed.",
        ],
    }
