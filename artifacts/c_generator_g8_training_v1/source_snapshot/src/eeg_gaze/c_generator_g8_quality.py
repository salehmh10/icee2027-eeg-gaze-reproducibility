"""G8 milestone-panel diagnostics, including full-pipeline diversity definitions.

All inputs are already sampled, matching panels in ORIGINAL EEG units. This
module does not sample a model, read data, fit a predictor or select checkpoints.
The production monitoring design remains 100 windows, five per subject; using
the full-validation formula does not turn that panel into the 500-window study
or an experiment with repeated draws at each fixed gaze/identity condition.
"""
from __future__ import annotations

import numpy as np

from .c_generator_quality import quality_metrics as _original_quality_metrics
from .c_generator_validation_metrics import (
    FEATURE_SCHEMA_VERSION, _center_groups, _log_band_features, _power_floor,
    _ratio, extract_novelty_features,
)


DIVERSITY_METRIC_VERSION = "g8_panel_full_pipeline_log_band_variance_v1"


def quality_metrics(real_eeg, generated_eeg, gaze, subjects):
    """Preserve earlier diagnostics and append reference-scaled variance ratios.

    Let R,F be the cached [N,C,5] band powers promoted to float64, and let
    L=10*log10(max(power, floor)), flattened per window. The floor is derived
    only from R. Each feature scale is its population std in real L, floored at
    max(0.01*median(real feature std), 1e-6), exactly as ``compare_features``.

    Global ratio: mean_feature Var_window(L_fake / scale) divided by the real
    counterpart. Within-subject ratio: mean over ALL windows/features of
    (group_center(L_fake) / scale)^2 divided by the real counterpart. Both use
    population moments; within-subject is pooled by windows, not macro-subject.
    Exact zero-reference moments return None through the shared safe ratio.
    As in the full pipeline, roundoff near zero can instead yield an unstable
    finite ratio; the reference moments are included for transparent diagnosis.
    """
    # Reuse the existing shape/value/condition checks and all established
    # spectral, amplitude, identity and gaze diagnostics without redefining them.
    report = _original_quality_metrics(real_eeg, generated_eeg, gaze, subjects)
    labels = np.asarray(subjects)
    # Match full evaluation's float32 feature-cache boundary, then its _features
    # promotion to float64. Omitting either would subtly change near-floor cases.
    real_band = np.asarray(extract_novelty_features(real_eeg)["bandpower"], dtype=np.float64)
    fake_band = np.asarray(extract_novelty_features(generated_eeg)["bandpower"], dtype=np.float64)
    band_floor = _power_floor(real_band)
    real_log = _log_band_features(real_band, band_floor)
    fake_log = _log_band_features(fake_band, band_floor)
    scale = real_log.std(axis=0)
    scale_floor = max(float(np.median(scale)) * .01, 1e-6)
    scale = np.maximum(scale, scale_floor)
    real_scaled, fake_scaled = real_log / scale, fake_log / scale
    real_within = _center_groups(real_log, labels) / scale
    fake_within = _center_groups(fake_log, labels) / scale
    real_global_variance = float(real_scaled.var(axis=0).mean())
    fake_global_variance = float(fake_scaled.var(axis=0).mean())
    real_within_variance = float(np.mean(real_within ** 2))
    fake_within_variance = float(np.mean(fake_within ** 2))
    _, counts = np.unique(labels, return_counts=True)
    expected_panel = len(real_log) == 100 and bool(np.all(counts == 5))
    report["diversity"] = {
        "metric_version": DIVERSITY_METRIC_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "global_standardized_log_band_variance_ratio": _ratio(fake_global_variance, real_global_variance),
        "within_subject_standardized_log_band_variance_ratio": _ratio(fake_within_variance, real_within_variance),
        "real_global_standardized_log_band_variance": real_global_variance,
        "generated_global_standardized_log_band_variance": fake_global_variance,
        "real_within_subject_standardized_log_band_variance": real_within_variance,
        "generated_within_subject_standardized_log_band_variance": fake_within_variance,
        "real_feature_scale_floor_db": scale_floor,
        "bandpower_floor_original_units_squared": band_floor,
        "reference_scale_source": "supplied real panel only; not a TRAIN-fitted model or per-generated-panel rescaling",
        "variance_ddof": 0,
        "within_subject_aggregation": "pooled window/feature second moment after separate subject centering of each panel",
        "interpretation": "Near one matches this panel's spread; below one indicates contraction and above one expansion. Across-window variation includes gaze variation, not repeated-condition diversity.",
        "panel_scope": {
            "configured_monitoring_sample_count": 100,
            "configured_windows_per_subject": 5,
            "actual_sample_count": int(len(real_log)),
            "actual_subject_count": int(len(counts)),
            "actual_windows_per_subject_min": int(counts.min()),
            "actual_windows_per_subject_max": int(counts.max()),
            "matches_configured_g8_panel": expected_panel,
            "same_formula_as_full_validation": True,
            "equivalent_to_500_window_evaluation": False,
            "repeated_fixed_condition_diversity_evaluated": False,
            "predictor_utility_evaluated": False,
        },
    }
    report["automatic_checkpoint_selection"] = False
    report["limitations"] = [*report["limitations"],
        "G8 monitoring is designed for 100 windows, five per subject; identical metric formulas do not establish equivalence to the 500-window evaluation.",
        "Within-subject variation pools different gaze conditions and does not measure repeated samples at one fixed gaze/identity condition.",
        "Variance ratios alone do not establish gaze fidelity, waveform realism, sample novelty, or benefit to a trained gaze estimator.",
        "Reference feature scaling is estimated from this small real monitoring panel; no uncertainty interval or automatic checkpoint selection is supplied.",
        "Near-zero reference variation can make a ratio undefined or numerically unstable; inspect the recorded reference variance before interpretation.",
    ]
    return report
