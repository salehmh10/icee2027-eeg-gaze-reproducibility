"""Cached, non-learning diagnostics for the larger Part C validation panels.

All signals are supplied in original EEG units. This module never opens EEG
files, fits a predictor, samples a generator, or selects a checkpoint. Every
feature array has samples on axis zero and can be concatenated or saved in NPZ.
TRAIN needs only ``extract_novelty_features``; its bandpower bank is float32.

The Welch and moment definitions match the earlier milestone diagnostics:
500 Hz, 250-point Hann windows, 125 overlap, constant detrending, density
scaling; population temporal standard deviation; average within-window channel
correlations. Spectral diagnostics cover 2..44 Hz at 2 Hz resolution. These are
descriptive physiological/conditional checks, never waveform reconstruction
errors, causal connectivity, gaze-prediction accuracy, or memorization proof.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from scipy.signal import welch


FEATURE_SCHEMA_VERSION = 1
FREQUENCIES_HZ = np.arange(2.0, 46.0, 2.0)
BANDS = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0),
         ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0),
         ("gamma", 30.0, 45.0))


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _ratio(numerator, denominator):
    if not np.isfinite(denominator) or denominator <= np.finfo(np.float64).tiny:
        return None
    return _finite_or_none(numerator / denominator)


def _signal_array(eeg):
    values = np.asarray(eeg, dtype=np.float64)
    if (values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 2
            or values.shape[2] != 500 or not np.isfinite(values).all()):
        raise ValueError("EEG must be finite [N>=1, C>=2, 500] in original units")
    return values


def _spectral_features(values):
    frequencies, psd = welch(values, fs=500.0, window="hann", nperseg=250,
                             noverlap=125, detrend="constant", scaling="density", axis=-1)
    bands = []
    for name, low, high in BANDS:
        mask = ((frequencies >= low) & (frequencies < high)
                if name != "gamma" else (frequencies >= low) & (frequencies <= high))
        bands.append(psd[:, :, mask].sum(axis=-1) * 2.0)
    return psd[:, :, (frequencies >= 1) & (frequencies <= 45)], np.stack(bands, axis=-1)


def _cache_array(values):
    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("A feature overflowed the float32 cache format")
    return result


def extract_novelty_features(eeg) -> dict[str, np.ndarray]:
    """TRAIN streaming helper: only [N,C,5] original-unit band powers."""
    _, bandpower = _spectral_features(_signal_array(eeg))
    return {"bandpower": _cache_array(bandpower)}


def extract_features(eeg, *, include_channel_correlation=True) -> dict[str, np.ndarray]:
    """Return per-window mean/std, 22 PSD bins, 5 bands and optional correlations.

    Correlations of constant channels are stored as zero with a separate
    boolean validity mask, rather than storing undefined NaN values.
    """
    values = _signal_array(eeg)
    psd, bandpower = _spectral_features(values)
    means = values.mean(axis=-1)
    centered = values - means[:, :, None]
    norms = np.sqrt(np.sum(centered * centered, axis=-1))
    result = {"mean": _cache_array(means),
              "std": _cache_array(norms / np.sqrt(500.0)),
              "psd": _cache_array(psd), "bandpower": _cache_array(bandpower)}
    if include_channel_correlation:
        valid = norms > np.finfo(np.float64).tiny
        scaled = np.zeros_like(centered)
        np.divide(centered, norms[:, :, None], out=scaled, where=valid[:, :, None])
        result["correlation"] = _cache_array(np.clip(scaled @ scaled.transpose(0, 2, 1), -1.0, 1.0))
        result["correlation_valid"] = valid
    return result


def _features(features: Mapping, *, full=True):
    required = ("mean", "std", "psd", "bandpower") if full else ("bandpower",)
    arrays = {}
    for name in required:
        values = np.asarray(features[name], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name} feature cache")
        arrays[name] = values
    band = arrays["bandpower"]
    if band.ndim != 3 or min(band.shape[:2]) < 1 or band.shape[-1] != 5 or np.any(band < 0):
        raise ValueError("bandpower must be nonnegative [N,C,5]")
    n, channels = band.shape[:2]
    if full:
        if (arrays["mean"].shape != (n, channels) or arrays["std"].shape != (n, channels)
                or arrays["psd"].shape != (n, channels, 22)
                or np.any(arrays["std"] < 0) or np.any(arrays["psd"] < 0)):
            raise ValueError("Inconsistent moment or PSD feature shapes")
        if ("correlation" in features) != ("correlation_valid" in features):
            raise ValueError("Correlation cache requires its channel validity mask")
        if "correlation" in features:
            corr = np.asarray(features["correlation"], dtype=np.float64)
            valid = np.asarray(features["correlation_valid"])
            if (corr.shape != (n, channels, channels) or valid.shape != (n, channels)
                    or valid.dtype.kind != "b" or not np.isfinite(corr).all()
                    or np.any(np.abs(corr) > 1.000001)):
                raise ValueError("Invalid channel correlation cache")
            arrays.update(correlation=corr, correlation_valid=valid)
    return arrays


def _labels(values, count, name):
    result = np.asarray(values)
    if (result.shape != (count,) or result.dtype.kind not in "iuUS"
            or result.dtype.kind in "iu" and np.any(result < -1)):
        raise ValueError(f"{name} must be a matching integer/string vector")
    return result


def _gaze(values, count):
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (count, 2) or not np.isfinite(result).all():
        raise ValueError("Gaze must be finite [N,2] with the panel's own measured coordinates")
    return result


def _power_floor(values):
    positive = values[values > 0]
    return max(float(np.median(positive)) * 1e-12 if positive.size else 0.0,
               np.finfo(np.float64).tiny)


def _log_power(values, floor):
    return 10.0 * np.log10(np.maximum(values, floor))


def _log_band_features(band, floor):
    return _log_power(band, floor).reshape(len(band), -1)


def _center_groups(values, labels):
    result = values.copy()
    for value in np.unique(labels):
        rows = labels == value
        result[rows] -= result[rows].mean(axis=0)
    return result


def _correlations(centered_features, centered_gaze):
    denominator = np.linalg.norm(centered_gaze, axis=0)[:, None] * np.linalg.norm(centered_features, axis=0)[None, :]
    valid = denominator > 1e-12
    result = np.zeros(denominator.shape, dtype=np.float64)
    np.divide(centered_gaze.T @ centered_features, denominator, out=result, where=valid)
    return np.clip(result, -1.0, 1.0), valid


def _average_correlations(features, rows=None):
    if "correlation" not in features:
        return None, None
    corr = features["correlation"] if rows is None else features["correlation"][rows]
    valid = features["correlation_valid"] if rows is None else features["correlation_valid"][rows]
    # Each pair may have a different count if some channels are constant.
    pair_mask = valid[:, :, None] & valid[:, None, :]
    count = pair_mask.sum(axis=0)
    result = np.zeros(count.shape, dtype=np.float64)
    np.divide(np.where(pair_mask, corr, 0.0).sum(axis=0), count, out=result, where=count > 0)
    return result, count > 0


def _null_summary(observed, null, *, lower_is_better):
    if observed is None or not len(null):
        return {"replicates": int(len(null)), "p_value": None, "null_mean": None,
                "null_percentile_95": None}
    null = np.asarray(null, dtype=np.float64)
    extreme = null <= observed + 1e-12 if lower_is_better else null >= observed - 1e-12
    return {"replicates": int(len(null)), "p_value": float((1 + extreme.sum()) / (1 + len(null))),
            "null_mean": float(null.mean()), "null_percentile_95": np.quantile(null, [0.025, 0.975]).tolist()}


def _subject_clusters(labels, ids, bootstrap_groups):
    if bootstrap_groups is None:
        return ids.copy()
    groups = _labels(bootstrap_groups, len(labels), "bootstrap_groups")
    result = []
    for subject in ids:
        unique = np.unique(groups[labels == subject])
        if len(unique) != 1:
            raise ValueError("Each subject ID must map to exactly one bootstrap component")
        result.append(unique[0])
    return np.asarray(result)


def _bootstrap(subject_values, *, replicates, rng, groups=None):
    values = np.asarray(subject_values, dtype=np.float64)
    labels = np.arange(len(values)) if groups is None else _labels(groups, len(values), "bootstrap component labels")
    valid = np.isfinite(values)
    values, labels = values[valid], labels[valid]
    ids, inverse = np.unique(labels, return_inverse=True)
    if values.size == 0:
        return {"estimate": None, "percentile_95": None, "subjects": 0, "independent_cluster_count": 0}
    interval = None
    if replicates and len(ids) >= 2:
        sums = np.bincount(inverse, weights=values, minlength=len(ids))
        counts = np.bincount(inverse, minlength=len(ids))
        draws = rng.integers(0, len(ids), size=(replicates, len(ids)))
        # Preserve the macro-subject estimand: a two-ID component carries two
        # subject contributions when sampled, rather than silently reweighting.
        estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        interval = np.quantile(estimates, [0.025, 0.975]).tolist()
    return {"estimate": float(values.mean()), "percentile_95": interval,
            "subjects": int(len(values)), "independent_cluster_count": int(len(ids))}


def compare_features(real_features, fake_features, gaze, subjects, *, reference_gaze=None,
                     permutations=199, seed=20261120, bootstrap=199,
                     bootstrap_groups=None) -> dict:
    """Compare matched subject/cell panels without assuming matched waveforms.

    ``gaze`` belongs to the first real panel. For generated samples, conditioning
    is the same gaze by default. For a second real reference panel, pass its
    OWN measured gaze as ``reference_gaze``; rows must share the subject order.
    Permutations act on features only, never fit or run a neural network.
    """
    permutations = _integer(permutations, "permutations")
    bootstrap = _integer(bootstrap, "bootstrap")
    seed = _integer(seed, "seed")
    real, fake = _features(real_features), _features(fake_features)
    if real["bandpower"].shape != fake["bandpower"].shape or len(real["bandpower"]) < 2:
        raise ValueError("Matching feature panels with at least two windows are required")
    n, channels = real["bandpower"].shape[:2]
    labels = _labels(subjects, n, "subjects")
    real_gaze = _gaze(gaze, n)
    fake_gaze = real_gaze if reference_gaze is None else _gaze(reference_gaze, n)
    ids, counts = np.unique(labels, return_counts=True)
    clusters = _subject_clusters(labels, ids, bootstrap_groups)
    groups = [np.flatnonzero(labels == value) for value in ids]
    band_floor, psd_floor = _power_floor(real["bandpower"]), _power_floor(real["psd"])
    real_log = _log_band_features(real["bandpower"], band_floor)
    fake_log = _log_band_features(fake["bandpower"], band_floor)
    scale = real_log.std(axis=0)
    scale_floor = max(float(np.median(scale)) * 0.01, 1e-6)
    scale = np.maximum(scale, scale_floor)
    real_means = np.stack([real_log[rows].mean(axis=0) for rows in groups])
    fake_means = np.stack([fake_log[rows].mean(axis=0) for rows in groups])
    distance = np.sqrt(np.mean(((fake_means[:, None, :] - real_means[None, :, :]) / scale) ** 2, axis=-1))
    correct = distance.diagonal()
    per_subject_mae = np.mean(np.abs(fake_means - real_means), axis=1)
    real_std, fake_std = real["std"].mean(axis=0), fake["std"].mean(axis=0)
    std_scale = max(float(np.median(real_std)) * 1e-12, np.finfo(np.float64).tiny)
    valid_std = real_std > std_scale
    ratio = np.divide(fake_std, real_std, out=np.zeros_like(real_std), where=valid_std)
    subject_amplitude = []
    for rows in groups:
        r, f = real["std"][rows].mean(axis=0), fake["std"][rows].mean(axis=0)
        valid = r > std_scale
        subject_amplitude.append(float(np.mean(np.abs(f[valid] / r[valid] - 1))) if valid.any() else np.nan)
    real_psd, fake_psd = real["psd"].mean(axis=0), fake["psd"].mean(axis=0)
    real_shape = real_psd / np.maximum(real_psd.sum(axis=-1, keepdims=True), psd_floor)
    fake_shape = fake_psd / np.maximum(fake_psd.sum(axis=-1, keepdims=True), psd_floor)
    per_band = {}
    real_band_log = real_log.reshape(n, channels, 5)
    fake_band_log = fake_log.reshape(n, channels, 5)
    for index, (name, low, high) in enumerate(BANDS):
        per_band[name] = {
            "frequency_bins_hz": FREQUENCIES_HZ[(FREQUENCIES_HZ >= low) & (FREQUENCIES_HZ < high)].tolist(),
            "real_mean_power": float(real["bandpower"][:, :, index].mean()),
            "compared_mean_power": float(fake["bandpower"][:, :, index].mean()),
            "channel_mean_log_power_mae_db": float(np.mean(np.abs(
                fake_band_log[:, :, index].mean(axis=0) - real_band_log[:, :, index].mean(axis=0))))}
    real_corr, real_valid = _average_correlations(real)
    fake_corr, fake_valid = _average_correlations(fake)
    if real_corr is None or fake_corr is None:
        correlation = {"off_diagonal_mean_absolute_error": None, "valid_directed_pairs": 0,
                       "available": False}
    else:
        valid_pairs = real_valid & fake_valid & ~np.eye(channels, dtype=bool)
        correlation = {"off_diagonal_mean_absolute_error": float(np.mean(np.abs(fake_corr[valid_pairs] - real_corr[valid_pairs])))
                       if valid_pairs.any() else None, "valid_directed_pairs": int(valid_pairs.sum()),
                       "total_directed_pairs": int(channels * (channels - 1)), "available": True}
    # Conditional gaze relationship: center both panels within the same IDs,
    # but always use each real reference panel's own measured coordinates.
    rc, fc = _center_groups(real_log, labels), _center_groups(fake_log, labels)
    rg, fg = _center_groups(real_gaze, labels), _center_groups(fake_gaze, labels)
    real_association, gaze_valid = _correlations(rc, rg)
    fake_association, fake_gaze_valid = _correlations(fc, fg)
    observed_error = float(np.mean(np.abs(fake_association[gaze_valid] - real_association[gaze_valid]))) if gaze_valid.any() else None
    real_strength = float(np.mean(np.abs(real_association[gaze_valid]))) if gaze_valid.any() else None
    fake_strength = float(np.mean(np.abs(fake_association[gaze_valid]))) if gaze_valid.any() else None
    gaze_rng, subject_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    error_null, real_strength_null, fake_strength_null, subject_null = [], [], [], []
    for _ in range(permutations):
        if gaze_valid.any():
            order = np.arange(n)
            for rows in groups:
                order[rows] = gaze_rng.permutation(rows)
            permuted_real, _ = _correlations(rc, rg[order])
            permuted_fake, _ = _correlations(fc, fg[order])
            error_null.append(float(np.mean(np.abs(permuted_fake[gaze_valid] - real_association[gaze_valid]))))
            real_strength_null.append(float(np.mean(np.abs(permuted_real[gaze_valid]))))
            fake_strength_null.append(float(np.mean(np.abs(permuted_fake[gaze_valid]))))
        if len(ids) > 1:
            subject_null.append(float(distance[np.arange(len(ids)), subject_rng.permutation(len(ids))].mean()))
    if len(ids) > 1:
        wrong = distance[~np.eye(len(ids), dtype=bool)].reshape(len(ids), len(ids) - 1)
        top1 = float(np.mean(correct < wrong.min(axis=1)))
        margin = float(np.mean(wrong.mean(axis=1) - correct))
    else:
        top1 = margin = None
    real_scaled, fake_scaled = real_log / scale, fake_log / scale
    real_within, fake_within = rc / scale, fc / scale
    bootstrap_rng = np.random.default_rng(seed + 2)
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "sample_count": int(n), "channel_count": int(channels), "subject_count": int(len(ids)),
        "subject_panel_counts": {str(value): int(count) for value, count in zip(ids, counts)},
        "comparison_kind": "real_vs_real" if reference_gaze is not None else "real_vs_generated",
        "spectral": {
            "mean_psd_log_rmse_db": float(np.sqrt(np.mean((_log_power(fake_psd, psd_floor) - _log_power(real_psd, psd_floor)) ** 2))),
            "normalized_psd_shape_log_rmse_db": float(np.sqrt(np.mean((_log_power(fake_shape, 1e-12) - _log_power(real_shape, 1e-12)) ** 2))),
            "bands": per_band, "psd_floor": psd_floor, "bandpower_floor": band_floor},
        "amplitude": {"real_mean_temporal_std": float(real_std.mean()),
                      "compared_mean_temporal_std": float(fake_std.mean()),
                      "mean_channel_std_ratio": float(ratio[valid_std].mean()) if valid_std.any() else None,
                      "mean_absolute_relative_channel_std_error": float(np.mean(np.abs(ratio[valid_std] - 1))) if valid_std.any() else None,
                      "valid_reference_channels": int(valid_std.sum()),
                      "channel_mean_offset_mae_original_units": float(np.mean(np.abs(fake["mean"].mean(axis=0) - real["mean"].mean(axis=0))))},
        "channel_correlation": correlation,
        "subject_fingerprint": {"macro_standardized_rmse": float(correct.mean()),
                                "same_panel_strict_nearest_subject_fraction": top1,
                                "mean_wrong_minus_correct_distance": margin,
                                "real_feature_scale_floor_db": scale_floor,
                                "identity_permutation_null": _null_summary(float(correct.mean()), subject_null, lower_is_better=True)},
        "gaze_association": {"uses_compared_panels_own_measured_gaze": reference_gaze is not None,
                             "within_subject_feature_correlation_mae": observed_error,
                             "valid_reference_feature_axis_pairs": int(gaze_valid.sum()),
                             "valid_compared_feature_axis_pairs": int(fake_gaze_valid.sum()),
                             "real_mean_absolute_correlation": real_strength,
                             "compared_mean_absolute_correlation": fake_strength,
                             "preservation_permutation_null": _null_summary(observed_error, error_null, lower_is_better=True),
                             "real_strength_permutation_null": _null_summary(real_strength, real_strength_null, lower_is_better=False),
                             "compared_strength_permutation_null": _null_summary(fake_strength, fake_strength_null, lower_is_better=False)},
        "diversity": {"global_standardized_log_band_variance_ratio": _ratio(fake_scaled.var(axis=0).mean(), real_scaled.var(axis=0).mean()),
                      "within_subject_standardized_log_band_variance_ratio": _ratio(np.mean(fake_within ** 2), np.mean(real_within ** 2)),
                      "interpretation": "Across-window variation includes gaze variation; one sample per condition does not measure repeated-condition diversity."},
        "subject_cluster_bootstrap": {
            "replicates": bootstrap, "seed": seed + 2,
            "unit": "supplied identity component" if bootstrap_groups is not None else "supplied subject ID",
            "subject_count": int(len(ids)), "independent_cluster_count": int(len(np.unique(clusters))),
            "estimand": "macro-subject mean; paired cluster resampling with sum/count; reference scaling held fixed",
            "macro_subject_standardized_bandpower_rmse": _bootstrap(correct, replicates=bootstrap, rng=bootstrap_rng, groups=clusters),
            "macro_subject_log_bandpower_mae_db": _bootstrap(per_subject_mae, replicates=bootstrap, rng=bootstrap_rng, groups=clusters),
            "macro_subject_amplitude_relative_error": _bootstrap(subject_amplitude, replicates=bootstrap, rng=bootstrap_rng, groups=clusters)},
        "permutation_seed": seed,
        "automatic_checkpoint_selection": False,
        "limitations": [
            "Repeated development-panel metrics; no untouched-test evaluation or downstream accuracy.",
            "Permutation p-values are descriptive, unadjusted across metrics/checkpoints; not selection thresholds.",
            "Subject permutation assumes exchangeable identities; gaze permutation is within subject.",
            "Bootstrap uses supplied conservative components when provided; grouping is not proof of biological identity.",
            "Same-panel nearest-identity fraction is not held-out subject classification accuracy.",
            "Bandpower/gaze association can reflect ocular contamination; no causal interpretation.",
            "Welch resolution is 2 Hz; delta contains only the 2 Hz bin.",
            "No arbitrary pairing of real and generated waveforms is scored."]}


def _nearest_distances(query, training, *, chunk_size):
    """Squared-norm matrix identity, bounded query chunks, no 3D differences."""
    nearest, indices = np.empty(len(query)), np.empty(len(query), dtype=np.int64)
    train_norm = np.sum(training * training, axis=1)
    for start in range(0, len(query), chunk_size):
        part = query[start:start + chunk_size]
        distance2 = np.sum(part * part, axis=1)[:, None] + train_norm[None, :] - 2.0 * (part @ training.T)
        np.maximum(distance2, 0.0, out=distance2)
        chosen = np.argmin(distance2, axis=1)
        indices[start:start + len(part)] = chosen
        nearest[start:start + len(part)] = np.sqrt(distance2[np.arange(len(part)), chosen] / training.shape[1])
    return nearest, indices


def _distance_summary(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return {"count": int(len(finite)), "mean": float(finite.mean()) if finite.size else None,
            "percentiles_5_50_95": np.quantile(finite, [0.05, 0.5, 0.95]).tolist() if finite.size else None}


def novelty_diagnostics(train_features, real_features, fake_features, *, train_subjects=None,
                        subjects=None, train_stimulus=None, stimulus=None, chunk_size=128,
                        include_global=False, bootstrap=199, seed=20261120,
                        bootstrap_groups=None) -> dict:
    """Compare nearest-TRAIN log-band distances with held-out-real distances.

    Use matching identities and, when supplied, nominal cells. Unrestricted
    search is optional because it is slower and can confound personal spectra.
    Low distances cannot identify copied waveforms: spectra are many-to-one.
    All feature scaling is derived once from TRAIN, without fitting a model.
    """
    chunk_size = _integer(chunk_size, "chunk_size", 1)
    bootstrap, seed = _integer(bootstrap, "bootstrap"), _integer(seed, "seed")
    train, real, fake = (_features(value, full=False)["bandpower"] for value in
                         (train_features, real_features, fake_features))
    if real.shape != fake.shape or train.shape[1:] != real.shape[1:]:
        raise ValueError("TRAIN and panel feature dimensions must agree")
    if (train_subjects is None) != (subjects is None) or (train_stimulus is None) != (stimulus is None):
        raise ValueError("Training/panel grouping labels must be supplied together")
    if stimulus is not None and subjects is None:
        raise ValueError("Nominal-cell matching also requires subject identities")
    if bootstrap_groups is not None and subjects is None:
        raise ValueError("Bootstrap components require subject identities")
    tl = _labels(train_subjects, len(train), "train_subjects") if subjects is not None else None
    ql = _labels(subjects, len(real), "subjects") if subjects is not None else None
    ts = _labels(train_stimulus, len(train), "train_stimulus") if stimulus is not None else None
    qs = _labels(stimulus, len(real), "stimulus") if stimulus is not None else None
    ids = np.unique(ql) if ql is not None else np.empty(0, dtype=np.int64)
    clusters = _subject_clusters(ql, ids, bootstrap_groups) if ql is not None else ids
    cluster_by_subject = dict(zip(ids.tolist(), clusters.tolist()))
    floor = _power_floor(train)
    t, r, f = (_log_band_features(value, floor) for value in (train, real, fake))
    center = t.mean(axis=0)
    scale = t.std(axis=0)
    scale_floor = max(float(np.median(scale)) * 0.01, 1e-6)
    scale = np.maximum(scale, scale_floor)
    t, r, f = ((value - center) / scale for value in (t, r, f))
    policies = ["same_subject"] if subjects is not None else ["all_training"]
    if stimulus is not None:
        policies.append("same_subject_and_nominal_cell")
    if include_global and "all_training" not in policies:
        policies.append("all_training")
    results = {}
    rng = np.random.default_rng(seed)
    for policy in policies:
        dr, df = np.full(len(real), np.nan), np.full(len(real), np.nan)
        closest_real, closest_fake = np.full(len(real), -1, dtype=np.int64), np.full(len(real), -1, dtype=np.int64)
        candidate_counts = np.zeros(len(real), dtype=np.int64)
        if policy == "all_training":
            partitions = [(np.arange(len(real)), np.arange(len(train)))]
        elif policy == "same_subject":
            partitions = [(np.flatnonzero(ql == value), np.flatnonzero(tl == value)) for value in np.unique(ql)]
        else:
            partitions = [(np.flatnonzero((ql == value) & (qs == cell)),
                           np.flatnonzero((tl == value) & (ts == cell)))
                          for value in np.unique(ql) for cell in np.unique(qs[ql == value])]
        for query_rows, train_rows in partitions:
            candidate_counts[query_rows] = len(train_rows)
            if not len(train_rows):
                continue
            dr[query_rows], ir = _nearest_distances(r[query_rows], t[train_rows], chunk_size=chunk_size)
            df[query_rows], iff = _nearest_distances(f[query_rows], t[train_rows], chunk_size=chunk_size)
            closest_real[query_rows], closest_fake[query_rows] = train_rows[ir], train_rows[iff]
        valid = np.isfinite(dr) & np.isfinite(df)
        real_values, fake_values = dr[valid], df[valid]
        cutoff = float(np.quantile(real_values, 0.05)) if valid.any() else None
        per_subject_difference, contributing_clusters = [], []
        if ql is not None:
            for value in np.unique(ql):
                rows = valid & (ql == value)
                if rows.any():
                    per_subject_difference.append(float(np.mean(df[rows] - dr[rows])))
                    contributing_clusters.append(cluster_by_subject[value])
        results[policy] = {
            "heldout_real_nearest_train_distance": _distance_summary(real_values),
            "generated_nearest_train_distance": _distance_summary(fake_values),
            "median_generated_to_real_distance_ratio": _ratio(np.median(fake_values), np.median(real_values)) if valid.any() else None,
            "heldout_real_fifth_percentile_distance": cutoff,
            "generated_fraction_at_or_below_real_fifth_percentile": float(np.mean(fake_values <= cutoff)) if valid.any() else None,
            "generated_unique_nearest_train_fraction": float(len(np.unique(closest_fake[valid])) / valid.sum()) if valid.any() else None,
            "valid_queries": int(valid.sum()), "queries_without_training_group": int((~valid).sum()),
            "candidate_count_min_median_max": [int(candidate_counts.min()), float(np.median(candidate_counts)), int(candidate_counts.max())],
            "real_nearest_train_positions": closest_real.tolist(),
            "generated_nearest_train_positions": closest_fake.tolist(),
            "subject_cluster_bootstrap_mean_generated_minus_real_distance": _bootstrap(
                per_subject_difference, replicates=bootstrap, rng=rng,
                groups=np.asarray(contributing_clusters, dtype=clusters.dtype))}
    return {"feature_schema_version": FEATURE_SCHEMA_VERSION,
            "space": "per-channel five-band log10 power, standardized by TRAIN mean/std; RMS Euclidean distance",
            "train_sample_count": int(len(train)), "panel_sample_count": int(len(real)),
            "train_bandpower_floor": floor, "train_feature_scale_floor_db": scale_floor,
            "bootstrap_replicates": bootstrap, "bootstrap_seed": seed, "analyses": results,
            "bootstrap_subject_count": int(len(ids)),
            "bootstrap_independent_cluster_count": int(len(np.unique(clusters))),
            "limitations": ["Nearest feature distance is a descriptive memorization screen, not copied-waveform detection.",
                            "Typical spectra and mode collapse can also produce small distances.",
                            "Nominal-cell matching does not mean identical measured continuous gaze.",
                            "No pass/fail threshold or automatic checkpoint choice is defined."]}
