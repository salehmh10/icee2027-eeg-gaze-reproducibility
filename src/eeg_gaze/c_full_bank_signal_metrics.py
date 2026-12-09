"""Descriptive CPU-only metrics for cached production-bank audits.

This module never opens datasets, executes a learned model, or selects a model.
All inputs are original-unit EEG or cached features. Synthetic rows are not
paired waveform reconstructions of the real rows supplying their conditions.
Matrices returned by ``extract_extended`` are intended for transient streaming
aggregation; do not concatenate them into a production-bank feature cache.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .c_generator_validation_metrics import extract_features


AUTOCORRELATION_LAGS = (1, 5, 10, 25, 50)
ABSOLUTE_QUANTILES = (0.05, 0.50, 0.95)
SCREEN_SIZE = (800.0, 600.0)
FEATURE_NAMES = ("mean", "std", "bandpower", "rms", "absolute_quantiles",
                 "peak_abs", "autocorrelation")


def extract_extended(eeg, *, include_matrices=True):
    """Extract historical features plus modest per-row temporal summaries.

    Shapes: mean/std/rms/peak_abs [N,C], absolute_quantiles [N,C,3],
    autocorrelation and its validity mask [N,C,5], hashes [N] ASCII S64.
    Autocorrelation is the Pearson correlation of the two lagged segments,
    with a separate validity flag for constant segments. Hashes identify exact
    canonical little-endian float32 waveform bytes (not semantic similarity).
    Covariance uses the population divisor T=500. Validity of channel
    correlations is represented by [N,C], as in historical extraction.
    """
    values = np.asarray(eeg, dtype=np.float64)
    result = extract_features(values, include_channel_correlation=include_matrices)
    n, channels, length = values.shape
    result["rms"] = np.sqrt(np.mean(values * values, axis=-1)).astype(np.float32)
    result["absolute_quantiles"] = np.moveaxis(
        np.quantile(np.abs(values), ABSOLUTE_QUANTILES, axis=-1), 0, -1
    ).astype(np.float32)
    result["peak_abs"] = np.max(np.abs(values), axis=-1).astype(np.float32)
    ac = np.zeros((n, channels, len(AUTOCORRELATION_LAGS)), dtype=np.float64)
    valid = np.zeros(ac.shape, dtype=bool)
    for index, lag in enumerate(AUTOCORRELATION_LAGS):
        left, right = values[..., :-lag], values[..., lag:]
        left = left - left.mean(axis=-1, keepdims=True)
        right = right - right.mean(axis=-1, keepdims=True)
        denominator = np.sqrt(np.sum(left * left, axis=-1) * np.sum(right * right, axis=-1))
        valid[..., index] = denominator > np.finfo(float).tiny
        np.divide(np.sum(left * right, axis=-1), denominator,
                  out=ac[..., index], where=valid[..., index])
    result["autocorrelation"] = np.clip(ac, -1, 1).astype(np.float32)
    result["autocorrelation_valid"] = valid
    result["waveform_sha256"] = np.asarray([
        hashlib.sha256(np.ascontiguousarray(row, dtype="<f4").tobytes()).hexdigest()
        for row in values
    ], dtype="S64")
    if include_matrices:
        centered = values - values.mean(axis=-1, keepdims=True)
        result["covariance"] = (centered @ centered.transpose(0, 2, 1) / length).astype(np.float32)
    for name, array in result.items():
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(f"Feature {name} overflowed its cache dtype")
    return result


def _weights(weights, count):
    w = np.ones(count, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (count,) or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Weights must be a finite nonnegative row vector with positive total")
    return w


def _numeric(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 1 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("Features must be finite, nonempty arrays with rows on axis zero")
    return values


def _number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _ratio(num, den):
    return _number(num / den) if den > np.finfo(float).tiny else None


def weighted_moments(values, weights=None):
    """Weighted population mean/variance; effective_n is a weight diagnostic.

    effective_n is not an independent-trial sample size or inferential degree
    of freedom. The returned mean and variance are NumPy arrays.
    """
    x = _numeric(values)
    w = _weights(weights, len(x))
    normalized = w / w.sum()
    mean = np.tensordot(normalized, x, axes=(0, 0))
    variance = np.tensordot(normalized, (x - mean) ** 2, axes=(0, 0))
    return {"mean": mean, "variance": variance,
            "row_count": int(np.count_nonzero(w)), "weight_sum": float(w.sum()),
            "effective_n": float(w.sum() ** 2 / np.sum(w * w))}


def screen_grid(xy):
    """Return nine fixed screen thirds plus offscreen; y increases downwards.

    The physical boundaries x=800 and y=600 belong to the last cell. Values
    beyond the closed rectangle [0,800] x [0,600] remain offscreen.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Coordinates must be finite [N,2] pixels")
    result = np.full(len(xy), "offscreen", dtype="U16")
    inside = ((xy >= 0) & (xy <= SCREEN_SIZE)).all(axis=1)
    columns = np.minimum((xy[inside, 0] / (800 / 3)).astype(int), 2)
    rows = np.minimum((xy[inside, 1] / 200).astype(int), 2)
    names = np.asarray([[f"{a}_{b}" for b in ("left", "center", "right")]
                        for a in ("top", "middle", "bottom")])
    result[inside] = names[rows, columns]
    return result


def _power_floor(features, supplied=None, *, weights=None, feature="bandpower"):
    if supplied is not None:
        if not np.isfinite(supplied) or supplied <= 0:
            raise ValueError("Power floor must be finite and positive")
        return float(supplied)
    values = _numeric(features[feature])
    # Rows outside the reference (e.g. the opposite real-reference half) must
    # not influence its floor. Multiplicity changes moments, not this tiny
    # numerical floor; only the support of positive reference weights is used.
    values = values[_weights(weights, len(values)) > 0]
    positive = values[values > 0]
    return max(float(np.median(positive)) * 1e-12 if positive.size else 0.0,
               np.finfo(float).tiny)


def _compare_moments(r, f, mean_valid):
    delta = f["mean"][mean_valid] - r["mean"][mean_valid]
    rv, fv = r["variance"][mean_valid], f["variance"][mean_valid]
    valid = rv > 1e-12
    ratios = fv[valid] / rv[valid]
    return {"mean_mae": float(np.mean(np.abs(delta))),
            "mean_rmse": float(np.sqrt(np.mean(delta ** 2))),
            "mean_signed_change": float(np.mean(delta)),
            "real_mean": float(np.mean(r["mean"][mean_valid])),
            "compared_mean": float(np.mean(f["mean"][mean_valid])),
            "pooled_variance_ratio": _ratio(float(np.mean(fv)), float(np.mean(rv))),
            "median_feature_variance_ratio": _number(np.median(ratios)) if ratios.size else None,
            "standardized_mean_rmse": float(np.sqrt(np.mean(delta[valid] ** 2 / rv[valid]))) if valid.any() else None,
            "valid_variance_features": int(valid.sum()), "total_features": int(mean_valid.size)}


def _feature_comparison(real, fake, rw, fw):
    if real.shape[1:] != fake.shape[1:]:
        raise ValueError("Real and synthetic feature shapes do not agree")
    r, f = weighted_moments(real, rw), weighted_moments(fake, fw)
    return _compare_moments(r, f, np.ones(real.shape[1:], dtype=bool))


def _valid_feature_comparison(real, fake, rw, fw, real_valid, fake_valid):
    """Per-feature valid-row weighting; undefined lag correlations stay absent."""
    if real.shape[1:] != fake.shape[1:]:
        raise ValueError("Real and synthetic feature shapes do not agree")
    def moments(values, weights, valid):
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != values.shape:
            raise ValueError("Feature validity shape differs from feature values")
        weighted = valid * weights.reshape((-1,) + (1,) * (values.ndim - 1))
        total = weighted.sum(axis=0)
        mean = np.divide((values * weighted).sum(axis=0), total,
                         out=np.zeros_like(total), where=total > 0)
        variance = np.divide(((values - mean) ** 2 * weighted).sum(axis=0), total,
                             out=np.zeros_like(total), where=total > 0)
        return {"mean": mean, "variance": variance, "valid_weight": total}
    r, f = moments(real, rw, real_valid), moments(fake, fw, fake_valid)
    common = (r['valid_weight'] > 0) & (f['valid_weight'] > 0)
    if not common.any():
        return {"available": False, "reason": "No feature has positive valid weight in both sets",
                "valid_mean_features": 0, "total_features": int(common.size)}
    result = _compare_moments(r, f, common)
    result.update(available=True, valid_mean_features=int(common.sum()),
        validity_policy="Each feature uses its own valid positively weighted rows; no zero placeholders",
        real_valid_weight_range=[float(r['valid_weight'][common].min()), float(r['valid_weight'][common].max())],
        compared_valid_weight_range=[float(f['valid_weight'][common].min()), float(f['valid_weight'][common].max())])
    return result


def compare_feature_sets(real, compared, *, real_weights=None, compared_weights=None,
                         power_floor=None, psd_power_floor=None):
    """JSON-ready distribution comparison of two possibly unequal row sets.

    All bandpower comparisons use dB features with one shared real-derived
    floor. PSD compares dB of weighted mean power per channel/bin and uses a
    separate real PSD floor in power/Hz units. Its shape contrast removes the
    mean log-power difference across bins per channel (geometric-mean scaling),
    not the historical integrated-power normalization. Dispersions
    are descriptive within the supplied group; a global call includes between
    person/condition differences. This is never a waveform reconstruction loss.
    """
    nr, nf = len(real["mean"]), len(compared["mean"])
    rw, fw = _weights(real_weights, nr), _weights(compared_weights, nf)
    floor = _power_floor(real, power_floor, weights=rw)
    result = {"real_rows": int(np.count_nonzero(rw)), "compared_rows": int(np.count_nonzero(fw)),
              "real_weight_sum": float(rw.sum()), "compared_weight_sum": float(fw.sum()),
              "power_floor": floor, "bandpower_floor_original_units_squared": floor, "features": {}}
    for name in FEATURE_NAMES:
        if name not in real or name not in compared:
            continue
        r, f = _numeric(real[name]), _numeric(compared[name])
        if len(r) != nr or len(f) != nf:
            raise ValueError("Feature caches have inconsistent row counts")
        if name == "bandpower":
            if np.any(r < 0) or np.any(f < 0):
                raise ValueError("Band power must be nonnegative")
            r, f = 10 * np.log10(np.maximum(r, floor)), 10 * np.log10(np.maximum(f, floor))
        if name == "autocorrelation" and "autocorrelation_valid" in real and "autocorrelation_valid" in compared:
            result["features"][name] = _valid_feature_comparison(r, f, rw, fw,
                real["autocorrelation_valid"], compared["autocorrelation_valid"])
            continue
        result["features"][name] = _feature_comparison(r, f, rw, fw)
    if "psd" in real and "psd" in compared:
        r, f = _numeric(real["psd"]), _numeric(compared["psd"])
        if r.shape[1:] != f.shape[1:] or np.any(r < 0) or np.any(f < 0):
            raise ValueError("Incompatible/nonnegative PSD features required")
        psd_floor = _power_floor(real, psd_power_floor, weights=rw, feature="psd")
        rlog = 10 * np.log10(np.maximum(weighted_moments(r, rw)["mean"], psd_floor))
        flog = 10 * np.log10(np.maximum(weighted_moments(f, fw)["mean"], psd_floor))
        difference = flog - rlog
        result["psd_rmse_db"] = float(np.sqrt(np.mean(difference ** 2)))
        result["psd_shape_rmse_db"] = float(np.sqrt(np.mean((difference - difference.mean(axis=-1, keepdims=True)) ** 2)))
        result["psd_floor_original_units_squared_per_hz"] = psd_floor
        result["psd_shape_definition"] = "RMSE of per-channel bin-centered log-power difference; not integrated-power-normalized historical PSD shape"
    return result


def _center_person(values, subjects, weights):
    result = values.copy()
    for subject in np.unique(subjects):
        rows = subjects == subject
        if weights[rows].sum() > 0:
            result[rows] -= np.average(values[rows], axis=0, weights=weights[rows])
    return result


def conditional_gaze_statistics(features, xy, subjects, *, weights=None, power_floor=None):
    """Arrays of within-person correlations and univariate slopes per x/y.

    Returns each feature's arrays [2, flattened_feature_count]. Weighted
    within-person centering removes person-level offsets, not gaze confounding
    between x and y. Slopes are feature units/pixel (dB/pixel for band power),
    not multivariate regression coefficients or causal effects.
    """
    xy = _numeric(xy)
    subjects = np.asarray(subjects)
    n = len(xy)
    if xy.shape != (n, 2) or subjects.shape != (n,):
        raise ValueError("Need coordinates [N,2] and subject labels [N]")
    w = _weights(weights, n)
    floor = _power_floor(features, power_floor, weights=w)
    yc = _center_person(xy, subjects, w)
    yvar = np.sum(w[:, None] * yc * yc, axis=0)
    result = {}
    for name in ("mean", "std", "bandpower"):
        x = _numeric(features[name]).reshape(n, -1)
        if name == "bandpower":
            if np.any(x < 0):
                raise ValueError("Band power must be nonnegative")
            x = 10 * np.log10(np.maximum(x, floor))
        xc = _center_person(x, subjects, w)
        xvar = np.sum(w[:, None] * xc * xc, axis=0)
        cov = (yc * w[:, None]).T @ xc
        denominator = np.sqrt(yvar[:, None] * xvar[None, :])
        valid = denominator > 1e-12
        correlation = np.zeros(cov.shape)
        np.divide(cov, denominator, out=correlation, where=valid)
        slope_valid = np.broadcast_to(yvar[:, None] > 1e-12, cov.shape).copy()
        slope = np.zeros(cov.shape)
        np.divide(cov, yvar[:, None], out=slope, where=slope_valid)
        result[name] = {"correlation": np.clip(correlation, -1, 1), "valid": valid,
                        "slope": slope, "slope_valid": slope_valid}
    return result


def compare_conditional_gaze(real, compared, real_xy, compared_xy, real_subjects,
                             compared_subjects, *, real_weights=None,
                             compared_weights=None, power_floor=None):
    """JSON-ready per-axis comparison of within-person gaze associations."""
    floor = _power_floor(real, power_floor, weights=real_weights)
    r = conditional_gaze_statistics(real, real_xy, real_subjects, weights=real_weights, power_floor=floor)
    f = conditional_gaze_statistics(compared, compared_xy, compared_subjects, weights=compared_weights, power_floor=floor)
    result = {}
    for name in r:
        result[name] = {}
        for axis, label in enumerate(("x", "y")):
            a, b = r[name], f[name]
            valid = a["valid"][axis] & b["valid"][axis]
            slope_valid = a["slope_valid"][axis] & b["slope_valid"][axis]
            rc, fc = a["correlation"][axis, valid], b["correlation"][axis, valid]
            delta = b["slope"][axis, slope_valid] - a["slope"][axis, slope_valid]
            result[name][label] = {
                "valid_features": int(valid.sum()),
                "correlation_mae": float(np.mean(np.abs(fc - rc))) if valid.any() else None,
                "real_mean_absolute_correlation": float(np.mean(np.abs(rc))) if valid.any() else None,
                "compared_mean_absolute_correlation": float(np.mean(np.abs(fc))) if valid.any() else None,
                "slope_valid_features": int(slope_valid.sum()),
                "slope_mae_per_pixel": float(np.mean(np.abs(delta))) if delta.size else None,
                "slope_rmse_per_pixel": float(np.sqrt(np.mean(delta ** 2))) if delta.size else None,
            }
    return result


def _subset(features, rows):
    return {k: np.asarray(v)[rows] for k, v in features.items()
            if isinstance(v, np.ndarray) and v.ndim and len(v) == len(features["mean"])}


def grouped_comparison(real, compared, real_xy, compared_xy, real_subjects,
                       compared_subjects, *, real_weights=None, compared_weights=None,
                       minimum_rows=5, include_gaze=True):
    """Global/person/screen-cell/person-cell summaries using one real power floor.

    Groups below minimum_rows are retained with counts and ``available=False``.
    Explicit row weights can match subject/gaze distributions; the function
    never estimates importance weights itself. Matrix metrics are handled by
    the caller's streaming accumulators, not by this feature-cache helper.
    """
    if minimum_rows < 1:
        raise ValueError("minimum_rows must be positive")
    rs, fs = np.asarray(real_subjects), np.asarray(compared_subjects)
    rxy, fxy = np.asarray(real_xy), np.asarray(compared_xy)
    rg, fg = screen_grid(rxy), screen_grid(fxy)
    if rs.shape != (len(rxy),) or fs.shape != (len(fxy),):
        raise ValueError("Subject and gaze row counts differ")
    rw, fw = _weights(real_weights, len(rs)), _weights(compared_weights, len(fs))
    floor = _power_floor(real, weights=rw)
    psd_floor = _power_floor(real, weights=rw, feature="psd") if "psd" in real else None

    def comparison(rmask, fmask):
        nr, nf = int(np.count_nonzero(rmask & (rw > 0))), int(np.count_nonzero(fmask & (fw > 0)))
        if min(nr, nf) < minimum_rows:
            return {"available": False, "real_rows": nr, "compared_rows": nf,
                    "reason": "Too few positively weighted rows"}
        rpart, fpart = _subset(real, rmask), _subset(compared, fmask)
        value = compare_feature_sets(rpart, fpart, real_weights=rw[rmask], compared_weights=fw[fmask],
                                     power_floor=floor, psd_power_floor=psd_floor)
        value["available"] = True
        if include_gaze:
            value["gaze"] = compare_conditional_gaze(
                rpart, fpart, rxy[rmask], fxy[fmask], rs[rmask], fs[fmask],
                real_weights=rw[rmask], compared_weights=fw[fmask], power_floor=floor)
        return value

    subjects = np.union1d(rs, fs)
    grids = np.union1d(rg, fg)
    return {"definitions": {"screen_pixels": [800, 600], "y_increases_downward": True,
                             "minimum_rows": minimum_rows, "power_floor": floor,
                             "psd_floor_original_units_squared_per_hz": psd_floor,
                             "gaze_slopes": "Within-person univariate associations, not causal coefficients"},
            "global": comparison(np.ones(len(rs), bool), np.ones(len(fs), bool)),
            "per_subject": {str(s): comparison(rs == s, fs == s) for s in subjects},
            "per_grid": {str(g): comparison(rg == g, fg == g) for g in grids},
            "per_subject_grid": {str(s): {str(g): comparison((rs == s) & (rg == g), (fs == s) & (fg == g))
                                           for g in grids if np.any((rs == s) & (rg == g)) or np.any((fs == s) & (fg == g))}
                                  for s in subjects}}


def matched_real_halves(xy, subjects, *, recording_groups=None, seed=20261130):
    """Split observed real rows into two descriptive reference panels.

    Without recording groups, split randomly within person x 9-grid strata.
    With groups, assign whole (person, recording_group) blocks greedily to
    balance grid counts; never split a block. Sparse persons/strata may lack a
    matching half and are explicitly reported. No claim of independence is
    implied by an ordinary random row split.
    """
    subjects = np.asarray(subjects)
    grids = screen_grid(xy)
    if subjects.shape != grids.shape:
        raise ValueError("Subject and coordinate row counts differ")
    rng = np.random.default_rng(seed)
    left, right = [], []
    group_array = None if recording_groups is None else np.asarray(recording_groups)
    if group_array is not None and group_array.shape != subjects.shape:
        raise ValueError("Recording group labels must match the rows")
    for subject in np.unique(subjects):
        rows = np.flatnonzero(subjects == subject)
        if group_array is None:
            for grid in np.unique(grids[rows]):
                selected = rng.permutation(rows[grids[rows] == grid])
                left.extend(selected[::2].tolist())
                right.extend(selected[1::2].tolist())
        else:
            grid_names = np.unique(grids[rows])
            blocks = [rows[group_array[rows] == group] for group in rng.permutation(np.unique(group_array[rows]))]
            blocks.sort(key=len, reverse=True)
            totals = np.asarray([np.sum(grids[rows] == g) for g in grid_names], dtype=float)
            balance = np.zeros(len(grid_names))
            for block in blocks:
                counts = np.asarray([np.sum(grids[block] == g) for g in grid_names])
                plus = np.sum((balance + counts) ** 2 / np.maximum(totals, 1))
                minus = np.sum((balance - counts) ** 2 / np.maximum(totals, 1))
                if plus <= minus:
                    left.extend(block.tolist())
                    balance += counts
                else:
                    right.extend(block.tolist())
                    balance -= counts
    left, right = np.sort(left).astype(np.int64), np.sort(right).astype(np.int64)
    strata = []
    for subject in np.unique(subjects):
        for grid in np.unique(grids[subjects == subject]):
            nl = int(np.sum((subjects[left] == subject) & (grids[left] == grid)))
            nr = int(np.sum((subjects[right] == subject) & (grids[right] == grid)))
            strata.append({"subject": str(subject), "grid": str(grid), "left_rows": nl,
                           "right_rows": nr, "both_present": bool(nl and nr)})
    return {"left_indices": left, "right_indices": right, "strata": strata,
            "mode": "recording_group_block_split" if group_array is not None else "row_split_within_person_grid",
            "recording_groups_preserved": group_array is not None,
            "independence_claim": False}


def repeated_condition_report(features, condition_ids, *, xy=None, subjects=None):
    """Compare each repeated condition to its first generated row.

    For 13,793 rows/9,656 unique conditions this gives 4,137 comparisons, not
    all pair combinations. Distances are descriptive same-condition diversity,
    not distances from a paired real target. Exact hash equality is reported
    separately from feature similarity.
    """
    ids = np.asarray(condition_ids)
    n = len(features["mean"])
    if ids.shape != (n,):
        raise ValueError("Condition IDs must match feature rows")
    first = {}
    reference, repeated = [], []
    for index, value in enumerate(ids.tolist()):
        if value in first:
            reference.append(first[value])
            repeated.append(index)
        else:
            first[value] = index
    a, b = np.asarray(reference, dtype=int), np.asarray(repeated, dtype=int)
    for values, name in [(xy, "gaze"), (subjects, "subject")]:
        if values is not None:
            values = np.asarray(values)
            if len(values) != n or (len(a) and not np.array_equal(values[a], values[b])):
                raise ValueError(f"Repeated condition IDs disagree on {name}")
    result = {"rows": n, "unique_conditions": len(first), "repeat_pairs": len(a),
              "pairing": "Each repeat versus first row of the same source condition", "features": {}}
    if not len(a):
        result["exact_waveform_repeat_count"] = 0 if "waveform_sha256" in features else None
        return result
    if "waveform_sha256" in features:
        hashes = np.asarray(features["waveform_sha256"])
        result["exact_waveform_repeat_count"] = int(np.sum(hashes[a] == hashes[b]))
    else:
        result["exact_waveform_repeat_count"] = None
    floor = _power_floor(features)
    for name in FEATURE_NAMES:
        if name not in features or name == "autocorrelation":
            continue
        values = _numeric(features[name]).reshape(n, -1)
        if name == "bandpower":
            values = 10 * np.log10(np.maximum(values, floor))
        distance = np.sqrt(np.mean((values[a] - values[b]) ** 2, axis=1))
        result["features"][name] = {"mean_pair_feature_rmse": float(distance.mean()),
                                   "pair_feature_rmse_q05_q50_q95": np.quantile(distance, [0.05, 0.50, 0.95]).tolist()}
    return result
