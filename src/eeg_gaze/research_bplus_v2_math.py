"""Pure, bounded residual calibration for B+ v2; no data or model loading.

Every learned statistic uses the supplied support rows only. Query features or
predictions are transformed row by row: neither their labels nor their batch
distribution is an input. The numerical baseline fixes nearly inactive feature
scaling; the recording-aware kernels and gate are separate modeling hypotheses.

All methods correct an existing frozen prediction. There is no base-network
optimizer, training loop, clipping of gaze outputs, or global model fitting.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

import numpy as np


METHODS = ('stable_feature_ridge', 'output_rbf', 'feature_rbf',
           'recording_rbf', 'gated_recording_rbf')
DEFAULT_FEATURE_CONFIG = {
    'relative_rms_floor': 1e-3,
    'absolute_rms_floor': 1e-6,
    'inactive_relative_threshold': 1e-6,
    'center': True,
}
DEFAULT_GATE_REGULARIZATION = 0.1


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _matrix(value, name, columns=None):
    raw = np.asarray(value)
    _require(raw.dtype.kind in 'iuf', name + ' must contain real numeric values')
    result = np.asarray(raw, dtype=np.float64)
    _require(result.ndim == 2 and min(result.shape) > 0,
             name + ' must be a nonempty two-dimensional array')
    _require(np.isfinite(result).all(), name + ' must contain finite values')
    if columns is not None:
        _require(result.shape[1] == columns, name + ' has an incorrect column count')
    return result


def _nonnegative(value, name, *, positive=False):
    _require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
             and np.isfinite(value) and (value > 0 if positive else value >= 0),
             name + (' must be a finite positive number' if positive else ' must be finite and nonnegative'))
    return float(value)


def _alphas(values):
    result = [_nonnegative(value, 'alpha') for value in values]
    _require(result and len(set(result)) == len(result), 'alphas must be nonempty and unique')
    return result


def _finite(values, name):
    _require(np.isfinite(values).all(), name + ' overflowed or became nonfinite')
    return values


def _feature_config(config):
    _require(config is None or isinstance(config, Mapping), 'feature config must be a mapping')
    supplied = {} if config is None else dict(config)
    _require(not set(supplied) - set(DEFAULT_FEATURE_CONFIG), 'Unknown feature config field')
    result = {**DEFAULT_FEATURE_CONFIG, **supplied}
    for key in ('relative_rms_floor', 'absolute_rms_floor'):
        result[key] = _nonnegative(result[key], key, positive=True)
    result['inactive_relative_threshold'] = _nonnegative(
        result['inactive_relative_threshold'], 'inactive_relative_threshold')
    _require(result['inactive_relative_threshold'] <= result['relative_rms_floor'],
             'Inactive threshold must not exceed the relative scale floor')
    _require(type(result['center']) is bool, 'center must be Boolean')
    return result


def _rms_columns(values):
    largest = np.max(np.abs(values), axis=0)
    safe = np.where(largest > 0, largest, 1.0)
    return _finite(safe * np.sqrt(np.mean((values / safe) ** 2, axis=0)), 'Support RMS')


def _bound_rows(values):
    """Map each row to z/max(1, ||z||), without a query-batch statistic."""
    if values.shape[1] == 0:
        return np.zeros(values.shape, dtype=np.float64)
    largest = np.max(np.abs(values), axis=1, keepdims=True)
    safe = np.where(largest > 0, largest, 1.0)
    scaled = values / safe
    norm_scaled = np.sqrt(np.sum(scaled * scaled, axis=1, keepdims=True))
    # Dividing twice avoids forming a possibly overflowing unbounded norm.
    needs_bound = largest > np.divide(1.0, norm_scaled,
        out=np.full_like(norm_scaled, np.inf), where=norm_scaled > 0)
    bounded = scaled / np.where(norm_scaled > 0, norm_scaled, 1.0)
    return np.where(needs_bound, bounded, values)


def stable_features(support, query, config=None):
    """Return ``(support_processed, query_processed, metadata)``.

    Scales and the optional mean are computed on support only. A support column
    is retained only if its RMS exceeds both the absolute floor and the relative
    inactivity threshold. Retained RMS values have a larger relative floor.
    Finally each row has L2 norm at most one. Zero active columns are permitted:
    subsequent kernels reduce to an intercept-only personal correction.

    Defaults are fixed design choices, not optimized from the existing results.
    The median of positive support-column RMS values defines the global scale.
    """
    support = _matrix(support, 'support_features')
    query = _matrix(query, 'query_features', support.shape[1])
    settings = _feature_config(config)
    rms = _rms_columns(support)
    positive = rms[rms > 0]
    global_scale = max(float(np.median(positive)) if len(positive) else 0.0,
                       settings['absolute_rms_floor'])
    inactive_threshold = max(settings['absolute_rms_floor'],
                             settings['inactive_relative_threshold'] * global_scale)
    floor = max(settings['absolute_rms_floor'], settings['relative_rms_floor'] * global_scale)
    active = rms > inactive_threshold
    scales = np.maximum(rms[active], floor)
    center = (np.mean(support[:, active], axis=0) if settings['center']
              else np.zeros(int(np.sum(active)), dtype=np.float64))
    support_scaled = _finite((support[:, active] - center) / scales, 'Scaled support features')
    query_scaled = _finite((query[:, active] - center) / scales, 'Scaled query features')
    processed_support = np.ascontiguousarray(_bound_rows(support_scaled))
    processed_query = np.ascontiguousarray(_bound_rows(query_scaled))
    return processed_support, processed_query, {
        'normalization': 'support_only_rms_floor_mask_center_then_independent_row_l2_bound',
        'config': settings,
        'support_rows': len(support), 'input_feature_count': support.shape[1],
        'active_feature_count': int(np.sum(active)), 'active_columns': np.flatnonzero(active).tolist(),
        'dropped_feature_count': int(np.sum(~active)), 'support_rms': rms.tolist(),
        'global_support_scale': global_scale, 'inactive_rms_threshold': inactive_threshold,
        'scale_floor': floor, 'retained_scales': scales.tolist(), 'support_center': center.tolist(),
        'row_l2_bound': 1.0, 'query_statistics_fitted': False,
    }


def _recordings(values, count):
    _require(values is not None, 'Recording-aware calibration requires support recording IDs')
    array = np.asarray(values)
    _require(array.dtype.kind in 'US' and array.shape == (count,),
             'Recording IDs must be a support-aligned string vector')
    array = array.astype(str)
    _require(all(value.strip() for value in array.tolist()), 'Recording IDs must be nonempty')
    identities = sorted(set(array.tolist()))
    _require(len(identities) == 2, 'Exactly two support recordings are required')
    _require(all(np.count_nonzero(array == identity) >= 2 for identity in identities),
             'Each support recording needs at least two rows')
    return array, identities


def _output_geometry(support, query, center, scale):
    center, scale = np.asarray(center, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    _require(center.shape == scale.shape == (2,) and np.isfinite(center).all()
             and np.isfinite(scale).all() and np.all(scale > 0), 'Invalid fixed screen geometry')
    return (_finite((support - center) / scale, 'Normalized support XY'),
            _finite((query - center) / scale, 'Normalized query XY'),
            {'geometry': 'fixed_screen_normalized_base_prediction',
             'screen_center': center.tolist(), 'screen_scale': scale.tolist(),
             'query_statistics_fitted': False})


def _rbf(left, right, bandwidth):
    distance = _finite(np.sum(left * left, axis=1)[:, None]
                       + np.sum(right * right, axis=1)[None, :] - 2.0 * (left @ right.T),
                       'Squared kernel distance')
    np.maximum(distance, 0.0, out=distance)
    return np.exp(-distance / (2.0 * bandwidth * bandwidth))


def _person_kernels(support_pred, query_pred, support_features, query_features,
                    *, method, bandwidth, feature_config, screen_center, screen_scale):
    use_features = method in ('stable_feature_ridge', 'feature_rbf') or (
        method in ('recording_rbf', 'gated_recording_rbf') and support_features is not None)
    if use_features:
        _require(support_features is not None and query_features is not None,
                 'This calibration method needs both support and query features')
        support_z, query_z, transform = stable_features(support_features, query_features, feature_config)
    else:
        support_z, query_z, transform = _output_geometry(
            support_pred, query_pred, screen_center, screen_scale)
    if method == 'stable_feature_ridge':
        person = support_z @ support_z.T + 1.0
        normalizer = float(np.mean(np.diag(person)))
        # Bias and the L2 bound keep this denominator in [1, 2], so trace
        # normalization cannot recreate the near-zero RMS amplification.
        person /= normalizer
        cross = (query_z @ support_z.T + 1.0) / normalizer
        transform['linear_kernel_normalizer'] = normalizer
        transform['linear_kernel_bias'] = 1.0
    else:
        person = _rbf(support_z, support_z, bandwidth)
        cross = _rbf(query_z, support_z, bandwidth)
    return person, cross, transform


def _solve_path(kernel, residual, cross, alphas):
    """One eigendecomposition, all alpha values; no query-label input."""
    kernel = _finite((kernel + kernel.T) * 0.5, 'Support kernel')
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    cutoff = np.finfo(np.float64).eps * len(kernel) * max(float(eigenvalues[-1]), 1.0)
    _require(eigenvalues[0] >= -10.0 * cutoff, 'Support kernel is not numerically PSD')
    eigenvalues = np.maximum(eigenvalues, 0.0)
    projected_residual = eigenvectors.T @ residual
    projected_cross = cross @ eigenvectors
    predictions = {}
    for alpha in alphas:
        denominator = eigenvalues + len(kernel) * alpha
        inverse = np.divide(1.0, denominator, out=np.zeros_like(denominator),
                            where=eigenvalues > cutoff) if alpha == 0 else 1.0 / denominator
        predictions[alpha] = _finite(projected_cross @ (projected_residual * inverse[:, None]),
                                    'Kernel residual correction')
    return predictions, {'solver': 'support_kernel_eigendecomposition',
                         'support_rows': len(kernel),
                         'kernel_effective_rank': int(np.count_nonzero(eigenvalues > cutoff)),
                         'ridge_diagonal': 'support_count * alpha'}


def _gate_weights(support_pred, residual, support_features, recording_ids, identities,
                  alphas, bandwidth, recording_weight, feature_config,
                  gate_regularization, screen_center, screen_scale):
    # Each fold recomputes its transform using only the OTHER recording.
    # Held-out recording labels enter the scalar gate loss only, never its fit.
    corrected = {alpha: np.zeros_like(residual) for alpha in alphas}
    fold_metadata = []
    for held_out in identities:
        train = np.flatnonzero(recording_ids != held_out)
        held = np.flatnonzero(recording_ids == held_out)
        sf = support_features[train] if support_features is not None else None
        qf = support_features[held] if support_features is not None else None
        person, cross, transform = _person_kernels(
            support_pred[train], support_pred[held], sf, qf,
            method='recording_rbf', bandwidth=bandwidth, feature_config=feature_config,
            screen_center=screen_center, screen_scale=screen_scale)
        # All training rows share one recording; the held-out recording shares
        # only the person component, exactly as future query recordings do.
        kernel = person * (1.0 + recording_weight)
        corrections, solver = _solve_path(kernel, residual[train], cross, alphas)
        coverage = np.max(cross, axis=1)
        for alpha in alphas:
            corrected[alpha][held] = corrections[alpha] * coverage[:, None]
        fold_metadata.append({'held_out_recording': held_out, 'training_rows': train.tolist(),
                              'held_out_rows': held.tolist(), 'transform': transform, 'solver': solver})
    row_weights = np.zeros(len(residual), dtype=np.float64)
    for identity in identities:
        selected = recording_ids == identity
        row_weights[selected] = 1.0 / (len(identities) * np.count_nonzero(selected))
    baseline_energy = float(np.sum(row_weights[:, None] * residual * residual))
    weights, evidence = {}, {}
    for alpha in alphas:
        prediction = corrected[alpha]
        cross_energy = float(np.sum(row_weights[:, None] * prediction * residual))
        correction_energy = float(np.sum(row_weights[:, None] * prediction * prediction))
        denominator = correction_energy + gate_regularization * baseline_energy
        weight = (float(np.clip(cross_energy / denominator, 0.0, 1.0))
                  if denominator > 0.0 else 0.0)
        _require(np.isfinite(weight), 'Scalar recording gate became nonfinite')
        weights[alpha] = weight
        evidence[alpha] = {'cross_energy': cross_energy, 'correction_energy': correction_energy,
                           'baseline_residual_energy': baseline_energy,
                           'denominator': denominator, 'zero_correction_fallback': weight == 0.0}
    return weights, {'folds': fold_metadata, 'gate_fit': evidence,
                     'gate_regularization': gate_regularization,
                     'gate_weighting': 'equal_recording_mean_loss_within_the_supplied_K_rows',
                     'gate_objective': 'weighted_error_energy + gamma * baseline_residual_energy * beta^2',
                     'gate_constraint': '0 <= beta <= 1',
                     'coverage': 'maximum_person_RBF_similarity_to_support_per_query_row',
                     'fold_coverage_applied': True, 'extra_labels_used': 0}


def calibrate_path(support_pred, support_true, query_pred, *, method, alphas,
                   support_features=None, query_features=None, recording_ids=None,
                   bandwidth=1.0, recording_weight=1.0, feature_config=None,
                   gate_regularization=DEFAULT_GATE_REGULARIZATION,
                   screen_center=(400.0, 300.0), screen_scale=(800.0, 600.0)):
    """Return pixel predictions for each alpha, plus reproducible metadata.

    ``recording_rbf`` and ``gated_recording_rbf`` use stable frozen features when
    supplied, otherwise fixed screen-normalized base XY. Their training kernel
    is K_person + eta * K_person * same_recording. Cross-kernels to future
    recordings contain K_person only: recording-specific corrections do not
    transfer. The gated variant uses two recording-held-out support folds and
    multiplies the final residual correction by beta * coverage, both in [0,1].

    Stable linear ridge uses a trace-normalized linear kernel plus penalized
    bias. RBF kernels have diagonal one. Alpha is applied as K * alpha to the
    training diagonal. No function accepts query labels or updates the base.
    """
    _require(method in METHODS, 'Unknown B+ v2 calibration method')
    support = _matrix(support_pred, 'support_pred', 2)
    target = _matrix(support_true, 'support_true', 2)
    query = _matrix(query_pred, 'query_pred', 2)
    _require(support.shape == target.shape, 'Support predictions and labels must align')
    regularizations = _alphas(alphas)
    bandwidth = _nonnegative(bandwidth, 'bandwidth', positive=True)
    recording_weight = _nonnegative(recording_weight, 'recording_weight')
    gate_regularization = _nonnegative(gate_regularization, 'gate_regularization')
    _require((support_features is None) == (query_features is None),
             'Supply both support and query features, or neither')
    sf = qf = None
    if support_features is not None:
        sf = _matrix(support_features, 'support_features')
        qf = _matrix(query_features, 'query_features', sf.shape[1])
        _require(len(sf) == len(support) and len(qf) == len(query), 'Feature and prediction rows differ')
    if method in ('stable_feature_ridge', 'feature_rbf'):
        _require(sf is not None, 'Feature calibration requires frozen features')
    records = identities = None
    if method in ('recording_rbf', 'gated_recording_rbf'):
        records, identities = _recordings(recording_ids, len(support))
    person, cross, transform = _person_kernels(
        support, query, sf, qf, method=method, bandwidth=bandwidth,
        feature_config=feature_config, screen_center=screen_center, screen_scale=screen_scale)
    residual = _finite(target - support, 'Support residual')
    kernel = person
    if records is not None:
        same_recording = records[:, None] == records[None, :]
        kernel = person + recording_weight * same_recording * person
    corrections, solver = _solve_path(kernel, residual, cross, regularizations)
    gate_weights = {alpha: 1.0 for alpha in regularizations}
    gate_metadata = None
    coverage = np.ones(len(query), dtype=np.float64)
    if method == 'gated_recording_rbf':
        gate_weights, gate_metadata = _gate_weights(
            support, residual, sf, records, identities, regularizations, bandwidth,
            recording_weight, feature_config, gate_regularization, screen_center, screen_scale)
        coverage = np.max(cross, axis=1)
    predictions = {alpha: _finite(query + gate_weights[alpha] * coverage[:, None] * corrections[alpha],
                                  'Calibrated B+ v2 prediction') for alpha in regularizations}
    return {'predictions': predictions, 'metadata': {
        'method': method, 'alphas': regularizations, 'bandwidth': bandwidth,
        'recording_weight': recording_weight if records is not None else None,
        'support_recording_ids': identities, 'transform': transform, 'solver': solver,
        'gate_weights': gate_weights, 'gate': gate_metadata,
        'kernel': ('stable_trace_normalized_linear_plus_bias' if method == 'stable_feature_ridge'
                   else 'RBF_person_plus_recording_component' if records is not None else 'RBF_person'),
        'unseen_recording_cross_kernel': 'person_only' if records is not None else None,
        'output_units': 'original_screen_pixels', 'backbone_updated': False,
        'query_labels_used': False, 'query_batch_statistics_fitted': False,
        'zero_residual_means_unchanged_base': True,
    }}
