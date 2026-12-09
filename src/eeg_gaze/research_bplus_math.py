"""Pure numerical operations for B+ personal calibration.

This module does not load a dataset/checkpoint, perform inference, or run an
experiment. Callers supply support labels and query predictions/features.
There is deliberately no query-label argument. All fits start at zero residual
correction (identity for output calibration), use float64, and do not clip.

The ridge objective is ``mean(sum((X @ W - residual)**2, axis=1)) +
alpha * sum(W**2)``. The intercept is a column of ones and is penalized too;
therefore the equivalent normal equations contain ``K * alpha``. Alpha has
the same interpretation when the support size changes.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral, Real

import numpy as np


OUTPUT_PARAMETER_COUNTS = {'bias': 2, 'axis_affine': 4, 'full_affine': 6}


def _array(value, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be real numeric data (not Boolean, text or complex)')
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f'{name} must contain finite values only')
    return result


def _matrix(value, name, columns=None):
    result = _array(value, name)
    if result.ndim != 2 or not result.shape[0] or not result.shape[1]:
        raise ValueError(f'{name} must be a nonempty two-dimensional array')
    if columns is not None and result.shape[1] != columns:
        raise ValueError(f'{name} must have {columns} columns')
    return result


def _alpha(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < 0):
        raise ValueError('alpha must be a finite nonnegative real scalar')
    return float(value)


def _alphas(values):
    result = [_alpha(value) for value in values]
    if not result or len(set(result)) != len(result):
        raise ValueError('alphas must be nonempty and contain no duplicates')
    return result


def _prediction_inputs(support_pred, support_true, query_pred):
    support = _matrix(support_pred, 'support_pred', 2)
    target = _matrix(support_true, 'support_true', 2)
    query = _matrix(query_pred, 'query_pred', 2)
    if target.shape != support.shape:
        raise ValueError('support_pred and support_true must have the same shape')
    return support, target, query


def _finite_computed(array, name):
    if not np.isfinite(array).all():
        raise ValueError(f'{name} overflowed; check the supplied numeric scale')
    return array


def _ridge_primal(support, target, query, alpha):
    """Small design solve; a minimum-norm solution is used for alpha=0."""
    if alpha == 0:
        weights = np.linalg.lstsq(support, target, rcond=None)[0]
    else:
        gram = _finite_computed(support.T @ support, 'support Gram matrix')
        gram += (len(support) * alpha) * np.eye(support.shape[1])
        right = _finite_computed(support.T @ target, 'ridge right hand side')
        weights = np.linalg.solve(gram, right)
    return _finite_computed(query @ weights, 'ridge prediction')


def calibrate_output(support_pred, support_true, query_pred, method, alpha,
                     screen_center=(400, 300), screen_scale=(800, 600)):
    """Fit a 2/4/6-parameter support-only correction to output coordinates.

    ``bias`` changes only the two intercepts. ``axis_affine`` adds a scale
    correction for each axis. ``full_affine`` allows both axes to contribute
    to both corrections. Coordinates are normalized by fixed screen geometry,
    never by query data. A zero residual map is exactly the base prediction.
    Alpha regularizes changes to the identity, including both intercepts.
    """
    support, target, query = _prediction_inputs(support_pred, support_true, query_pred)
    if method not in OUTPUT_PARAMETER_COUNTS:
        raise ValueError(f'Unknown output method: {method!r}')
    regularization = _alpha(alpha)
    center = _array(screen_center, 'screen_center')
    scale = _array(screen_scale, 'screen_scale')
    if center.shape != (2,) or scale.shape != (2,) or np.any(scale <= 0):
        raise ValueError('screen_center and positive screen_scale must each have two entries')
    normalized_support = _finite_computed((support - center) / scale, 'normalized support')
    normalized_query = _finite_computed((query - center) / scale, 'normalized query')
    residual = _finite_computed((target - support) / scale, 'normalized residual')
    support_one = np.ones((len(support), 1), dtype=np.float64)
    query_one = np.ones((len(query), 1), dtype=np.float64)
    if method == 'bias':
        correction = _ridge_primal(support_one, residual, query_one, regularization)
    elif method == 'axis_affine':
        correction = np.empty_like(query)
        for axis in range(2):
            design = np.column_stack((normalized_support[:, axis], support_one))
            query_design = np.column_stack((normalized_query[:, axis], query_one))
            correction[:, axis] = _ridge_primal(
                design, residual[:, axis], query_design, regularization)
    else:
        design = np.column_stack((normalized_support, support_one))
        query_design = np.column_stack((normalized_query, query_one))
        correction = _ridge_primal(design, residual, query_design, regularization)
    return _finite_computed(query + correction * scale, 'calibrated output')


def _support_rms(features):
    """Stable uncentered per-feature RMS; a zero support column has scale one."""
    largest = np.max(np.abs(features), axis=0)
    safe_largest = np.where(largest > 0, largest, 1.0)
    rms = safe_largest * np.sqrt(np.mean((features / safe_largest) ** 2, axis=0))
    return np.where(rms > 0, rms, 1.0), int(np.count_nonzero(largest == 0))


def calibrate_features_path(support_features, support_pred, support_true,
                            query_features, query_pred, alphas):
    """Compute a residual ridge path with one K-by-K eigendecomposition.

    Feature scale is the per-column RMS of *support only*, without centering.
    Zero columns have scale one. Query rows are independently transformed by
    those stored support scales. Both feature coefficients and intercept have
    zero prior and the same penalty. Residual targets/output remain in pixels.

    Returns ``{'predictions': {float_alpha: Nx2_array}, 'metadata': {...}}``.
    The metadata contains support-only normalization and solver information,
    never query labels. The caller owns subject/recording isolation, alpha
    selection on validation, and the reset between subjects/repeats.
    """
    support, target, query = _prediction_inputs(support_pred, support_true, query_pred)
    features = _matrix(support_features, 'support_features')
    query_features = _matrix(query_features, 'query_features', features.shape[1])
    if len(features) != len(support) or len(query_features) != len(query):
        raise ValueError('feature rows must align with their prediction rows')
    regularizations = _alphas(alphas)
    scales, zero_columns = _support_rms(features)
    design = np.column_stack((features / scales, np.ones(len(support))))
    query_design = np.column_stack((query_features / scales, np.ones(len(query))))
    _finite_computed(query_design, 'normalized query features')
    residual = _finite_computed(target - support, 'support residual')
    gram = _finite_computed(design @ design.T, 'dual Gram matrix')
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    cutoff = np.finfo(np.float64).eps * max(design.shape) * max(float(eigenvalues[-1]), 1.0)
    if eigenvalues[0] < -10 * cutoff:
        raise ValueError('dual Gram matrix is not numerically positive semidefinite')
    eigenvalues = np.maximum(eigenvalues, 0.0)
    projected_target = eigenvectors.T @ residual
    projected_query = _finite_computed((query_design @ design.T) @ eigenvectors,
                                       'projected query features')
    predictions = {}
    for regularization in regularizations:
        denominator = eigenvalues + len(support) * regularization
        inverse = np.zeros_like(denominator)
        if regularization == 0:
            retained = eigenvalues > cutoff
            inverse[retained] = 1.0 / denominator[retained]
        else:
            inverse = 1.0 / denominator
        correction = projected_query @ (projected_target * inverse[:, None])
        predictions[regularization] = _finite_computed(query + correction, 'calibrated features')
    return {
        'predictions': predictions,
        'metadata': {
            'method': 'feature_residual_ridge',
            'solver': 'dual_support_gram_eigendecomposition',
            'objective': 'mean_squared_residual_sum_over_axes_plus_alpha_squared_coefficients',
            'normalization': 'support_only_uncentered_feature_rms',
            'feature_rms': scales.tolist(),
            'zero_support_feature_columns': zero_columns,
            'intercept_penalized': True,
            'support_rows': int(len(support)),
            'feature_count': int(features.shape[1]),
            'coefficient_count': int(2 * (features.shape[1] + 1)),
            'design_rank': int(np.count_nonzero(eigenvalues > cutoff)),
            'alphas': regularizations,
            'clipping': False,
        },
    }


def calibrate_features(support_features, support_pred, support_true,
                       query_features, query_pred, alpha):
    """Convenience wrapper returning the corrected predictions for one alpha."""
    regularization = _alpha(alpha)
    result = calibrate_features_path(support_features, support_pred, support_true,
                                    query_features, query_pred, [regularization])
    return result['predictions'][regularization]


def select_from_scores(scores):
    """Select common and model-specific K from complete validation macro scores.

    Input: ``{model_id: {positive_integer_K: finite_nonnegative_RMSE}}``.
    All models must have the same nonempty K grid. Callers must first verify
    complete validation subject/repeat/seed cells and equal-subject averaging;
    this pure function cannot infer the split or missing upstream cells. Every
    supplied model has equal weight in the common curve. Exact ties choose the
    smaller K. K=0 is a separate baseline, never a calibration-budget candidate.
    """
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError('scores must be a nonempty mapping')
    clean = {}
    grid = None
    for model_id, curve in scores.items():
        if not isinstance(model_id, str) or not model_id:
            raise ValueError('model IDs must be nonempty strings')
        if not isinstance(curve, Mapping) or not curve:
            raise ValueError('each model needs a nonempty K score mapping')
        clean_curve = {}
        for k, value in curve.items():
            if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or k <= 0:
                raise ValueError('candidate K must be a positive integer; keep K=0 separate')
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value) or value < 0):
                raise ValueError('RMSE scores must be finite nonnegative real scalars')
            clean_curve[int(k)] = float(value)
        if grid is None:
            grid = sorted(clean_curve)
        elif sorted(clean_curve) != grid:
            raise ValueError('every model must have exactly the same candidate K grid')
        clean[model_id] = clean_curve
    common_curve = {k: math.fsum(curve[k] for curve in clean.values()) / len(clean) for k in grid}
    return {
        'common_k': min(grid, key=lambda k: (common_curve[k], k)),
        'model_k': {model: min(grid, key=lambda k: (curve[k], k)) for model, curve in clean.items()},
        'common_curve': common_curve,
        'model_count': len(clean),
        'weighting': 'equal_model_weight_after_caller_validation_subject_macro_average',
        'tie_break': 'smaller_k_for_exact_equal_score',
    }
