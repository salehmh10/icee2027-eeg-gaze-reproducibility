"""Pure final-evaluation metrics in original screen coordinates.

No data loading, fitting, inference, clipping or calibration occurs here. The
caller proves row alignment and authorizes the supplied arrays. Existing
ensemble and regression metric sources are reused without modification.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

import numpy as np

from .research_ensemble_scoring import METRIC_KEYS as BASE_METRIC_KEYS
from .research_ensemble_scoring import score_prediction


HIT_THRESHOLDS_MM = (25, 50, 100)
EXTRA_METRIC_KEYS = (
    'r2_variance_weighted', 'r2_percent', 'r2_x', 'r2_y',
    'hit_rate_25mm_percent', 'hit_rate_50mm_percent', 'hit_rate_100mm_percent',
    'mean_angular_error_deg',
)
METRIC_KEYS = (*BASE_METRIC_KEYS, *EXTRA_METRIC_KEYS)
_R2_KEYS = ('r2_variance_weighted', 'r2_percent', 'r2_x', 'r2_y')


def _real_array(values, name):
    original = np.asarray(values)
    if original.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must contain real numeric values, not Boolean/complex/text values')
    result = np.asarray(original, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f'{name} must contain only finite values')
    return result


def _xy(values, name):
    result = _real_array(values, name)
    if result.ndim != 2 or result.shape[1:] != (2,) or len(result) == 0:
        raise ValueError(f'{name} must be a nonempty N x 2 pixel-coordinate array')
    return result


def _positive_scalar(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be a finite positive real scalar')
    return float(value)


def _geometry(geometry, pixels_per_mm):
    if geometry is None:
        return {
            'status': 'unavailable_missing_geometry',
            'reason': 'Angular error requires explicit screen center, pixel scale, '
                      'eye-to-screen distance and eye projection; none is inferred.',
            'geometry': None,
        }
    if not isinstance(geometry, Mapping):
        raise ValueError('geometry must be None or an explicit geometry mapping')
    required = {'screen_center_px', 'pixels_per_mm', 'eye_to_screen_mm', 'eye_projection'}
    if not required <= geometry.keys():
        raise ValueError('geometry requires screen_center_px, pixels_per_mm, '
                         'eye_to_screen_mm and eye_projection')
    center = _real_array(geometry['screen_center_px'], 'geometry.screen_center_px')
    if center.shape != (2,):
        raise ValueError('geometry.screen_center_px must contain exactly x and y')
    scale = _positive_scalar(geometry['pixels_per_mm'], 'geometry.pixels_per_mm')
    distance = _positive_scalar(geometry['eye_to_screen_mm'], 'geometry.eye_to_screen_mm')
    if scale != pixels_per_mm:
        raise ValueError('Geometry and metric pixels_per_mm must match exactly')
    if geometry['eye_projection'] != 'screen_center':
        raise ValueError('Only explicit eye_projection="screen_center" is supported')
    return {
        'status': 'available_nominal_geometry',
        'reason': 'Angle between predicted and target screen-point rays under fixed '
                  'eye projection at screen center; not measured per-sample eye/head geometry.',
        'geometry': {
            'screen_center_px': center.tolist(),
            'pixels_per_mm': scale,
            'eye_to_screen_mm': distance,
            'eye_projection': 'screen_center',
        },
        'formula': 'degrees(atan2(norm(cross(unit_predicted_ray, unit_target_ray)), '
                   'dot(unit_predicted_ray, unit_target_ray)))',
        'ray_definition': '[(x-center_x)/pixels_per_mm, (y-center_y)/pixels_per_mm, eye_to_screen_mm]',
        'nominal_geometry_assumption': True,
    }


def _angles(predicted, target, geometry):
    """Use scaled unit rays to avoid a squared-norm overflow and acos instability."""
    center = np.asarray(geometry['screen_center_px'], dtype=np.float64)

    def unit_rays(points):
        xy_mm = (points - center) / geometry['pixels_per_mm']
        rays = np.column_stack((xy_mm, np.full(len(points), geometry['eye_to_screen_mm'])))
        scaled = rays / np.max(np.abs(rays), axis=1, keepdims=True)
        return scaled / np.sqrt(np.sum(scaled * scaled, axis=1, keepdims=True))

    predicted_ray, target_ray = unit_rays(predicted), unit_rays(target)
    cross = np.cross(predicted_ray, target_ray)
    sine = np.sqrt(np.sum(cross * cross, axis=1))
    cosine = np.sum(predicted_ray * target_ray, axis=1)
    return np.degrees(np.arctan2(sine, cosine))


def _additional_metrics(predicted, target, scale, angular_errors):
    residual = predicted - target
    sse_axis = np.sum(residual * residual, axis=0, dtype=np.float64)
    centered = target - np.mean(target, axis=0, dtype=np.float64)
    sst_axis = np.sum(centered * centered, axis=0, dtype=np.float64)
    total_sst = float(np.sum(sst_axis))
    r2 = None if total_sst == 0.0 else float(1.0 - np.sum(sse_axis) / total_sst)
    result = {
        'r2_variance_weighted': r2,
        'r2_percent': None if r2 is None else 100.0 * r2,
        'r2_x': None if sst_axis[0] == 0.0 else float(1.0 - sse_axis[0] / sst_axis[0]),
        'r2_y': None if sst_axis[1] == 0.0 else float(1.0 - sse_axis[1] / sst_axis[1]),
        'r2_status': 'undefined_zero_target_variance' if r2 is None else 'defined',
        'r2_x_status': 'undefined_zero_target_variance' if sst_axis[0] == 0.0 else 'defined',
        'r2_y_status': 'undefined_zero_target_variance' if sst_axis[1] == 0.0 else 'defined',
        'mean_angular_error_deg': None if angular_errors is None else float(np.mean(angular_errors)),
    }
    radial_mm = np.hypot(residual[:, 0], residual[:, 1]) / scale
    for threshold in HIT_THRESHOLDS_MM:
        result[f'hit_rate_{threshold}mm_percent'] = float(100.0 * np.mean(radial_mm <= threshold))
    return result


def score_final_prediction(predicted_xy, true_xy, subject_ids, pixels_per_mm=2.0, geometry=None):
    """Extend existing pooled, per-subject and macro metrics without changing them.

    R2 is 1 - sum(SSE_x,SSE_y)/sum(SST_x,SST_y), centering target axes
    separately. Both residual axes remain in the numerator even if one target
    axis is constant. Zero total target variance yields null, even for perfect
    predictions. Per-axis zero variance also yields null. R2 is not clipped and
    its percent form is 100*R2, not an accuracy or a hit rate.

    A macro metric is the equal-subject arithmetic mean. If any subject's
    metric is undefined, that macro metric is null; subjects are never silently
    omitted. Hit rates include the threshold boundary. Geometry=None produces
    null angular metrics with an explicit status, never a guessed angle.
    """
    predicted, target = _xy(predicted_xy, 'predicted_xy'), _xy(true_xy, 'true_xy')
    if predicted.shape != target.shape:
        raise ValueError('Predictions and targets must have identical N x 2 shapes')
    if isinstance(subject_ids, (str, bytes)):
        raise ValueError('Supply one nonempty subject ID per sample, not a single string')
    try:
        ids = tuple(subject_ids)
    except TypeError as exc:
        raise ValueError('Supply one nonempty subject ID per sample') from exc
    if len(ids) != len(target) or not all(isinstance(value, str) and value.strip() for value in ids):
        raise ValueError('Supply one nonempty subject ID per sample')
    scale = _positive_scalar(pixels_per_mm, 'pixels_per_mm')
    angular = _geometry(geometry, scale)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        result = score_prediction(predicted, target, ids, pixels_per_mm=scale)
        angles = None if angular['geometry'] is None else _angles(predicted, target, angular['geometry'])
        result.update(_additional_metrics(predicted, target, scale, angles))
        identities = np.asarray(ids)
        for subject, row in result['per_subject'].items():
            selected = identities == subject
            row.update(_additional_metrics(predicted[selected], target[selected], scale,
                                           None if angles is None else angles[selected]))
        undefined_subjects = {}
        for key in EXTRA_METRIC_KEYS:
            missing = [subject for subject, row in result['per_subject'].items() if row[key] is None]
            result['macro_subject'][key] = (
                None if missing else float(np.mean([row[key] for row in result['per_subject'].values()]))
            )
            if missing:
                undefined_subjects[key] = missing
    result['angular_error'] = angular
    result['r2_policy'] = {
        'definition': '1-sum((predicted-target)^2)/sum((target-mean(target,axis=0))^2)',
        'axis_centering': 'Separate target means for x and y; never one flattened-coordinate mean.',
        'constant_axis': 'Its SSE remains in combined R2; its per-axis R2 is null.',
        'zero_total_variance': 'null even for perfect predictions; never replace with zero or one.',
        'negative_values': 'Allowed; r2_percent=100*r2_variance_weighted and is not accuracy.',
    }
    result['hit_rate_policy'] = 'Percent of samples with Euclidean error <= threshold in millimetres.'
    result['macro_subject_policy'] = 'Equal-subject arithmetic mean; null if any subject metric is undefined.'
    result['macro_undefined_subjects'] = undefined_subjects
    return result


def _aggregate_metric(rows, key):
    values = [row[key] for row in rows]
    defined = [value for value in values if value is not None]
    if not all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
               and np.isfinite(value) for value in defined):
        raise ValueError(f'Cannot summarize nonfinite/non-numeric metric {key}')
    complete = len(defined) == len(rows)
    return {
        'mean': float(np.mean(defined)) if complete else None,
        'population_sd': float(np.std(defined, ddof=0)) if complete else None,
        'n': len(rows), 'defined_count': len(defined), 'ddof': 0,
        'status': 'defined' if complete else 'undefined_one_or_more_seeds',
    }


def summarize_seed_metrics(metric_dicts):
    """Summarize individual seed scores, never average their predictions.

    Every input must describe the same samples, subjects, units and geometry.
    The caller additionally binds row identity/checkpoints. Undefined values
    propagate to mean and SD rather than silently dropping a seed.
    """
    rows = list(metric_dicts)
    if not rows or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError('Supply at least one complete final metric dictionary')
    first = rows[0]
    subjects = set(first['per_subject'])
    for row in rows:
        if (row['sample_count'] != first['sample_count']
                or row['pixels_per_mm'] != first['pixels_per_mm']
                or row['subject_count'] != first['subject_count']
                or set(row['per_subject']) != subjects
                or row['angular_error'] != first['angular_error']
                or any(row['per_subject'][subject]['sample_count'] !=
                       first['per_subject'][subject]['sample_count'] for subject in subjects)):
            raise ValueError('Seed metric samples, subjects, scale or geometry differ')
        if (not set(METRIC_KEYS) <= row.keys()
                or not set(METRIC_KEYS) <= row['macro_subject'].keys()
                or any(not set(METRIC_KEYS) <= row['per_subject'][subject].keys() for subject in subjects)):
            raise ValueError('Seed report lacks required final metrics')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        pooled = {key: _aggregate_metric(rows, key) for key in METRIC_KEYS}
        macro = {key: _aggregate_metric([row['macro_subject'] for row in rows], key) for key in METRIC_KEYS}
        per_subject = {
            subject: {
                'sample_count': first['per_subject'][subject]['sample_count'],
                'metrics': {key: _aggregate_metric([row['per_subject'][subject] for row in rows], key)
                            for key in METRIC_KEYS},
            }
            for subject in sorted(subjects)
        }
    return {
        'seed_count': len(rows), 'standard_deviation_ddof': 0,
        'sample_count': first['sample_count'], 'subject_count': first['subject_count'],
        'pixels_per_mm': first['pixels_per_mm'], 'pooled': pooled,
        'macro_subject': macro, 'per_subject': per_subject,
        'angular_error': first['angular_error'],
        'undefined_policy': 'Mean and SD are null if any seed value is undefined; no seed is omitted.',
        'interpretation': 'Mean and population SD of individual seed scores, not scores or '
                          'uncertainty bounds of an averaged prediction ensemble.',
    }
