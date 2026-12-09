"""Explicit, distinct gaze regression metrics in pixels and millimetres."""
from __future__ import annotations

import numpy as np


def _metrics(predicted_xy, true_xy, pixels_per_mm):
    error = predicted_xy-true_xy
    squared = np.square(error)
    per_axis = np.sqrt(np.mean(squared, axis=0))
    radial_squared = np.sum(squared, axis=1)
    pixel = {'mse_px2': float(np.mean(squared)),
             'rmse_x_px': float(per_axis[0]), 'rmse_y_px': float(per_axis[1]),
             'coordinate_rmse_px': float(np.sqrt(np.mean(squared))),
             'radial_rmse_px': float(np.sqrt(np.mean(radial_squared))),
             'mean_euclidean_px': float(np.mean(np.sqrt(radial_squared)))}
    converted = {key.replace('_px2', '_mm2') if key.endswith('_px2') else key.replace('_px', '_mm'):
                 value/(pixels_per_mm**2 if key.endswith('_px2') else pixels_per_mm)
                 for key, value in pixel.items()}
    return {**pixel, **converted}


def regression_metrics(predicted_xy, true_xy, *, pixels_per_mm=2.0, subject_ids=None):
    """Return sample-weighted metrics and optional equal-subject macro metrics.

    MSE averages over both N and the two coordinate axes. Radial RMSE is
    sqrt(mean(dx**2 + dy**2)); mean Euclidean is mean(sqrt(dx**2 + dy**2)).
    These are different statistics. Coordinates supplied to this function are
    pixels; 2 pixels/mm is explicit and can be changed for a different display.
    A macro score averages each subject's metric, not predictions or errors.
    """
    predicted, target = np.asarray(predicted_xy, dtype=np.float64), np.asarray(true_xy, dtype=np.float64)
    if predicted.ndim != 2 or predicted.shape[1:] != (2,) or predicted.shape != target.shape or len(predicted) == 0:
        raise ValueError('Expected nonempty matching N x 2 predicted and true pixel coordinates')
    if not np.isfinite(predicted).all() or not np.isfinite(target).all():
        raise ValueError('Predictions and targets must be finite')
    if isinstance(pixels_per_mm, (bool, np.bool_)) or not np.isfinite(pixels_per_mm) or pixels_per_mm <= 0:
        raise ValueError('pixels_per_mm must be finite and positive')
    scale = float(pixels_per_mm)
    pooled = _metrics(predicted, target, scale)
    result = {'sample_count': len(predicted), 'pixels_per_mm': scale, **pooled}
    if subject_ids is not None:
        ids = tuple(subject_ids)
        if len(ids) != len(predicted) or not all(isinstance(s, str) and s for s in ids):
            raise ValueError('Supply one nonempty published subject ID per sample')
        identities = np.asarray(ids)
        per_subject = {}
        for subject in sorted(set(ids)):
            selected = identities == subject
            per_subject[subject] = {'sample_count': int(np.sum(selected)),
                                    **_metrics(predicted[selected], target[selected], scale)}
        result['subject_count'] = len(per_subject)
        result['per_subject'] = per_subject
        result['macro_subject'] = {key: float(np.mean([row[key] for row in per_subject.values()]))
                                   for key in pooled}
    return result
