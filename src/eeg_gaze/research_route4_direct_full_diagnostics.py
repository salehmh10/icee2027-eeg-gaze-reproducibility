"""Route4 v2 signal-summary controls, invoked explicitly by the manual queue."""
from __future__ import annotations

import numpy as np

from .regression_metrics import regression_metrics
from .research_route4_direct_full_common import (FLAGS, canonical_hash, config_path, digest, freeze_json,
                                    load_prepared, read_json, require, route_dir)
from .research_routes_data import open_views


def features(eeg, kind):
    values = np.asarray(eeg, dtype=np.float64)
    if kind == 'temporal_mean':
        return values.mean(axis=1)
    if kind == 'mean_std_rms':
        return np.concatenate((values.mean(axis=1), values.std(axis=1),
                               np.sqrt(np.mean(values**2, axis=1))))
    require(kind == 'low_frequency_band_means', 'Unregistered signal diagnostic')
    # One-second windows give 1 Hz bins: this is a signal-summary control,
    # not a claim to resolve sub-Hz dynamics or reconstruct lost DC content.
    frequencies = np.fft.rfftfreq(values.shape[1], 1 / 500.0)
    power = np.abs(np.fft.rfft(values, axis=1))**2 / values.shape[1]**2
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 41)]
    band_values = [np.log1p(power[:, (frequencies >= lo) & (frequencies < hi)].mean(axis=1))
                   for lo, hi in bands]
    return np.concatenate([values.mean(axis=1), *band_values])


def run_diagnostics():
    config = read_json(config_path('route4'))
    prepared = load_prepared('route4')
    train, validation = open_views(prepared, 'screen')
    try:
        result = {}
        alpha = config['diagnostics']['ridge_alpha']
        for kind in config['diagnostics']['features']:
            print(f'Signal-summary diagnostic: {kind}', flush=True)
            fit_x, fit_y, val_x, val_y = [], [], [], []
            for view, x_out, y_out in ((train, fit_x, fit_y), (validation, val_x, val_y)):
                for index in range(len(view)):
                    eeg, target = view[index]
                    x_out.append(features(eeg, kind))
                    y_out.append(target)
            x, y = np.asarray(fit_x), np.asarray(fit_y, dtype=np.float64)
            vx, vy = np.asarray(val_x), np.asarray(val_y, dtype=np.float64)
            mean, scale, target_mean = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8), y.mean(axis=0)
            x, vx = (x - mean) / scale, (vx - mean) / scale
            coefficients = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (y - target_mean))
            predicted = vx @ coefficients + target_mean
            result[kind] = {'alpha': alpha, 'feature_count': x.shape[1],
                            'validation_metrics': regression_metrics(predicted, vy, pixels_per_mm=2,
                                                                    subject_ids=validation.subject_ids),
                            'fit_state_sha256': canonical_hash([mean.tolist(), scale.tolist(),
                                                               target_mean.tolist(), coefficients.tolist()])}
            print(f'Completed {kind}: coordinate RMSE '
                  f'{result[kind]["validation_metrics"]["coordinate_rmse_mm"]:.3f} mm', flush=True)
        payload = {'status': 'completed', 'route': 'route4', 'kind': 'inner_signal_summary_diagnostics',
                   'prepared_sha256': digest(route_dir('route4') / 'prepared.json'),
                   'config_sha256': digest(config_path('route4')), 'code_sha256': prepared['code_sha256'],
                   'training_partition': prepared['partitions']['inner_fit']['row_binding_sha256'],
                   'validation_partition': prepared['partitions']['inner_validation']['row_binding_sha256'],
                   'results': result, 'interpretation': config['diagnostics']['causal_claim'], **FLAGS}
        freeze_json(route_dir('route4') / 'diagnostics.json', payload)
        return payload
    finally:
        train.close()
        validation.close()
