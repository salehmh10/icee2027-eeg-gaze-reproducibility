"""Part A-02: fit the training XY mean and evaluate validation only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from eeg_gaze.data.io import emit, sha256_file, write_json
from eeg_gaze.development_data import PROTOCOL_ID, load_development_split
from eeg_gaze.regression_metrics import regression_metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT.parent/'EEGEYENET DATA'/'Position_task_with_dots_synchronised_min.npz')
    parser.add_argument('--artifacts-dir', type=Path, default=ROOT/'artifacts'/'a0_20261022')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts'/'part_a_development'/'naive_guessing'/'validation_metrics.json')
    args = parser.parse_args(argv)
    started = time.monotonic()
    split_bindings = {name: sha256_file(args.artifacts_dir/name)
                      for name in ('validation.json', 'split_manifest.json', 'split_indices.npz')}
    emit('naive_guessing_training_mean_started', test_evaluated=False)
    with load_development_split(args.archive, args.artifacts_dir, 'train') as train:
        total = np.zeros(2, dtype=np.float64)
        for index in range(len(train)):
            total += train.target_xy(index, dtype=np.float64)
        mean_xy = total/len(train)
        train_count = len(train)
        train_subjects = sorted(set(train.subject_ids), key=lambda subject: int(subject[2:]))
        archive_sha = train.archive_sha256
    emit('naive_guessing_training_mean_fitted', training_samples=train_count, test_evaluated=False)
    with load_development_split(args.archive, args.artifacts_dir, 'validation') as validation:
        targets = np.empty((len(validation), 2), dtype=np.float64)
        for index in range(len(validation)):
            targets[index] = validation.target_xy(index, dtype=np.float64)
        predictions = np.broadcast_to(mean_xy, targets.shape)
        metrics = regression_metrics(predictions, targets, pixels_per_mm=2.0,
                                     subject_ids=validation.subject_ids)
        validation_count = len(validation)
        validation_subjects = sorted(set(validation.subject_ids), key=lambda subject: int(subject[2:]))
    if split_bindings != {name: sha256_file(args.artifacts_dir/name) for name in split_bindings}:
        raise ValueError('Frozen split bindings changed while evaluating the development baseline')
    code_paths = {'a_02_naive_baseline.py': Path(__file__).resolve(),
                  'development_data.py': ROOT/'src'/'eeg_gaze'/'development_data.py',
                  'regression_metrics.py': ROOT/'src'/'eeg_gaze'/'regression_metrics.py'}
    report = {
        'schema_version': '1.0', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'part': 'A', 'model': 'Naive Guessing', 'status': 'completed_validation_only',
        'protocol_id': PROTOCOL_ID, 'require_unambiguous_subject_identity': True,
        'prediction_rule': 'Fixed arithmetic mean of training XY; no validation target used for fitting',
        'mean_train_xy_px': mean_xy.tolist(), 'accumulation_dtype': 'float64',
        'target_dtype': 'float64', 'deterministic': True, 'random_seed': None, 'seed_search': False,
        'sample_counts': {'train': train_count, 'validation': validation_count},
        'subject_ids': {'train': train_subjects, 'validation': validation_subjects},
        'test_evaluated': False, 'test_arrays_accessed': False,
        'metrics': metrics, 'source_archive_sha256': archive_sha,
        'split_validation_sha256': split_bindings['validation.json'],
        'split_artifact_sha256': split_bindings,
        'code_sha256': {name: sha256_file(path) for name, path in code_paths.items()},
        'elapsed_seconds': round(time.monotonic()-started, 2),
    }
    write_json(args.output, report)
    emit('naive_guessing_validation_complete', sample_counts=report['sample_counts'],
         mean_train_xy_px=report['mean_train_xy_px'],
         radial_rmse_mm=metrics['radial_rmse_mm'], mean_euclidean_mm=metrics['mean_euclidean_mm'],
         coordinate_rmse_mm=metrics['coordinate_rmse_mm'],
         macro_mean_euclidean_mm=metrics['macro_subject']['mean_euclidean_mm'],
         test_evaluated=False, output=str(args.output), elapsed_seconds=report['elapsed_seconds'])
    return report


if __name__ == '__main__':
    main()
