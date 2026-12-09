"""G7 validation using the unchanged 500-case development metrics/caches."""
from pathlib import Path
import numpy as np

from .c_generator_training import _read, _require, _signature
from .c_generator_validation import _cached_npz, _cached_report
from .c_generator_g6_validation import extract_bank_features, write_comparison, COLUMNS
from .c_generator_g5_validation import gaze_moment_diagnostics, _metric_values

PREVIOUS = 'artifacts/c_generator_validation_v1'
HISTORICAL = 'artifacts/c_generator_g6_validation_v1'


def bind_references(root, trained, bind):
    """Only metadata and opaque hashes; no old banks/checkpoints are required."""
    old = _read(root / PREVIOUS / 'manifest.json')
    _require(_signature(old['contract']) == old['signature'], 'Validation manifest changed')
    parent = old['contract']
    for key in ('normalization_sha256', 'split_input_sha256'):
        _require(parent[key] == trained[key], f'Validation provenance differs: {key}')
    bind(f'{PREVIOUS}/manifest.json')
    for name in ('real_panel', 'real_features', 'train_features'):
        meta = _read(root / PREVIOUS / f'{name}.json')
        _require(meta['identity'] == dict(signature=old['signature'], role=name), 'Cache identity differs')
        bind(f'{PREVIOUS}/{name}.json')
        bind(f'{PREVIOUS}/{name}.npz', meta['sha256'])
    prior = _read(root / HISTORICAL / 'manifest.json')
    done = _read(root / HISTORICAL / 'summary.json')
    _require(_signature(prior['contract']) == prior['signature'] == done['signature'] and
             done['status'] == 'completed' and prior['contract']['source_validation_contract'] == parent,
             'Historical comparison uses a different panel/protocol')
    for name in ('manifest.json', 'summary.json'):
        bind(f'{HISTORICAL}/{name}')
    bind(f'{HISTORICAL}/comparison.json', done['artifact_sha256']['comparison.json'])
    return dict(panel=parent['panel'], config=parent['config'],
                initial_noise_sha256=prior['contract']['candidates'][0]['expected_noise_sha256'],
                historical_comparison=f'{HISTORICAL}/comparison.json')


def _npz(path):
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key].copy() for key in stored.files}


def evaluate(root, destination, contract, signature, bank, conditions):
    from threadpoolctl import threadpool_limits
    from .c_generator_validation_metrics import compare_features, novelty_diagnostics
    ref = contract['evaluation_reference']
    panel, config = ref['panel'], ref['config']
    _require(conditions['source_index'].tolist() == panel['source_indices'] and
             conditions['subject_index'].tolist() == panel['subject_indices'], 'Validation row order differs')
    _require(bank['units'] == 'original_archive_eeg_units', 'Expected original EEG units')
    real, train = (_npz(root / PREVIOUS / f'{name}.npz') for name in ('real_features', 'train_features'))
    identity = lambda role: dict(signature=signature, role=role, bank_sha256=bank['eeg_sha256'])
    with threadpool_limits(limits=config['cpu_threads']):
        features = _cached_npz(destination, 'features', identity('features'),
            lambda: extract_bank_features(destination / 'bank/eeg.npy', batch_size=config['feature_batch_size']))
        def calculate():
            xy, subjects = conditions['xy_normalized'], conditions['subject_index']
            groups = np.asarray(panel['bootstrap_component_ids'])
            metrics = compare_features(real, features, xy, subjects, permutations=config['permutations'],
                bootstrap=config['bootstrap'], seed=config['statistics_seed'], bootstrap_groups=groups)
            novelty = novelty_diagnostics(train, real, features, train_subjects=train['subjects'],
                subjects=subjects, train_stimulus=train['stimulus'], stimulus=np.asarray(panel['stimulus_indices']),
                bootstrap=config['bootstrap'], seed=config['statistics_seed'] + 3, bootstrap_groups=groups)
            return dict(id=contract['candidate'], model='g7', epoch=contract['epoch'], sampler='DDIM', steps=250,
                checkpoint_sha256=contract['checkpoint_sha256'], metrics=metrics, novelty=novelty,
                gaze_moments=gaze_moment_diagnostics(real, features, xy, subjects),
                generation_seconds=bank['generation_seconds'], predictor_consistency_evaluated=False)
        report = _cached_report(destination, 'report', identity('report'), calculate)
    rows = [dict(row, historical_result_reused=True)
            for row in _read(root / ref['historical_comparison'])['rows']]
    rows.append(dict(id=contract['candidate'], model='g7', epoch=contract['epoch'], sampler='DDIM', steps=250,
        **_metric_values(report['metrics'], report['gaze_moments']), historical_result_reused=False))
    _require(len({r['id'] for r in rows}) == len(rows) and all(set(r) == set(COLUMNS) for r in rows),
             'Comparison columns/IDs differ')
    write_comparison(destination, rows)
    return report
