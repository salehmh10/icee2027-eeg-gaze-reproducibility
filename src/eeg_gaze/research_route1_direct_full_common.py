"""Versioned direct-full contract; original Route1 evidence stays immutable."""
from __future__ import annotations

import math

from . import research_routes_common as legacy
from .research_routes_common import (
    FLAGS, ROOT, canonical_hash, digest, exclusive_run, freeze_json,
    partition_names, read_json, record_binding, require, snapshot_sources,
    write_json,
)

CONFIG = ROOT / 'configs/research_route1_direct_full_v2.json'
BASE = ROOT / 'artifacts/research_route1_direct_full_v2'
NEW_SOURCES = (
    'configs/research_route1_direct_full_v2.json',
    'src/eeg_gaze/research_route1_direct_full_common.py',
    'src/eeg_gaze/research_route1_direct_full_training.py',
    'src/eeg_gaze/research_route1_direct_full_workflow.py',
    'scripts/r1_06_direct_full_v2.py',
    'scripts/r1_07_direct_full_v2_summarize.py',
)


def config_path(route):
    require(route == 'route1', 'This protocol is Route1 full development only')
    return CONFIG


def route_dir(route):
    config_path(route)
    return BASE


def source_hashes(route):
    config_path(route)
    return {**legacy.source_hashes('route1'),
            **{name: digest(ROOT / name) for name in NEW_SOURCES}}


def prepared_payload(route='route1'):
    config = read_json(config_path(route))
    previous = legacy.load_prepared('route1')
    require(config['route'] == 'route1' and config['reporting']['no_test'] is True,
            'Invalid direct-full protocol')
    require(set(config['profiles']) == {'full'}
            and set(config['experiments']) == {'tcnet_pretrained', 'tcnet_no_tcn'}
            and config['profiles']['full']['seeds'] == [11, 22, 33, 44, 55]
            and config['profiles']['full']['max_epochs'] == 500
            and config['profiles']['full']['patience'] == 10
            and config['cooling_seconds'] == 300, 'Registered direct-full scope changed')
    parent_config = read_json(legacy.config_path('route1'))
    require(config['training'] == parent_config['training']
            and config['profiles']['full'] == parent_config['profiles']['full']
            and config['preprocessing'] == parent_config['preprocessing'],
            'Full training must retain the established settings and preprocessing')
    for name, spec in config['experiments'].items():
        require(spec == {k: v for k, v in parent_config['experiments'][name].items() if k != 'stage'},
                'Architecture differs from the screened model')
    parts = {name: previous['partitions'][name] for name in ('train', 'validation')}
    require(parts['train']['sample_count'] == 13793 and parts['validation']['sample_count'] == 3009,
            'Unexpected development partition sizes')
    for key in ('indices', 'subject_ids', 'component_ids'):
        require(not set(parts['train'][key]) & set(parts['validation'][key]), 'Partition overlap')
    return {'schema_version': 2, 'status': 'prepared', 'route': route,
            'protocol_id': config['protocol_id'], 'data': previous['data'],
            'parent_prepared_sha256': digest(legacy.route_dir('route1') / 'prepared.json'),
            'config_sha256': digest(CONFIG), 'code_sha256': source_hashes(route),
            'partitions': parts, 'cv_status': 'skipped_by_explicit_user_decision',
            'raw_eeg_decoded': False, 'target_arrays_decoded': False, **FLAGS}


def prepare(route='route1'):
    value = prepared_payload(route)
    freeze_json(route_dir(route) / 'prepared.json', value)
    return value


def load_prepared(route):
    path = route_dir(route) / 'prepared.json'
    require(path.is_file(), 'Start through r1_06_direct_full_v2.py to freeze the new contract')
    value = read_json(path)
    require(value == prepared_payload(route), 'Direct-full preparation/code/data changed')
    return value


def verified_assets(route, spec):
    config_path(route)
    return legacy.verified_assets('route1', spec)


def run_dir(route, profile, experiment, seed, fold=None):
    config = read_json(config_path(route))
    require(profile == 'full' and fold is None and experiment in config['experiments']
            and isinstance(seed, int) and not isinstance(seed, bool)
            and seed in config['profiles']['full']['seeds'], 'Unregistered full run identity')
    return route_dir(route) / 'runs' / 'full' / experiment / f'seed_{seed}'


def verify_run(route, profile, experiment, seed, fold=None):
    directory = run_dir(route, profile, experiment, seed, fold)
    record = read_json(directory / 'run.json')
    identity = {'route': route, 'profile': profile, 'experiment': experiment, 'seed': seed, 'fold': fold}
    require(all(record.get(k) == v for k, v in identity.items()) and record.get('status') == 'completed',
            f'Run is incomplete or misplaced: {directory}')
    require(all(record.get(k) is False for k in FLAGS), 'Run violates sealed-test policy')
    binding = record['binding']
    require(all(binding.get(k) == v for k, v in identity.items()), 'Checkpoint run identity differs')
    config = read_json(config_path(route))
    prepared = load_prepared(route)
    train_name, val_name = partition_names(profile, fold)
    expected_settings = {**config['training'], **config['profiles'][profile]}
    require(record['settings'] == binding['settings'] == expected_settings, 'Training settings changed')
    require(record['environment'] == binding['environment']
            and record['environment']['amp'] == expected_settings['amp'], 'Environment binding differs')
    require(binding['fit_partition_sha256'] == prepared['partitions'][train_name]['row_binding_sha256']
            and binding['validation_partition_sha256'] == prepared['partitions'][val_name]['row_binding_sha256'],
            'Run partitions differ from preparation')
    require(record['train_samples'] == prepared['partitions'][train_name]['sample_count']
            and record['validation_samples'] == prepared['partitions'][val_name]['sample_count'],
            'Run sample counts differ from preparation')
    require(binding['code_sha256'] == source_hashes(route)
            and binding['config_sha256'] == digest(config_path(route))
            and binding['prepared_sha256'] == digest(route_dir(route) / 'prepared.json'),
            f'Run provenance changed: {directory}')
    for kind in ('best', 'last'):
        require(digest(directory / f'{kind}.pt') == record[f'{kind}_checkpoint_sha256'],
                f'Checkpoint bytes changed: {directory}/{kind}.pt')
    require(digest(directory / 'transform.json') == binding['transform_sha256'], 'Transform changed')
    _, asset_hash = verified_assets(route, read_json(config_path(route))['experiments'][experiment])
    require(binding['assets_sha256'] == asset_hash, 'Run asset binding changed')
    history, epoch = record['history'], record['last_complete_epoch']
    require(1 <= epoch <= expected_settings['max_epochs']
            and [r['epoch'] for r in history] == list(range(1, epoch + 1)),
            'Incomplete epoch history')
    best = record['best_epoch']
    require(1 <= best <= epoch and history[best - 1]['validation_metrics'] == record['best_validation_metrics'],
            'Best-checkpoint metrics do not match history')
    require(math.isfinite(record['best_validation_metrics']['mse_px2']), 'Nonfinite selection score')
    running_best, stale, first_best = math.inf, 0, None
    for row in history:
        metrics = row['validation_metrics']
        value = metrics['mse_px2']
        require(math.isfinite(value) and value >= 0 and math.isfinite(row['train_mse_px2'])
                and row['training_samples_seen'] == record['train_samples']
                and metrics['sample_count'] == record['validation_samples'], 'Invalid epoch evidence')
        require(math.isclose(metrics['coordinate_rmse_mm'], math.sqrt(value) / 2, rel_tol=1e-10, abs_tol=1e-10),
                'Displayed RMSE does not match coordinate MSE')
        if value < running_best:
            running_best, stale, first_best = value, 0, row['epoch']
        else:
            stale += 1
        patience = expected_settings['patience']
        require(not (patience is not None and stale >= patience and row['epoch'] < epoch),
                'Run continued past registered early stopping')
    require(first_best == best and running_best == record['best_validation_mse']
            and record['stale_epochs'] == stale, 'Best epoch/stopping counters disagree with history')
    require(record['last_epoch_validation_metrics'] == history[-1]['validation_metrics'],
            'Last epoch metrics differ')
    require(epoch == expected_settings['max_epochs']
            or (expected_settings['patience'] is not None and stale >= expected_settings['patience']),
            'Run is marked completed before its stopping rule')
    for relative, expected in binding['code_sha256'].items():
        require(digest(directory / 'source_snapshot' / relative) == expected,
                'Saved source snapshot differs from the run binding')
    from .research_route1_direct_full_workflow import verified_selection
    _, gate_hash = verified_selection()
    require(binding['gate_sha256'] == gate_hash, 'Direct-full selection evidence changed')
    return record


