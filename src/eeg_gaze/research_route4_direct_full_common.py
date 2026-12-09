"""Immutable Route4 direct-full contract, gated by real Route1 v2 completion.

Importing this module performs no preparation, data loading or training.
Original Route1/Route4 sources and completed evidence remain unchanged.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from functools import wraps

from . import research_routes_common as legacy
from . import research_route1_direct_full_common as parent
from .research_routes_common import (
    FLAGS, ROOT, canonical_hash, digest, exclusive_run, freeze_json,
    partition_names, read_json, record_binding, require, snapshot_sources, write_json,
)

CONFIG = ROOT / 'configs/research_route4_direct_full_v2.json'
BASE = ROOT / 'artifacts/research_route4_direct_full_v2'
NEW_SOURCES = (
    'configs/research_route4_direct_full_v2.json',
    'src/eeg_gaze/research_route4_direct_full_common.py',
    'src/eeg_gaze/research_route4_direct_full_training.py',
    'src/eeg_gaze/research_route4_direct_full_diagnostics.py',
    'src/eeg_gaze/research_route4_direct_full_preflight.py',
    'src/eeg_gaze/research_route4_direct_full_workflow.py',
    'scripts/r4_00_direct_full_v2.py',
)
_VERIFICATION_CACHE = None


@contextmanager
def verification_scope():
    """Reuse verified ancestors within one action; discard them at its boundary.

The manual caller holds the shared OS lock. Every training attempt and its
post-run verification use separate scopes, so edits during training are
detected before advancing. This prevents recursive rebuilding of large
parent manifests for every child record while retaining fresh stage checks.
"""
    global _VERIFICATION_CACHE
    previous = _VERIFICATION_CACHE
    if previous is None:
        _VERIFICATION_CACHE = {}
    try:
        yield
    finally:
        _VERIFICATION_CACHE = previous


def cached_verification(function):
    """Memoize pure validation only inside an explicitly bounded scope."""
    @wraps(function)
    def checked(*args, **kwargs):
        cache = _VERIFICATION_CACHE
        if cache is None:
            return function(*args, **kwargs)
        key = (function.__module__, function.__qualname__, args, tuple(sorted(kwargs.items())))
        if key not in cache:
            cache[key] = function(*args, **kwargs)
        return cache[key]
    return checked


def config_path(route='route4'):
    require(route == 'route4', 'This protocol permits Route4 development only')
    return CONFIG


def route_dir(route='route4'):
    config_path(route)
    return BASE


@cached_verification
def source_hashes(route='route4'):
    config_path(route)
    return {**parent.source_hashes('route1'), **legacy.source_hashes('route4'),
            **{name: digest(ROOT / name) for name in NEW_SOURCES}}


@cached_verification
def prepared_payload(route='route4'):
    config = read_json(config_path(route))
    original = read_json(legacy.config_path('route4'))
    require(config['route'] == route and config['reporting']['no_test'] is True
            and config['output_root'] == BASE.relative_to(ROOT).as_posix()
            and config['requires_completed_summary'] == (parent.BASE / 'summary.json').relative_to(ROOT).as_posix(),
            'Invalid direct-full Route4 contract')
    require(set(config['profiles']) == {'screen', 'full'} and config['cooling_seconds'] == 480,
            'Only screen/full with fixed eight-minute cooling are registered')
    for key in ('training', 'model_defaults', 'experiments', 'preprocessing',
                'population_head', 'diagnostics'):
        require(config[key] == original[key], f'Original Route4 {key} changed')
    for profile in ('screen', 'full'):
        require(config['profiles'][profile] == original['profiles'][profile], 'Training budget changed')
    policy = config['selection']
    names = set(config['experiments'])
    require(len(names) == 6 and policy['mandatory_reference'] == 'concat_control'
            and set(policy['candidate_experiments']) == names - {'concat_control'}
            and len(policy['candidate_experiments']) == 5
            and set(policy['required_screen_models']) == names
            and len(policy['required_screen_models']) == 6
            and policy['source_seeds'] == [11, 22]
            and policy['metric'] == 'mean_best_validation_mse_px2'
            and policy['finalist_count'] == 2 and policy['tie_breaker'] == 'experiment_id'
            and policy['execution_order'] == 'lower_mean_screen_best_mse_first_then_id'
            and policy['selection_timing'] == 'before_route4_screen_results'
            and policy['cv_status'] == 'skipped_by_explicit_user_decision',
            'Registered screen selection policy changed')
    check = config['preflight']
    require(check['data'] == 'synthetic_only' and set(check['experiments']) == names
            and len(check['experiments']) == 6 and check['updates_per_experiment'] == 4
            and check['matched_experiments'] == ['concat_control', 'offset_control', 'conditional_gain']
            and all(check[key] is True for key in (
                'record_actual_parameter_counts', 'require_equal_matched_parameter_counts',
                'require_equal_matched_initial_function', 'require_finite_loss_gradients_parameters',
                'no_eeg_or_gaze_archive_access')), 'Synthetic validation policy changed')
    from .research_route1_direct_full_workflow import verify_route_completion
    completed = verify_route_completion()
    require(completed['protocol_id'] == config['requires_completed_protocol']
            and completed['status'] == 'completed' and completed['completed_full_run_count'] == 10,
            'The completed Route1 direct-full protocol is required')
    previous = legacy.load_prepared('route1')
    parts = {name: previous['partitions'][name]
             for name in ('train', 'validation', 'inner_fit', 'inner_validation')}
    require({name: p['sample_count'] for name, p in parts.items()} == {
        'train': 13793, 'validation': 3009, 'inner_fit': 10888, 'inner_validation': 2905},
        'Unexpected development partition sizes')
    for left, right in (('train', 'validation'), ('inner_fit', 'inner_validation')):
        for key in ('indices', 'subject_ids', 'component_ids'):
            require(not set(parts[left][key]) & set(parts[right][key]), 'Development partition overlap')
    require(set(parts['inner_fit']['indices']) | set(parts['inner_validation']['indices'])
            == set(parts['train']['indices']), 'Inner partitions do not cover original training')
    return {'schema_version': 2, 'status': 'prepared', 'route': route,
            'protocol_id': config['protocol_id'], 'data': previous['data'],
            'parent_prepared_sha256': digest(legacy.route_dir('route1') / 'prepared.json'),
            'route1_summary_sha256': digest(parent.BASE / 'summary.json'),
            'config_sha256': digest(CONFIG), 'code_sha256': source_hashes(route),
            'partitions': parts, 'source_components': previous['source_components'],
            'cv_status': policy['cv_status'], 'raw_eeg_decoded': False,
            'target_arrays_decoded': False, **FLAGS}


def prepare(route='route4'):
    value = prepared_payload(route)
    freeze_json(BASE / 'prepared.json', value)
    return value


@cached_verification
def load_prepared(route='route4'):
    path = route_dir(route) / 'prepared.json'
    require(path.is_file(), 'Start through r4_00_direct_full_v2.py --manual-run --all')
    value = read_json(path)
    require(value == prepared_payload(route), 'Route4 preparation, code, data or Route1 evidence changed')
    return value


def verified_assets(route, spec):
    config_path(route)
    require(not spec.get('pretrained', False), 'Route4 uses independent initialization without assets')
    return None, None


def run_dir(route, profile, experiment, seed, fold=None):
    config = read_json(config_path(route))
    require(profile in ('screen', 'full') and fold is None and experiment in config['experiments']
            and isinstance(seed, int) and not isinstance(seed, bool)
            and seed in config['profiles'][profile]['seeds'], 'Unregistered Route4 run identity')
    return BASE / 'runs' / profile / experiment / f'seed_{seed}'


def verify_run(route, profile, experiment, seed, fold=None):
    directory = run_dir(route, profile, experiment, seed, fold)
    record = read_json(directory / 'run.json')
    identity = {'route': route, 'profile': profile, 'experiment': experiment, 'seed': seed, 'fold': fold}
    require(all(record.get(k) == v for k, v in identity.items()) and record.get('status') == 'completed',
            f'Run is incomplete or misplaced: {directory}')
    require(all(record.get(k) is False for k in FLAGS), 'Run violates sealed-test policy')
    binding = record['binding']
    require(all(binding.get(k) == v for k, v in identity.items()), 'Checkpoint run identity differs')
    config, prepared = read_json(CONFIG), load_prepared(route)
    train_name, val_name = partition_names(profile, fold)
    settings = {**config['training'], **config['profiles'][profile]}
    require(record['settings'] == binding['settings'] == settings, 'Training settings changed')
    require(record['environment'] == binding['environment']
            and record['environment']['amp'] == settings['amp'], 'Environment binding differs')
    require(binding['fit_partition_sha256'] == prepared['partitions'][train_name]['row_binding_sha256']
            and binding['validation_partition_sha256'] == prepared['partitions'][val_name]['row_binding_sha256'],
            'Run partition bindings changed')
    require(record['train_samples'] == prepared['partitions'][train_name]['sample_count']
            and record['validation_samples'] == prepared['partitions'][val_name]['sample_count'],
            'Run sample counts changed')
    require(binding['code_sha256'] == source_hashes(route)
            and binding['config_sha256'] == digest(CONFIG)
            and binding['prepared_sha256'] == digest(BASE / 'prepared.json'), 'Run provenance changed')
    for kind in ('best', 'last'):
        require(digest(directory / f'{kind}.pt') == record[f'{kind}_checkpoint_sha256'],
                f'Checkpoint bytes changed: {directory}/{kind}.pt')
    require(digest(directory / 'transform.json') == binding['transform_sha256'], 'Transform changed')
    require(binding['assets_sha256'] is None, 'Route4 must not use pretrained assets')
    history, epoch = record['history'], record['last_complete_epoch']
    require(1 <= epoch <= settings['max_epochs']
            and [r['epoch'] for r in history] == list(range(1, epoch + 1)), 'Incomplete epoch history')
    best = record['best_epoch']
    require(1 <= best <= epoch and history[best - 1]['validation_metrics'] == record['best_validation_metrics'],
            'Best-checkpoint metrics do not match history')
    running_best, stale, first_best = math.inf, 0, None
    for row in history:
        metrics, value = row['validation_metrics'], row['validation_metrics']['mse_px2']
        require(math.isfinite(value) and value >= 0 and math.isfinite(row['train_mse_px2'])
                and row['training_samples_seen'] == record['train_samples']
                and metrics['sample_count'] == record['validation_samples'], 'Invalid epoch evidence')
        require(math.isclose(metrics['coordinate_rmse_mm'], math.sqrt(value) / 2, rel_tol=1e-10, abs_tol=1e-10),
                'RMSE and MSE disagree')
        if value < running_best:
            running_best, stale, first_best = value, 0, row['epoch']
        else:
            stale += 1
        require(not (stale >= settings['patience'] and row['epoch'] < epoch),
                'Run continued past registered early stopping')
    require(first_best == best and running_best == record['best_validation_mse']
            and record['stale_epochs'] == stale, 'Best epoch/stopping history disagrees')
    require(record['last_epoch_validation_metrics'] == history[-1]['validation_metrics'],
            'Last epoch metrics differ')
    require(epoch == settings['max_epochs'] or stale >= settings['patience'],
            'Run marked complete before its stopping rule')
    for relative, expected in binding['code_sha256'].items():
        require(digest(directory / 'source_snapshot' / relative) == expected, 'Saved source snapshot changed')
    from .research_route4_direct_full_workflow import training_gate
    require(binding['gate_sha256'] == training_gate(route, profile, experiment), 'Run gate evidence changed')
    from .research_route4_direct_full_preflight import verify_preflight
    proof = verify_preflight()
    require(record['environment'] == proof['environment'], 'Run environment differs from preflight')
    require(record['parameter_count'] == proof['parameter_counts'][experiment]
            and record['model_design']['variant'] == config['experiments'][experiment]['variant'],
            'Actual model identity/capacity differs from synthetic preflight')
    return record
