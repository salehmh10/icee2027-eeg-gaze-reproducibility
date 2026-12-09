"""User-approved post-screen amendment: two models, ten independent full runs.

Selection/summary are metadata-only. Training is a separate explicit manual
action, uses a shared OS lock, and never starts CV, Route4 or test evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import statistics
import time

from . import research_routes_common as legacy
from .research_routes_workflow import checked_records as parent_records
from .research_routes_workflow import aggregate, stats, METRICS
from .research_route1_direct_full_common import (
    BASE, CONFIG, FLAGS, canonical_hash, digest, exclusive_run, freeze_json,
    load_prepared, prepare, read_json, record_binding, require, run_dir,
    source_hashes, verify_run, write_json,
)


def selection_payload():
    config = read_json(CONFIG)
    prepared = load_prepared('route1')
    parent = read_json(legacy.config_path('route1'))
    policy = config['selection']
    names = policy['required_screen_models']
    require(set(names) == set(parent['experiments']) and len(names) == 6
            and policy['source_seeds'] == parent['profiles']['screen']['seeds'] == [11, 22],
            'The complete six-model/two-seed screen is required')
    records, evidence = parent_records('route1', 'screen', names)
    _, paper_evidence = parent_records('route1', 'paper', parent['paper_experiments'])
    # Verify saved source bytes, in addition to legacy run/weight bindings.
    for item in [*evidence, *paper_evidence]:
        directory = legacy.ROOT / item['path']
        record = read_json(directory / 'run.json')
        for relative, expected in record['binding']['code_sha256'].items():
            require(digest(directory / 'source_snapshot' / relative) == expected,
                    'Parent screen/paper snapshot changed')
    means = {name: statistics.mean(r['best_validation_metrics']['mse_px2'] for r in rows)
             for name, rows in records.items()}
    mee = {name: statistics.mean(r['best_validation_metrics']['mean_euclidean_mm'] for r in rows)
           for name, rows in records.items()}
    ranked = sorted(names, key=lambda name: (means[name], name))
    selected = policy['selected_experiments']
    require(selected == ['tcnet_pretrained', 'tcnet_no_tcn']
            and set(selected) == set(ranked[:2])
            and policy['require_top_two_by_mse'] is True,
            'User-selected models no longer match the observed top two screen MSE models')
    require(set(selected) == set(sorted(names, key=lambda name: (mee[name], name))[:2]),
            'Recorded top-two MEE description no longer matches the source evidence')
    require(policy['cv_status'] == 'skipped_by_explicit_user_decision'
            and policy['mandatory_eegvit_reference'] is False, 'Unexpected amended selection policy')
    return {'schema_version': 2, 'status': 'selected_for_direct_full', 'route': 'route1',
            'protocol_id': config['protocol_id'], 'decision_date': config['decision_date'],
            'decision_origin': config['decision_origin'], 'selection_timing': 'after_screen_results',
            'selected_experiments': selected, 'screen_ranking_by_mean_best_mse': ranked,
            'screen_mean_best_mse_px2': means, 'screen_mean_mee_at_best_mse_mm': mee,
            'cv_status': policy['cv_status'], 'cv_scores': None,
            'screen_evidence': evidence, 'paper_reference_evidence': paper_evidence,
            'parent_prepared_sha256': prepared['parent_prepared_sha256'],
            'prepared_sha256': digest(BASE / 'prepared.json'),
            'config_sha256': digest(CONFIG), 'code_sha256': source_hashes('route1'),
            'full_seeds': config['profiles']['full']['seeds'],
            'interpretation': policy['interpretation'], **FLAGS}


def freeze_selection():
    payload = selection_payload()
    freeze_json(BASE / 'selection.json', payload)
    return payload


def verified_selection():
    path = BASE / 'selection.json'
    require(path.is_file(), 'Run the manual v2 training entry point to freeze direct selection first')
    value = read_json(path)
    require(value == selection_payload(), 'Frozen direct-full selection or source evidence changed')
    return value, digest(path)


def training_gate(route, profile, experiment):
    selected, fingerprint = verified_selection()
    require(route == 'route1' and profile == 'full'
            and experiment in selected['selected_experiments'], 'Only the two selected full models are allowed')
    return fingerprint


def full_records():
    selected, fingerprint = verified_selection()
    config = read_json(CONFIG)
    records, evidence, environments = {}, [], set()
    for experiment in selected['selected_experiments']:
        rows = []
        for seed in config['profiles']['full']['seeds']:
            record = verify_run('route1', 'full', experiment, seed)
            require(record['binding']['gate_sha256'] == fingerprint, 'Full selection binding differs')
            rows.append(record)
            evidence.append(record_binding(run_dir('route1', 'full', experiment, seed)))
            environments.add(canonical_hash(record['environment']))
        require(len({r['parameter_count'] for r in rows}) == 1, 'Model capacity changed across seeds')
        records[experiment] = rows
    require(len(evidence) == 10 and len(environments) == 1, 'Expected ten comparable completed full runs')
    return records, evidence


def summary_payload():
    prepared = load_prepared('route1')
    selected, selection_hash = verified_selection()
    config = read_json(CONFIG)
    records, evidence = full_records()
    results = {}
    for experiment, rows in records.items():
        results[experiment] = {
            'parameter_count': rows[0]['parameter_count'], 'seeds': [r['seed'] for r in rows],
            'validation_best': aggregate(rows), 'validation_last': aggregate(rows, checkpoint='last'),
            'macro_published_subject': {metric: stats(r['best_validation_metrics']['macro_subject'][metric]
                                                    for r in rows) for metric in METRICS},
            'stop_epochs': [r['last_complete_epoch'] for r in rows],
            'best_epochs': [r['best_epoch'] for r in rows],
            'epoch_seconds_total': sum(r['elapsed_seconds'] for r in rows)}
    return {'schema_version': 2, 'status': 'completed', 'route': 'route1',
            'protocol_id': config['protocol_id'], 'selected_experiments': selected['selected_experiments'],
            'completed_full_run_count': 10, 'selection_sha256': selection_hash,
            'prepared_sha256': digest(BASE / 'prepared.json'),
            'config_sha256': digest(CONFIG), 'code_sha256': prepared['code_sha256'],
            'cv_status': 'skipped_by_explicit_user_decision', 'cv_scores': None,
            'train_samples': 13793, 'validation_samples': 3009,
            'validation_subjects': prepared['data']['validation_subjects'],
            'screen_selection_evidence': selected['screen_evidence'],
            'full_development': results, 'full_evidence': evidence,
            'reporting': config['reporting'],
            'interpretation': 'Direct full-development comparison after user-directed screen selection. '
                              'Validation selects epochs; these are not independent final-test results. '
                              'No grouped CV was run and no CV winner is claimed.',
            'exact_paper_split_status': 'unverified', **FLAGS}


def summarize():
    value = summary_payload()
    freeze_json(BASE / 'summary.json', value)
    print('Model | Coordinate RMSE (mm) | MEE (mm) | five seeds; best validation MSE', flush=True)
    for name, result in value['full_development'].items():
        rmse = result['validation_best']['coordinate_rmse_mm']
        mee = result['validation_best']['mean_euclidean_mm']
        print(f'{name} | {rmse["mean"]:.3f} +/- {rmse["sd"]:.3f} | '
              f'{mee["mean"]:.3f} +/- {mee["sd"]:.3f}', flush=True)
    print(f'Verified v2 development summary: {BASE / "summary.json"}. Test remains sealed.', flush=True)
    return value


def verify_route_completion():
    """Completion gate for a future versioned Route4 adapter; never fake v1 CV."""
    path = BASE / 'summary.json'
    require(path.is_file(), 'Finish the direct-full v2 summary before the next route')
    value = read_json(path)
    require(value == summary_payload(), 'Direct-full completion evidence changed')
    return value


def _now():
    return datetime.now(timezone.utc)


def _queue_state():
    path = BASE / 'queue_state.json'
    state = read_json(path) if path.exists() else {
        'schema_version': 1, 'config_sha256': digest(CONFIG), 'status': 'idle',
        'last_attempt_finished_utc': None, 'current_job': None}
    require(state.get('schema_version') == 1 and state.get('config_sha256') == digest(CONFIG),
            'Queue state belongs to a different protocol')
    if state['status'] == 'running':
        # A killed process could not record its finish time. Rest conservatively.
        state.update(status='idle', last_attempt_finished_utc=_now().isoformat(),
                     unclean_restart_rest_seconds=300)
        write_json(path, state)
    return state


def _cooldown(state, seconds):
    last = state.get('last_attempt_finished_utc')
    if last is None:
        return
    finished = datetime.fromisoformat(last)
    require(finished.tzinfo is not None, 'Cooldown timestamp must have a timezone')
    remaining = min(seconds, max(0.0, seconds - (_now() - finished).total_seconds()))
    if remaining <= 0:
        return
    state['status'] = 'cooling'
    write_json(BASE / 'queue_state.json', state)
    print(f'Cooling break: {math.ceil(remaining)} seconds remaining. Ctrl+C stops this entire command.', flush=True)
    # Monotonic within an invocation; UTC preserves the remainder on a restart.
    deadline = time.monotonic() + remaining
    while time.monotonic() < deadline:
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))


def main_train(argv=None):
    parser = argparse.ArgumentParser(description='Direct full Route1 v2; two models, five seeds, no CV or test.')
    parser.add_argument('--manual-run', action='store_true', required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--all', action='store_true', help='Run all ten jobs sequentially, then verify and summarize.')
    group.add_argument('--experiment', choices=('tcnet_pretrained', 'tcnet_no_tcn'))
    parser.add_argument('--seed', type=int, choices=(11, 22, 33, 44, 55))
    parser.add_argument('--resume', choices=('auto', 'never'), default='auto')
    parser.add_argument('--restart-empty', action='store_true', help='Explicitly preserve/restart a reviewed zero-epoch attempt.')
    parser.add_argument('--cooling-seconds', type=int, choices=(300,), default=300)
    args = parser.parse_args(argv)
    require((args.experiment is None) == (args.seed is None), 'Specify both experiment and seed, or --all')
    with exclusive_run():
        print('Verifying the frozen development split and v2 source contract...', flush=True)
        prepare()
        print('Verifying all completed screen/paper records, weights and snapshots before freezing the two finalists...', flush=True)
        selected = freeze_selection()
        config = read_json(CONFIG)
        jobs = [(name, seed) for name in selected['selected_experiments']
                for seed in config['profiles']['full']['seeds']]
        if not args.all:
            jobs = [(args.experiment, args.seed)]
        state = _queue_state()
        print('Direct-full v2: tcnet_pretrained + tcnet_no_tcn; original train/validation; CV skipped by user decision.', flush=True)
        print('Each new run starts independently. Completed runs are verified and skipped. Cooling: 300 seconds.', flush=True)
        from .research_route1_direct_full_training import run_job
        for index, (experiment, seed) in enumerate(jobs, 1):
            record_path = run_dir('route1', 'full', experiment, seed) / 'run.json'
            if record_path.exists() and read_json(record_path).get('status') == 'completed':
                verify_run('route1', 'full', experiment, seed)
                print(f'SKIP verified completed [{index}/{len(jobs)}]: {experiment} / seed {seed}', flush=True)
                continue
            _cooldown(state, args.cooling_seconds)
            state.update(status='running', current_job={'experiment': experiment, 'seed': seed},
                         current_attempt_started_utc=_now().isoformat())
            write_json(BASE / 'queue_state.json', state)
            print(f'Full [{index}/{len(jobs)}]: {experiment} / seed {seed}', flush=True)
            try:
                run_job('route1', 'full', experiment, seed,
                        resume=args.resume, restart_empty=args.restart_empty)
            finally:
                state.update(status='idle', last_attempt_finished_utc=_now().isoformat())
                write_json(BASE / 'queue_state.json', state)
        state.update(status='finished', current_job=None)
        write_json(BASE / 'queue_state.json', state)
        if args.all:
            print('All ten full runs are complete; verifying and building the metadata-only summary...', flush=True)
            summarize()
        print('Requested direct-full work finished. No Route4 or test stage starts automatically.', flush=True)


def main_summary(argv=None):
    parser = argparse.ArgumentParser(description='Verify and summarize all ten v2 full runs; no training or inference.')
    parser.add_argument('--manual-run', action='store_true', required=True)
    parser.parse_args(argv)
    with exclusive_run():
        return summarize()
