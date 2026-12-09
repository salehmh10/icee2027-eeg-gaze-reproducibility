"""One explicit manual queue: prepare, synthetic checks, Ridge, 12 screen, 10 full.

Selection is frozen before full development. No CV, downloads, calibration,
augmentation, test inference or background process is scheduled here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import statistics
import time

from .research_routes_workflow import aggregate, stats, METRICS
from .research_route4_direct_full_common import (
    BASE, CONFIG, FLAGS, ROOT, canonical_hash, digest, exclusive_run, freeze_json,
    load_prepared, prepare, read_json, record_binding, require, run_dir,
    source_hashes, verify_run, write_json,
    cached_verification, verification_scope,
)


@cached_verification
def diagnostics_binding():
    prepared, config = load_prepared(), read_json(CONFIG)
    path = BASE / 'diagnostics.json'
    require(path.is_file(), 'Complete the three inner signal-summary diagnostics first')
    value = read_json(path)
    require(value.get('status') == 'completed' and value.get('route') == 'route4'
            and value.get('kind') == 'inner_signal_summary_diagnostics'
            and value.get('prepared_sha256') == digest(BASE / 'prepared.json')
            and value.get('config_sha256') == digest(CONFIG)
            and value.get('code_sha256') == prepared['code_sha256']
            and value.get('training_partition') == prepared['partitions']['inner_fit']['row_binding_sha256']
            and value.get('validation_partition') == prepared['partitions']['inner_validation']['row_binding_sha256']
            and all(value.get(k) is False for k in FLAGS), 'Diagnostic evidence changed')
    require(set(value['results']) == set(config['diagnostics']['features']), 'Incomplete signal controls')
    feature_counts = {'temporal_mean': 128, 'mean_std_rms': 384, 'low_frequency_band_means': 768}
    for kind, result in value['results'].items():
        metrics = result['validation_metrics']
        require(result['alpha'] == config['diagnostics']['ridge_alpha']
                and result['feature_count'] == feature_counts[kind]
                and metrics['sample_count'] == prepared['partitions']['inner_validation']['sample_count']
                and set(metrics['per_subject']) == set(prepared['partitions']['inner_validation']['subject_ids'])
                and all(math.isfinite(metrics[key]) and metrics[key] >= 0 for key in METRICS)
                and isinstance(result['fit_state_sha256'], str) and len(result['fit_state_sha256']) == 64,
                'Invalid diagnostic fit/metric evidence')
    return digest(path)


@cached_verification
def baseline_payload():
    """Read existing results and verify bytes; do not rerun any baseline model."""
    prepared = load_prepared()
    r1_path = ROOT / 'artifacts/research_route1_direct_full_v2/summary.json'
    require(digest(r1_path) == prepared['route1_summary_sha256'], 'Route1 baseline changed')
    r1 = read_json(r1_path)  # load_prepared already verified its complete provenance.
    results = {name: value['validation_best'] for name, value in r1['full_development'].items()}
    b_dir = ROOT / 'artifacts/part_b_development'
    b_path = b_dir / 'summary.json'
    b = read_json(b_path)
    require(b.get('status') == 'completed' and b.get('profile') == 'full'
            and b['seed_order'] == [11, 22, 33, 44, 55]
            and all(b.get(key) is False for key in FLAGS), 'Expected completed sealed-test Part B summary')
    require(digest(b_dir / 'prepared.json') == b['prepared_sha256']
            and digest(b_dir / 'finalist_selection.json') == b['selection_sha256'], 'Part B evidence changed')
    for relative, expected in b['comparison_binding']['code_and_protocol_sha256'].items():
        require(digest(ROOT / relative) == expected, 'Part B baseline source/config changed')
    rows = []
    for seed in b['seed_order']:
        folder = b_dir / 'runs' / 'full' / 'sf_raw' / f'seed_{seed}'
        path = folder / 'run.json'
        bound = b['run_bindings'][path.relative_to(ROOT).as_posix()]
        record = read_json(path)
        require(digest(path) == bound['run_json_sha256'] and record['status'] == 'completed'
                and record['experiment'] == 'sf_raw' and record['seed'] == seed
                and record['profile'] == 'full' and record['train_count'] == 13793
                and record['validation_count'] == 3009
                and all(record.get(k) is False for k in FLAGS), 'Part B baseline run changed')
        for kind in ('best', 'last'):
            require(digest(folder / f'{kind}.pt') == bound[f'{kind}_checkpoint_sha256']
                    == record[f'{kind}_checkpoint_sha256'], 'Part B baseline checkpoint changed')
        rows.append(record)
    results['sf_raw'] = aggregate(rows)
    for metric in METRICS[:3]:
        old = b['results']['sf_raw']['best_checkpoint_validation_metrics_mm'][metric]
        new = results['sf_raw'][metric]
        require(old['values_in_seed_order'] == new['values']
                and math.isclose(old['mean'], new['mean'], rel_tol=1e-12)
                and math.isclose(old['population_sd'], new['sd'], rel_tol=1e-12),
                'Part B baseline aggregate disagrees with run metrics')
    return {'schema_version': 1, 'status': 'frozen_existing_baselines',
            'route1_summary_sha256': digest(r1_path), 'part_b_summary_sha256': digest(b_path),
            'prepared_sha256': digest(BASE / 'prepared.json'), 'results': results,
            'interpretation': 'Existing full-development best-MSE results on the original validation. '
                              'Architectures/preprocessing differ; this is not an isolated component effect.',
            'model_inference_performed': False, **FLAGS}


@cached_verification
def verified_baselines():
    path = BASE / 'baselines.json'
    require(path.is_file(), 'Freeze existing baseline references before Route4 screening')
    value = read_json(path)
    require(value == baseline_payload(), 'Frozen baseline references changed')
    return value


@cached_verification
def development_gate():
    from .research_route4_direct_full_preflight import verify_preflight
    verify_preflight()
    verified_baselines()
    return canonical_hash({'prepared_sha256': digest(BASE / 'prepared.json'),
                           'preflight_sha256': digest(BASE / 'preflight.json'),
                           'diagnostics_sha256': diagnostics_binding(),
                           'baselines_sha256': digest(BASE / 'baselines.json')})


def checked_records(profile, names):
    config = read_json(CONFIG)
    records, evidence, environments = {}, [], set()
    for name in names:
        rows = []
        for seed in config['profiles'][profile]['seeds']:
            row = verify_run('route4', profile, name, seed)
            rows.append(row)
            evidence.append(record_binding(run_dir('route4', profile, name, seed)))
            environments.add(canonical_hash(row['environment']))
        require(len({r['parameter_count'] for r in rows}) == 1, 'Capacity differs across seeds')
        records[name] = rows
    require(len(environments) == 1, 'Do not combine different runtime environments')
    return records, evidence


@cached_verification
def selection_payload():
    config, prepared = read_json(CONFIG), load_prepared()
    gate = development_gate()
    records, evidence = checked_records('screen', config['selection']['required_screen_models'])
    require(len(evidence) == 12, 'All six models and both screening seeds must finish')
    means = {name: statistics.mean(r['best_validation_metrics']['mse_px2'] for r in rows)
             for name, rows in records.items()}
    ranked = sorted(means, key=lambda name: (means[name], name))
    policy = config['selection']
    candidate = min(policy['candidate_experiments'], key=lambda name: (means[name], name))
    selected = sorted([policy['mandatory_reference'], candidate], key=lambda name: (means[name], name))
    require(len(set(selected)) == 2 and ranked[0] == selected[0], 'Overall screen winner must run full first')
    return {'schema_version': 2, 'status': 'selected_for_direct_full', 'route': 'route4',
            'protocol_id': config['protocol_id'], 'selection_rule_fixed': policy,
            'selected_experiments': selected, 'screen_winner': ranked[0],
            'screen_ranking_by_mean_best_mse': ranked, 'screen_mean_best_mse_px2': means,
            'screen_inner_development': {name: aggregate(rows) for name, rows in records.items()},
            'screen_evidence': evidence, 'development_gate_sha256': gate,
            'prepared_sha256': digest(BASE / 'prepared.json'), 'config_sha256': digest(CONFIG),
            'code_sha256': prepared['code_sha256'], 'full_seeds': config['profiles']['full']['seeds'],
            'cv_status': policy['cv_status'], 'cv_scores': None, **FLAGS}


def freeze_selection():
    value = selection_payload()
    freeze_json(BASE / 'selection.json', value)
    return value


@cached_verification
def verified_selection():
    path = BASE / 'selection.json'
    require(path.is_file(), 'Finish the complete screen and freeze selection before full training')
    value = read_json(path)
    require(value == selection_payload(), 'Frozen selection or screening evidence changed')
    return value, digest(path)


def training_gate(route, profile, experiment):
    config = read_json(CONFIG)
    require(route == 'route4' and profile in ('screen', 'full')
            and experiment in config['experiments'], 'Unsupported Route4 training identity')
    if profile == 'screen':
        # Never verify selection here: selection itself verifies screen records.
        return development_gate()
    selected, fingerprint = verified_selection()
    require(experiment in selected['selected_experiments'], 'Full model was not selected from the screen')
    return fingerprint


def summary_payload():
    prepared, config = load_prepared(), read_json(CONFIG)
    selected, selection_hash = verified_selection()
    records, evidence = checked_records('full', selected['selected_experiments'])
    require(len(evidence) == 10, 'All ten independent full-development runs are required')
    results = {}
    for name, rows in records.items():
        results[name] = {
            'parameter_count': rows[0]['parameter_count'], 'seeds': [r['seed'] for r in rows],
            'validation_best': aggregate(rows), 'validation_last': aggregate(rows, checkpoint='last'),
            'macro_published_subject': {metric: stats(r['best_validation_metrics']['macro_subject'][metric]
                                                    for r in rows) for metric in METRICS},
            'stop_epochs': [r['last_complete_epoch'] for r in rows],
            'best_epochs': [r['best_epoch'] for r in rows],
            'epoch_seconds_total': sum(r['elapsed_seconds'] for r in rows)}
    comparisons = {**verified_baselines()['results'],
                   **{name: value['validation_best'] for name, value in results.items()}}
    return {'schema_version': 2, 'status': 'completed', 'route': 'route4',
            'protocol_id': config['protocol_id'], 'completed_screen_run_count': 12,
            'completed_full_run_count': 10, 'selected_experiments': selected['selected_experiments'],
            'screen_winner_frozen_before_full': selected['screen_winner'],
            'prepared_sha256': digest(BASE / 'prepared.json'), 'selection_sha256': selection_hash,
            'config_sha256': digest(CONFIG), 'code_sha256': prepared['code_sha256'],
            'preflight_sha256': digest(BASE / 'preflight.json'),
            'diagnostics_sha256': diagnostics_binding(), 'baselines_sha256': digest(BASE / 'baselines.json'),
            'route1_summary_sha256': prepared['route1_summary_sha256'],
            'train_samples': 13793, 'validation_samples': 3009,
            'validation_subjects': prepared['data']['validation_subjects'],
            'screen_inner_development': selected['screen_inner_development'],
            'screen_evidence': selected['screen_evidence'], 'full_evidence': evidence,
            'full_development': results, 'existing_baseline_comparison': comparisons,
            'observed_full_ranking_by_mean_mse': sorted(comparisons, key=lambda n: (comparisons[n]['mse_px2']['mean'], n)),
            'cv_status': config['selection']['cv_status'], 'cv_scores': None,
            'reporting': config['reporting'], 'cooling_seconds': config['cooling_seconds'],
            'interpretation': 'Direct development comparison; validation chooses epochs. No independent test '
                              'or grouped CV was run. Unselected component controls have two inner-screen seeds '
                              'only. Cross-family comparisons also change preprocessing and capacity.',
            'model_inference_performed_during_summary': False, **FLAGS}


def summarize():
    value = summary_payload()
    freeze_json(BASE / 'summary.json', value)
    print('Model | Coordinate RMSE (mm) | MEE (mm) | five seeds; best validation MSE', flush=True)
    for name in value['observed_full_ranking_by_mean_mse']:
        result = value['existing_baseline_comparison'][name]
        rmse, mee = result['coordinate_rmse_mm'], result['mean_euclidean_mm']
        print(f'{name} | {rmse["mean"]:.3f} +/- {rmse["sd"]:.3f} | '
              f'{mee["mean"]:.3f} +/- {mee["sd"]:.3f}', flush=True)
    print(f'Complete Route4 development summary: {BASE / "summary.json"}', flush=True)
    return value


def _now():
    return datetime.now(timezone.utc)


def _queue_state():
    path = BASE / 'queue_state.json'
    state = read_json(path) if path.exists() else {
        'schema_version': 1, 'config_sha256': digest(CONFIG), 'status': 'idle',
        'last_attempt_finished_utc': None, 'current_job': None, 'attempts': []}
    require(state.get('schema_version') == 1 and state.get('config_sha256') == digest(CONFIG)
            and state.get('status') in ('idle', 'running', 'finished'), 'Queue contract changed')
    if state['status'] == 'running':
        state.update(status='idle', last_attempt_finished_utc=_now().isoformat(),
                     unclean_restart_rest_seconds=480)
        write_json(path, state)
        print('Unclean exit detected: a fresh eight-minute rest is required before the next workload.', flush=True)
    return state


def _cooldown(state):
    last = state.get('last_attempt_finished_utc')
    if last is None:
        return
    finished = datetime.fromisoformat(last)
    require(finished.tzinfo is not None, 'Cooldown timestamp needs a timezone')
    seconds = read_json(CONFIG)['cooling_seconds']
    remaining = min(seconds, max(0.0, seconds - (_now() - finished).total_seconds()))
    if remaining <= 0:
        return
    print(f'Laptop rest: {math.ceil(remaining)} seconds remaining (eight minutes between attempts).', flush=True)
    deadline = time.monotonic() + remaining
    next_report = time.monotonic() + 60
    while time.monotonic() < deadline:
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        if time.monotonic() >= next_report:
            print(f'Cooling: {max(0, math.ceil(deadline - time.monotonic()))} seconds remaining.', flush=True)
            next_report += 60


def _attempt(state, job, action):
    _cooldown(state)
    started = _now().isoformat()
    state.update(status='running', current_job=job, current_attempt_started_utc=started)
    write_json(BASE / 'queue_state.json', state)
    outcome = 'failed_or_interrupted'
    try:
        with verification_scope():
            result = action()
        outcome = 'completed'
        return result
    finally:
        finished = _now().isoformat()
        state['attempts'].append({'job': job, 'started_utc': started, 'finished_utc': finished, 'outcome': outcome})
        state.update(status='idle', current_job=None, last_attempt_finished_utc=finished)
        write_json(BASE / 'queue_state.json', state)


def _ensure_auxiliary():
    from .research_route4_direct_full_preflight import ensure_preflight
    ensure_preflight()
    if not (BASE / 'diagnostics.json').exists():
        from .research_route4_direct_full_diagnostics import run_diagnostics
        print('Fitting three signal-summary Ridge controls on inner training only...', flush=True)
        run_diagnostics()
    diagnostics_binding()


def _run_jobs(profile, names, state, args):
    from .research_route4_direct_full_training import run_job
    config = read_json(CONFIG)
    jobs = [(name, seed) for name in names for seed in config['profiles'][profile]['seeds']]
    for index, (name, seed) in enumerate(jobs, 1):
        record_path = run_dir('route4', profile, name, seed) / 'run.json'
        if record_path.exists() and read_json(record_path).get('status') == 'completed':
            with verification_scope():
                verify_run('route4', profile, name, seed)
            print(f'SKIP verified {profile} [{index}/{len(jobs)}]: {name} / seed {seed}', flush=True)
            continue
        print(f'Next {profile} [{index}/{len(jobs)}]: {name} / seed {seed}', flush=True)
        _attempt(state, {'profile': profile, 'experiment': name, 'seed': seed},
                 lambda: run_job('route4', profile, name, seed,
                                 resume=args.resume, restart_empty=args.restart_empty))
        with verification_scope():
            verify_run('route4', profile, name, seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description='All Route4 v2 stages; 22 trainings, fixed eight-minute rests, no CV/test.')
    parser.add_argument('--manual-run', action='store_true', required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--all', action='store_true', help='Prepare, check, diagnose, screen, select, train full and summarize.')
    choice.add_argument('--summary-only', action='store_true', help='Verify completed evidence and summarize without model execution.')
    parser.add_argument('--resume', choices=('auto', 'never'), default='auto')
    parser.add_argument('--restart-empty', action='store_true', help='Preserve and restart a reviewed attempt with no complete epoch.')
    parser.add_argument('--cooling-seconds', type=int, choices=(480,), default=480)
    args = parser.parse_args(argv)
    with exclusive_run():
        if args.summary_only:
            with verification_scope():
                return summarize()
        print('Stage 0: verify Route1 v2 completion and freeze the Route4 contract...', flush=True)
        with verification_scope():
            prepare()
            freeze_json(BASE / 'baselines.json', baseline_payload())
        state = _queue_state()
        print('Stage 1: synthetic checks for all six models and three inner Ridge controls.', flush=True)
        if (BASE / 'preflight.json').exists() and (BASE / 'diagnostics.json').exists():
            with verification_scope():
                _ensure_auxiliary()
        else:
            _attempt(state, {'stage': 'synthetic_preflight_and_ridge'}, _ensure_auxiliary)
        print('Stage 2: six models x two screening seeds; 480-second rests.', flush=True)
        config = read_json(CONFIG)
        _run_jobs('screen', config['selection']['required_screen_models'], state, args)
        print('Stage 3: verify all 12 screen runs and freeze concat + strongest other model.', flush=True)
        with verification_scope():
            selected = freeze_selection()
        print(f'Screen ranking: {selected["screen_ranking_by_mean_best_mse"]}', flush=True)
        print(f'Full training order (screen winner first): {selected["selected_experiments"]}', flush=True)
        print('Stage 4: two selected models x five independently initialized full seeds.', flush=True)
        _run_jobs('full', selected['selected_experiments'], state, args)
        print('Stage 5: verify all 22 trainings and summarize stored metrics; no fresh inference.', flush=True)
        with verification_scope():
            value = summarize()
        state.update(status='finished', current_job=None, summary_sha256=digest(BASE / 'summary.json'))
        write_json(BASE / 'queue_state.json', state)
        print('Route4 complete. Calibration, augmentation and test evaluation do not start automatically.', flush=True)
        return value
