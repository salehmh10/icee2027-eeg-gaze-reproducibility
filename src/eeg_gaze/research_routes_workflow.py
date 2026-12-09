"""Seven manually invoked stages per route; Route 4 waits for Route 1 completion.

There is no background process, import-time work, network request or test stage.
Every mutating action requires --manual-run. --all schedules only the requested
stage of the requested route. Completed runs are verified and skipped; a saved
interrupted run resumes from its last complete epoch.
"""
from __future__ import annotations

import argparse
import math
import statistics
import time

from .research_routes_common import (
    BASE, FLAGS, ROOT, STAGE_NAMES, canonical_hash, config_path, digest, exclusive_run,
    freeze_json, load_prepared, prepare, read_json, record_binding, register_assets,
    require, route_dir, run_dir, source_hashes, verify_run,
)

METRICS = ('coordinate_rmse_mm', 'mean_euclidean_mm', 'radial_rmse_mm', 'mse_px2')


def stats(values):
    values = list(map(float, values))
    require(values and all(math.isfinite(v) for v in values), 'Invalid aggregation values')
    return {'mean': statistics.mean(values), 'sd': statistics.pstdev(values),
            'ddof': 0, 'n': len(values), 'values': values}


def aggregate(records, *, checkpoint='best'):
    key = 'best_validation_metrics' if checkpoint == 'best' else 'last_epoch_validation_metrics'
    return {metric: stats(r[key][metric] for r in records) for metric in METRICS}


def checked_records(route, profile, experiments, *, folds=(None,), expected_gate=None):
    config = read_json(config_path(route))
    records, evidence = {}, []
    environments = set()
    for experiment in experiments:
        rows = []
        for fold in folds:
            for seed in config['profiles'][profile]['seeds']:
                r = verify_run(route, profile, experiment, seed, fold)
                require(r['binding']['gate_sha256'] == expected_gate, 'Run selection gate differs')
                rows.append(r)
                environments.add(canonical_hash(r['environment']))
                evidence.append(record_binding(run_dir(route, profile, experiment, seed, fold)))
        require(len({r['parameter_count'] for r in rows}) == 1, 'Model size differs across seeds/folds')
        records[experiment] = rows
    require(len(environments) == 1, 'Do not mix environments within one comparison')
    return records, evidence


def diagnostics_binding(route):
    if route != 'route4':
        return None
    path = route_dir(route) / 'diagnostics.json'
    require(path.is_file(), 'Run Route 4 stage 2 diagnostics before selecting finalists')
    value = read_json(path)
    require(value.get('status') == 'completed' and value.get('route') == route
            and value.get('prepared_sha256') == digest(route_dir(route) / 'prepared.json')
            and value.get('config_sha256') == digest(config_path(route))
            and value.get('code_sha256') == source_hashes(route)
            and all(value.get(k) is False for k in FLAGS), 'Diagnostic provenance changed')
    return digest(path)


def selection_payload(route):
    prepared = load_prepared(route)
    config = read_json(config_path(route))
    records, evidence = checked_records(route, 'screen', list(config['experiments']))
    paper_evidence = []
    if route == 'route1':
        _, paper_evidence = checked_records(route, 'paper', config['paper_experiments'])
    means = {name: statistics.mean(r['best_validation_metrics']['mse_px2'] for r in runs)
             for name, runs in records.items()}
    policy = config['selection']
    candidate = min(policy['candidate_experiments'], key=lambda name: (means[name], name))
    selected = [policy['mandatory_reference'], candidate]
    require(len(set(selected)) == policy['finalist_count'] == 2, 'Finalist selection must contain two models')
    return {'schema_version': 1, 'status': 'selected_for_cv', 'route': route,
            'selected_experiments': selected, 'screen_mean_best_mse_px2': means,
            'selection_rule': 'Mandatory matched reference plus lowest mean screen MSE eligible candidate; ID breaks exact ties.',
            'prepared_sha256': digest(route_dir(route) / 'prepared.json'),
            'config_sha256': digest(config_path(route)), 'code_sha256': prepared['code_sha256'],
            'screen_evidence': evidence, 'paper_reference_evidence': paper_evidence,
            'diagnostics_sha256': diagnostics_binding(route), **FLAGS}


def freeze_selection(route):
    value = selection_payload(route)
    freeze_json(route_dir(route) / 'cv_selection.json', value)
    return value


def verified_selection(route):
    path = route_dir(route) / 'cv_selection.json'
    require(path.is_file(), 'Run stage 5 --select before grouped CV')
    value = read_json(path)
    require(value == selection_payload(route), 'Screen evidence or frozen CV selection changed')
    return value, digest(path)


def cv_scores(records, seeds):
    result = {}
    for experiment, runs in records.items():
        per_seed = []
        for seed in seeds:
            folds = [r for r in runs if r['seed'] == seed]
            require({r['fold'] for r in folds} == {0, 1, 2} and len(folds) == 3, 'Incomplete component CV')
            total = sum(r['validation_samples'] for r in folds)
            mse = sum(r['best_validation_metrics']['mse_px2'] * r['validation_samples'] for r in folds) / total
            mee = sum(r['best_validation_metrics']['mean_euclidean_mm'] * r['validation_samples'] for r in folds) / total
            per_seed.append({'seed': seed, 'mse_px2': mse, 'coordinate_rmse_mm': math.sqrt(mse) / 2,
                             'mean_euclidean_mm': mee, 'samples': total})
        result[experiment] = {'per_seed': per_seed,
                              'mse_px2': stats(r['mse_px2'] for r in per_seed),
                              'coordinate_rmse_mm': stats(r['coordinate_rmse_mm'] for r in per_seed),
                              'mean_euclidean_mm': stats(r['mean_euclidean_mm'] for r in per_seed)}
    return result


def finalists_payload(route):
    selected, selection_hash = verified_selection(route)
    config = read_json(config_path(route))
    records, evidence = checked_records(route, 'cv', selected['selected_experiments'],
                                        folds=(0, 1, 2), expected_gate=selection_hash)
    scores = cv_scores(records, config['profiles']['cv']['seeds'])
    winner = min(scores, key=lambda name: (scores[name]['mse_px2']['mean'], name))
    return {'schema_version': 1, 'status': 'frozen_for_full_development', 'route': route,
            'selected_experiments': selected['selected_experiments'], 'cv_winner': winner,
            'cv_scores': scores, 'cv_selection_sha256': selection_hash, 'cv_evidence': evidence,
            'config_sha256': digest(config_path(route)),
            'prepared_sha256': digest(route_dir(route) / 'prepared.json'), **FLAGS}


def freeze_finalists(route):
    payload = finalists_payload(route)
    freeze_json(route_dir(route) / 'finalists.json', payload)
    return payload


def verified_finalists(route):
    path = route_dir(route) / 'finalists.json'
    require(path.is_file(), 'Run stage 6 --freeze after all grouped CV runs complete')
    value = read_json(path)
    require(value == finalists_payload(route), 'CV evidence or finalist freeze changed')
    return value, digest(path)


def training_gate(route, profile, experiment):
    config = read_json(config_path(route))
    require(experiment in config['experiments'] and profile in config['profiles'], 'Unregistered experiment/profile')
    if profile == 'paper':
        require(route == 'route1' and experiment in config['paper_experiments'], 'Unsupported paper-setting run')
        return None
    if profile == 'screen':
        return None
    if profile == 'cv':
        selected, h = verified_selection(route)
    else:
        require(profile == 'full', 'Only development profiles are allowed')
        selected, h = verified_finalists(route)
    require(experiment in selected['selected_experiments'], 'Experiment was not selected before this phase')
    return h


def summary_payload(route):
    prepared = load_prepared(route)
    config = read_json(config_path(route))
    finalists, gate = verified_finalists(route)
    models = finalists['selected_experiments']
    records, evidence = checked_records(route, 'full', models, expected_gate=gate)
    require(len(evidence) == 10, 'All two-by-five full development repeats are required')
    screen, _ = checked_records(route, 'screen', list(config['experiments']))
    paper = {}
    if route == 'route1':
        reference, _ = checked_records(route, 'paper', config['paper_experiments'])
        paper = {name: {'last_epoch_validation': aggregate(rows, checkpoint='last'),
                        'best_checkpoint_validation': aggregate(rows),
                        'interpretation': 'Paper training settings on our inner split; not paper test reproduction.'}
                 for name, rows in reference.items()}
    values = {}
    for name, rows in records.items():
        values[name] = {'parameter_count': rows[0]['parameter_count'],
                       'seeds': [r['seed'] for r in rows], 'validation_best': aggregate(rows),
                       'validation_last': aggregate(rows, checkpoint='last'),
                       'macro_published_subject': {metric: stats(r['best_validation_metrics']['macro_subject'][metric]
                                                                  for r in rows) for metric in METRICS},
                       'epoch_seconds_total': sum(r['elapsed_seconds'] for r in rows),
                       'stop_epochs': [r['last_complete_epoch'] for r in rows]}
    return {'schema_version': 1, 'status': 'completed', 'route': route,
            'prepared_sha256': digest(route_dir(route) / 'prepared.json'),
            'config_sha256': digest(config_path(route)), 'code_sha256': prepared['code_sha256'],
            'finalists_sha256': gate, 'selected_experiments': models, 'completed_full_run_count': len(evidence),
            'cv_winner_frozen_before_full_validation': finalists['cv_winner'],
            'cv_development': finalists['cv_scores'],
            'screen_inner_development': {name: aggregate(rows) for name, rows in screen.items()},
            'paper_setting_reference': paper, 'full_development': values, 'full_evidence': evidence,
            'metrics_definition': {'coordinate_rmse_mm': 'sqrt(mean over N and XY of squared pixel error) / 2',
                                   'radial_rmse_mm': 'sqrt(mean(dx^2+dy^2)) / 2',
                                   'mean_euclidean_mm': 'mean(sqrt(dx^2+dy^2)) / 2'},
            'interpretation': 'Development results, not a final test. CV holdouts also select epochs. '
                              'Different routes may use different preprocessing and capacities; matched controls are within route.',
            'exact_paper_split_status': 'unverified', **FLAGS}


def summarize(route):
    payload = summary_payload(route)
    freeze_json(route_dir(route) / 'summary.json', payload)
    print('Model | Repeats | Coordinate RMSE (mm) | MEE (mm) | Radial RMSE (mm)', flush=True)
    for name, result in payload['full_development'].items():
        cells = []
        for key in METRICS[:3]:
            value = result['validation_best'][key]
            cells.append(f'{value["mean"]:.3f} +/- {value["sd"]:.3f}')
        print(' | '.join([name, '5', *cells]), flush=True)
    print(f'Completed development summary: {route_dir(route) / "summary.json"}\nTest remains sealed.', flush=True)
    return payload


def verify_route_completion(route):
    path = route_dir(route) / 'summary.json'
    require(path.is_file(), f'{route} stage 7 must finish before starting the next route')
    require(read_json(path) == summary_payload(route), f'{route} completion evidence changed')
    return read_json(path)


def _jobs(route, stage, profile=None):
    config = read_json(config_path(route))
    if stage in (2, 3, 4):
        require(profile in (None, 'screen', 'paper'), 'Stages 2-4 only support inner development')
        require(profile != 'paper' or (route == 'route1' and stage == 3), 'Paper-setting reference is R1 stage 3 only')
        jobs = []
        if route == 'route1' and stage == 3 and profile in (None, 'paper'):
            jobs.extend(('paper', name, seed, None) for name in config['paper_experiments']
                        for seed in config['profiles']['paper']['seeds'])
        if profile != 'paper':
            jobs.extend(('screen', name, seed, None) for name, spec in config['experiments'].items()
                        if spec['stage'] == stage for seed in config['profiles']['screen']['seeds'])
        return jobs
    if stage == 5:
        selected, _ = verified_selection(route)
        return [('cv', name, seed, fold) for name in selected['selected_experiments']
                for fold in range(3) for seed in config['profiles']['cv']['seeds']]
    require(stage == 6, 'This stage has no training jobs')
    selected, _ = verified_finalists(route)
    return [('full', name, seed, None) for name in selected['selected_experiments']
            for seed in config['profiles']['full']['seeds']]


def main(route, stage, argv=None):
    description = f'{route} stage {stage}: {STAGE_NAMES[stage]}. Manual development only; no test or downloads.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--manual-run', action='store_true', required=True,
                        help='Explicitly authorize this one stage; no work happens on import.')
    parser.add_argument('--all', action='store_true', help='Run this stage sequentially, skip verified completion, resume saved runs.')
    parser.add_argument('--experiment')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--fold', type=int, choices=(0, 1, 2))
    parser.add_argument('--profile', choices=('paper', 'screen'))
    parser.add_argument('--select', action='store_true', help='Stage 5: freeze eligible candidate from all screening evidence.')
    parser.add_argument('--freeze', action='store_true', help='Stage 6: freeze finalists after complete group CV.')
    parser.add_argument('--diagnostics', action='store_true', help='Route 4 stage 2: run training-only signal-summary controls.')
    parser.add_argument('--register-assets', action='store_true', help='Route 1 stage 1: register existing local weights; no network.')
    parser.add_argument('--asset-revision', help='Actual 40-character upstream commit for supplied local weights.')
    parser.add_argument('--resume', choices=('auto', 'never'), default='auto')
    parser.add_argument('--restart-empty', action='store_true', help='Preserve and restart an explicit zero-epoch failed attempt.')
    parser.add_argument('--cooling-seconds', type=int, default=0, help='Optional user-selected break between unfinished jobs; default zero.')
    args = parser.parse_args(argv)
    require(args.cooling_seconds >= 0, 'Cooling duration cannot be negative')
    require(args.profile is None or stage in (2, 3, 4), '--profile applies only to stages 2-4')
    require(args.profile != 'paper' or (route == 'route1' and stage == 3),
            '--profile paper is only supported by Route 1 stage 3')
    require(not args.all or (args.experiment is None and args.seed is None and args.fold is None),
            'Use --all or one explicit model/seed/fold, not both')
    require((args.experiment is None) == (args.seed is None),
            'Supply --experiment and --seed together')
    require(args.fold is None or (stage == 5 and args.experiment is not None),
            '--fold requires one explicit stage 5 model/seed')
    require(args.experiment is None or stage in (2, 3, 4, 5, 6),
            'This stage accepts no model selector')
    require(not args.restart_empty or stage in (2, 3, 4, 5, 6),
            '--restart-empty applies only to training stages')
    require(args.asset_revision is None or args.register_assets,
            '--asset-revision requires --register-assets')
    require(not args.select or stage == 5, '--select is stage 5 only')
    require(not args.freeze or stage == 6, '--freeze is stage 6 only')
    require(not args.diagnostics or (route == 'route4' and stage == 2), '--diagnostics is R4 stage 2 only')
    require(not args.register_assets or (route == 'route1' and stage == 1), '--register-assets is R1 stage 1 only')
    if stage in (2, 3, 4, 5, 6):
        require(args.all or args.experiment is not None or args.select or args.freeze or args.diagnostics,
                'Choose --all, a model/seed, or a stage-specific metadata/diagnostic action')
    with exclusive_run():
        if stage == 1:
            require(not any((args.all, args.experiment, args.seed is not None, args.fold is not None,
                             args.profile, args.restart_empty)), 'Preparation does not train models')
            value = prepare(route)
            if args.register_assets:
                register_assets(args.asset_revision)
            print(f'Prepared {route}: {route_dir(route) / "prepared.json"}. No EEG/XY decoded.', flush=True)
            if route == 'route1' and not (route_dir(route) / 'assets.json').exists():
                print('Pretrained runs will require local config.json/model.safetensors and asset registration.', flush=True)
            return value
        load_prepared(route)
        if stage == 7:
            require(not any((args.experiment, args.seed is not None, args.fold is not None, args.profile)),
                    'Summary accepts no training selectors')
            return summarize(route)
        if args.select:
            freeze_selection(route)
            if not args.all and args.experiment is None:
                print('CV candidate selection frozen; no training started.', flush=True)
                return
        if args.freeze:
            freeze_finalists(route)
            if not args.all and args.experiment is None:
                print('Full-development finalists frozen; no training started.', flush=True)
                return
        if route == 'route4' and stage == 2 and (args.diagnostics or args.all):
            if (route_dir(route) / 'diagnostics.json').exists():
                diagnostics_binding(route)
                print('SKIP verified existing diagnostics.', flush=True)
            else:
                from .research_routes_diagnostics import run_diagnostics
                run_diagnostics()
            if args.diagnostics and not args.all and args.experiment is None:
                return
        jobs = _jobs(route, stage, args.profile)
        if args.all:
            require(args.experiment is None and args.seed is None and args.fold is None,
                    'Use --all or one explicit model/seed/fold, not both')
        else:
            require(args.experiment is not None and args.seed is not None,
                    'Choose --all or supply --experiment and --seed; CV also requires --fold')
            jobs = [j for j in jobs if j[1] == args.experiment and j[2] == args.seed and j[3] == args.fold]
            require(jobs, 'Requested run is not registered in this stage/profile')
            require(len(jobs) == 1, 'Choose --profile paper or screen for this experiment')
        from .research_routes_training import run_job
        ran = False
        for profile, experiment, seed, fold in jobs:
            location = run_dir(route, profile, experiment, seed, fold)
            record = location / 'run.json'
            completed = record.exists() and read_json(record).get('status') == 'completed'
            if ran and not completed and args.cooling_seconds:
                print(f'Cooling break: {args.cooling_seconds} seconds. Ctrl+C stops this stage.', flush=True)
                time.sleep(args.cooling_seconds)
            run_job(route, profile, experiment, seed, fold=fold,
                    resume=args.resume, restart_empty=args.restart_empty)
            ran = ran or not completed
        print(f'{route} stage {stage} finished. The next stage does not start automatically.', flush=True)
