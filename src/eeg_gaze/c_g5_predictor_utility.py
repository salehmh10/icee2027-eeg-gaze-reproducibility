"""Only10/90,20/80,30/70 mixtures for three G5 banks, four predictors.

Completed G1..G4 results and all real-only controls are read-only references.
No pilot training. Signal checks are required before the queue is registered.
"""
import csv
import io
import math
from pathlib import Path
import shutil
import time

import numpy as np

from . import c_predictor_utility as legacy
from . import c_population_utility as population
from . import c_g5_bank_checks as checks
from .c_g5_utility_data import BANKS, PREDICTORS, RATIO_FAMILIES, ratio_arm_specs, pooled_selection, G5Dataset
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .development_data import load_development_split
from .c_ratio_data import load_real_metadata, validate_selections
from .c_predictor_utility_data import make_selections
from .research_final_metrics import score_final_prediction

CONFIG = 'configs/c_g5_predictor_utility_v1.json'
OUTPUT = 'artifacts/c_g5_predictor_utility_v1'
CODE = (CONFIG, 'scripts/c_19_train_g5_predictors.py',
        'scripts/c_14_train_ratios_compatible.py', 'src/eeg_gaze/c_g5_bank_check_reports.py',
        'src/eeg_gaze/c_g5_predictor_utility.py', 'src/eeg_gaze/c_g5_utility_data.py',
        'src/eeg_gaze/c_g5_utility_training.py')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False, calibration_performed=False,
             generated_samples=0, full_real_reference_retrained=False)


def queued_arms(config):
    _require(config.get('pool') == 'none' and config.get('training_families') == list(RATIO_FAMILIES)
             and type(config.get('new_jobs')) is int and config['new_jobs'] == 36,
             'Only36 ratio jobs are authorized; no additional training arms')
    return ratio_arm_specs()


def _family(arm):
    if arm.startswith('mixed_'):
        return '_'.join(arm.split('_')[:2])
    if arm.endswith('_pool'):
        return arm
    if arm.startswith('real_plus_half_'):
        return 'real_plus_half'
    if arm.startswith('real_plus_'):
        return 'real_plus'
    if arm.startswith('synthetic_'):
        return 'synthetic'
    return arm


def _references(root, config, bind, baselines, validation_binding, geometry):
    results, timing = [], []
    alignment = {}
    for predictor, row in baselines.items():
        with np.load(root / row['prediction_path'], allow_pickle=False) as z:
            alignment[predictor] = {k: z[k].copy() for k in ('targets_xy', 'subject_ids', 'source_indices')}
    for source in config['reference_sources']:
        relative = source['root']
        for name in ('manifest', 'summary'):
            bind(f'{relative}/{name}.json', source[name + '_sha256'])
        manifest, summary = (_read(root / relative / (name + '.json')) for name in ('manifest', 'summary'))
        _require(summary['status'] == 'completed' and summary['signature'] == manifest['signature']
                 == _signature(manifest['contract']), 'Historical completion changed')
        for row in summary['results']:
            if not (row['arm'].startswith('mixed_r') or row['arm'].startswith('real_only_r')):
                continue
            bind(row['report_path'], row['training_report_sha256'])
            report = _read(root / row['report_path'])
            binding = report['binding']
            predictor = row['predictor']
            _require(report['status'] == 'completed' and report['training_finished']
                     and binding['caller']['validation_binding'] == validation_binding
                     and binding['caller']['predictor'] == predictor and binding['caller']['arm'] == row['arm']
                     and binding['train_count'] == row['train_count'] and binding['validation_count'] == 3009
                     and binding['settings']['seed'] == 11, 'Historical job alignment differs')
            predpath = (Path(row['report_path']).parent / 'validation_predictions.npz').as_posix()
            bind(predpath, report['artifact_sha256']['validation_predictions.npz'])
            _require(row['prediction_sha256'] == report['artifact_sha256']['validation_predictions.npz'],
                     'Historical result prediction checksum differs')
            with np.load(root / predpath, allow_pickle=False) as z:
                _require(all(np.array_equal(z[k], v) for k, v in alignment[predictor].items()),
                         'Historical validation rows differ')
                metrics = score_final_prediction(z['predicted_xy'], z['targets_xy'], z['subject_ids'].tolist(),
                                                pixels_per_mm=2.0, geometry=geometry)
            legacy._same_metrics(metrics, row['metrics'])
            legacy._same_metrics(metrics, report['metrics'])
            results.append(dict(row, status='reused', source_experiment=relative, metrics=metrics,
                                training_steps_this_run=0, family=_family(row['arm'])))
            timing.append(dict(predictor=predictor, arm=row['arm'], family=_family(row['arm']),
                epochs=report['epoch'], epoch_seconds=report['epoch_active_seconds'],
                report_path=row['report_path']))
    _require(len(results) == len({(r['predictor'], r['arm']) for r in results}) == 60,
             'Expected60 unique historical ratio/control jobs')
    return results, timing


def estimate(jobs, arms, timing, *, hourly_rest):
    specs = {row['id']: row for row in arms}
    per_job = []
    for job in jobs:
        family = specs[job['arm']]['family']
        values = [r['epoch_seconds'] for r in timing if r['predictor'] == job['predictor'] and r['family'] == family]
        _require(bool(values), f'No timing reference for {job}')
        per_job.append(dict(**job, historical_runs=len(values),
            low_seconds=float(min(values)) * .9,
            central_seconds=float(np.median(values)) * 1.15,
            high_seconds=float(max(values)) * 1.4))
    by_model = []
    for predictor in PREDICTORS:
        rows = [row for row in per_job if row['predictor'] == predictor]
        by_model.append(dict(predictor=predictor, jobs=len(rows),
            **{key.replace('_seconds', '_hours'): sum(r[key] for r in rows)/3600
               for key in ('low_seconds', 'central_seconds', 'high_seconds')}))
    totals = {key: sum(r[key] for r in per_job) for key in ('low_seconds', 'central_seconds', 'high_seconds')}
    elapsed = {k.replace('_seconds', '_hours'): (s + (math.floor(s/3600)*600 if hourly_rest else 0))/3600
               for k, s in totals.items()}
    return dict(by_predictor=by_model, active_hours={k.replace('_seconds', '_hours'): v/3600 for k, v in totals.items()},
        with_requested_cooling_hours=elapsed, jobs=per_job,
        method='Same-predictor/same-arm-family historical active epoch sums; low=0.9*min, central=1.15*median, high=1.4*max. Cooling added separately.',
        caveat='Planning range, not a confidence interval or upper bound. G5 early stopping and laptop load may differ; no new training for estimation.')


def preflight(root, *, hourly_rest=False):
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    arms = queued_arms(config)
    _require(config['schema_version'] == 1 and config['seed'] == 11 and config['samples_per_bank'] == 13793
             and config['validation_samples'] == 3009 and config['test_evaluation'] is False
             and config['new_jobs'] == len(arms)*4 and config['output_root'] == OUTPUT
             and config['work_seconds'] == 3600 and config['rest_seconds'] == 600, 'G5 protocol changed')
    consumed = {}
    bind = checks.binder(root, consumed)
    for name in ('manifest', 'summary'):
        bind(f'{checks.OUTPUT}/{name}.json')
    audited = _read(root / checks.OUTPUT / 'summary.json')
    audit_manifest = _read(root / checks.OUTPUT / 'manifest.json')
    audit = audit_manifest['contract']
    _require(audited['status'] == 'completed' and audited['integrity_passed']
             and audited['samples_checked'] == 41379 and not audited['integrity_issues']
             and audited['signature'] == audit_manifest['signature'] == _signature(audit)
             and audit['production_signature'] == checks.PRODUCTION_SIGNATURE, 'Complete bank checks must pass first')
    for rel, digest in audited['artifact_sha256'].items():
        bind(f'{checks.OUTPUT}/{rel}', digest)
    for rel, digest in audited.get('completion_code_sha256', {}).items():
        bind(rel, digest)
    # The audit verified every commit. Before training rehash signals, labels,
    # result metadata and scientific code; no need to reopen 10,347 commit JSONs.
    for rel, digest in audit['consumed_sha256'].items():
        if '/commits/' not in rel and '/features/train/' not in rel:
            bind(rel, digest)
    banks = list(audit['banks'])
    old_ratio_path = config['reference_sources'][2]['root']
    for name in ('manifest', 'summary'):
        bind(f'{old_ratio_path}/{name}.json', config['reference_sources'][2][name + '_sha256'])
    old = _read(root / old_ratio_path / 'manifest.json')['contract']
    for rel, digest in old['code_sha256'].items():
        bind(rel, digest)
    if config['pool'] == 'all':
        banks.extend(old['banks'])
        for entry in old['banks']:
            bind(entry['eeg_path'], old['consumed_sha256'][entry['eeg_path']])
    conditions = legacy._conditions(root / checks.BANK_ROOT)
    data = old['data']
    train = validation = None
    try:
        train = load_development_split(data['archive_path'], root / data['split_dir'], 'train')
        validation = load_development_split(data['archive_path'], root / data['split_dir'], 'validation')
        _require(len(train) == 13793 and len(validation) == 3009
                 and not set(train.subject_ids) & set(validation.subject_ids), 'Outer split changed')
        baselines, current_data = legacy._baseline_members(root, _read(root / legacy.CONFIG), bind, train, validation)
        more, pop_data = population._baseline_members(root, _read(root / population.CONFIG), bind, train, validation)
        baselines.update(more)
        _require(current_data == pop_data == data and baselines == old['baselines'], 'Real-only references changed')
        validation_binding = _signature(dict(indices=validation.indices.tolist(), subjects=list(validation.subject_ids)))
        _require(validation_binding == old['validation_binding'], 'Validation alignment differs')
        real_metadata = load_real_metadata(root, train)
        validate_selections(real_metadata, conditions, old['selection'])
        old_half = _read(root / config['reference_sources'][0]['root'] / 'manifest.json')['contract']['base']['selection']
        _require(old_half == make_selections(conditions), 'Historical half-bank conditions differ')
    finally:
        if train is not None:
            train.close()
        if validation is not None:
            validation.close()
    selection = dict(half=old_half, ratios=old['selection'], pool=pooled_selection(conditions, config['pool']))
    from .c_g5_utility_training import settings_for, runtime
    settings = {p: settings_for(p, root) for p in PREDICTORS}
    environment = {p: runtime(settings[p]) for p in PREDICTORS}
    _require(settings == old['settings'] and environment == old['runtime'], 'Historical training settings/runtime differ')
    print('Verifying completed references and exact historical selections...', flush=True)
    references, timing = _references(root, config, bind, baselines, validation_binding, old['geometry'])
    jobs = [dict(predictor=p, arm=a['id']) for p in PREDICTORS for a in arms]
    for rel in (*population.CODE, *CODE, *checks.CODE):
        bind(rel)
    code = tuple(dict.fromkeys((*old['code_sha256'], *population.CODE, *CODE, *checks.CODE)))
    return dict(schema_version=1, config=config, banks=banks, baselines=baselines, references=references,
        data=data, source_archive_sha256=old['source_archive_sha256'], selection=selection,
        selection_sha256=_signature(selection), arms=arms, jobs=jobs, settings=settings, runtime=environment,
        geometry=old['geometry'], validation_binding=validation_binding,
        consumed_sha256=consumed, code_sha256={rel: consumed[rel] for rel in code},
        estimate=estimate(jobs, arms, timing, hourly_rest=hourly_rest),
        cooling=dict(enabled=bool(hourly_rest), work_seconds=3600, rest_seconds=600), **FLAGS)


def disk_requirement(root, contract):
    output = Path(root) / OUTPUT
    sizes = dict(pyramidal_cnn=20*1024**2, sf_raw=12*1024**2,
                 tcnet_no_tcn=560*1024**2, population_readout=4*1024**2)
    remaining = sum(sizes[j['predictor']] for j in contract['jobs']
                    if not (output / 'runs' / j['predictor'] / j['arm'] / 'report.json').exists())
    free, reserve = shutil.disk_usage(root).free, 6*1024**3
    return dict(free_bytes=free, remaining_selected_weight_budget=remaining, reserve_bytes=reserve,
                required_free_bytes=remaining+reserve, sufficient=free >= remaining+reserve)


def score_job(root, output, contract, job, report):
    directory = output / 'runs' / job['predictor'] / job['arm']
    path = directory / 'validation_predictions.npz'
    _require(_sha(path) == report['artifact_sha256']['validation_predictions.npz'], 'Saved predictions changed')
    baseline = contract['baselines'][job['predictor']]
    with np.load(root / baseline['prediction_path'], allow_pickle=False) as old, np.load(path, allow_pickle=False) as z:
        _require(all(np.array_equal(old[k], z[k]) for k in ('targets_xy', 'subject_ids', 'source_indices')),
                 'Validation order or labels changed')
        metrics = score_final_prediction(z['predicted_xy'], z['targets_xy'], z['subject_ids'].tolist(),
                                        pixels_per_mm=2.0, geometry=contract['geometry'])
    legacy._same_metrics(metrics, report['metrics'])
    arm = next(a for a in contract['arms'] if a['id'] == job['arm'])
    result = dict(**job, status='completed', family=arm['family'], generator=arm['generator'], seed=11,
        real_count=arm['real_count'], synthetic_count=arm['synthetic_count'], train_count=arm['total_count'],
        checkpoint_policy=contract['settings'][job['predictor']]['report_checkpoint'], selected_epoch=report['selected_epoch'],
        metrics=metrics, training_report_sha256=_sha(directory / 'report.json'),
        prediction_sha256=report['artifact_sha256']['validation_predictions.npz'],
        report_path=(directory / 'report.json').relative_to(root).as_posix(), **FLAGS)
    saved = directory / 'final_metrics.json'
    if saved.exists():
        _require(_read(saved) == result, 'Cached metrics changed')
    else:
        atomic_json(saved, result)
    return result


def write_comparison(output, contract, results):
    fields = ['predictor', 'arm', 'status', 'real_count', 'synthetic_count', 'train_count',
              'selected_epoch', 'coordinate_rmse_mm', 'mean_euclidean_mm', 'hit_rate_50mm_percent',
              'r2_percent', 'delta_vs_full_real_rmse_mm', 'delta_vs_matched_real_rmse_mm']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    text = ['# G5 utility — frozen real outer validation',
        'Completed historical results are reused. No test evaluation or calibration. ' 
        'Only10/90,20/80,30/70 real/synthetic mixtures are trained for each G5 checkpoint. '
        'The previous ratio/control results and four full-real baselines are reused.',
        'RMSE and mean Euclidean error are millimetres; lower is better. Hit rate is percent within50mm, not R2.']
    for predictor in PREDICTORS:
        baseline = contract['baselines'][predictor]
        previous = [row for row in contract['references'] if row['predictor'] == predictor]
        controls = {row['arm'].removeprefix('real_only_'): row for row in previous if row['arm'].startswith('real_only_r')}
        rows = [baseline, *previous, *[r for r in results if r['predictor'] == predictor]]
        text += [f'\n## {predictor}', '', '| Arm | Status | Real | Synthetic | Total | RMSE (mm) | MEE (mm) | Hit <=50mm (%) |',
                 '|:---|:---|---:|---:|---:|---:|---:|---:|']
        for value in rows:
            metric = value['metrics']
            row = {key: value.get(key) for key in fields}
            for key in ('coordinate_rmse_mm', 'mean_euclidean_mm', 'hit_rate_50mm_percent', 'r2_percent'):
                row[key] = metric[key]
            row['delta_vs_full_real_rmse_mm'] = metric['coordinate_rmse_mm'] - baseline['metrics']['coordinate_rmse_mm']
            family = value.get('family', _family(value['arm']))
            control = controls.get(family.removeprefix('mixed_'))
            row['delta_vs_matched_real_rmse_mm'] = (None if control is None else
                metric['coordinate_rmse_mm'] - control['metrics']['coordinate_rmse_mm'])
            writer.writerow(row)
            text.append(f"| {value['arm']} | {value['status']} | {value['real_count']} | {value['synthetic_count']} "
                f"| {value['train_count']} | {metric['coordinate_rmse_mm']:.3f} | {metric['mean_euclidean_mm']:.3f} "
                f"| {metric['hit_rate_50mm_percent']:.3f} |")
    text += ['', 'Single training seed11. Generators previously saw9656 real windows; real fractions describe '
        'direct predictor inputs, not end-to-end real-information budgets. Validation has four unseen subjects. '
        'SF uses the existing30-epoch floor; historical real-only references keep their original stopping policy.']
    legacy._atomic_text(output / 'comparison.csv', stream.getvalue())
    legacy._atomic_text(output / 'report.md', '\n'.join(text) + '\n')


def run(root, *, hourly_rest=False):
    root = Path(root).resolve()
    output = root / OUTPUT
    with _queue_lock(output):
        contract = preflight(root, hourly_rest=hourly_rest)
        signature, total = _signature(contract), len(contract['jobs'])
        path = output / 'manifest.json'
        if path.exists():
            saved = _read(path)
            _require(saved['signature'] == signature and saved['contract'] == contract,
                     'Code, data, settings or runtime changed; existing jobs cannot be overwritten')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound G5 training output')
            atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        if (output / 'summary.json').exists():
            saved = _read(output / 'summary.json')
            _require(saved['status'] == 'completed' and saved['signature'] == signature
                     and saved['new_training_jobs_completed'] == total, 'Invalid completion summary')
            for rel, digest in saved['artifact_sha256'].items():
                _require(_sha(legacy._path(output, rel)) == digest, f'Completed output changed: {rel}')
            print('All G5 predictor jobs complete and verified; no retraining.', flush=True)
            return saved
        disk = disk_requirement(root, contract)
        _require(disk['sufficient'], f'Insufficient disk space: need {disk["required_free_bytes"]/1e9:.2f} GB')
        for rel, digest in contract['code_sha256'].items():
            target = output / 'source_snapshot' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(root / rel, target)
            _require(_sha(target) == digest, 'Frozen source snapshot changed')
        for name, value in dict(selection=contract['selection'], baselines=contract['baselines'],
            references=contract['references'], estimate=contract['estimate'],
            queue_plan=dict(signature=signature, jobs=contract['jobs'], arms=contract['arms'])).items():
            atomic_json(output / (name + '.json'), value)
        cooling = CoolingBudget(output / 'cooling.json', work_seconds=3600, rest_seconds=600) if hourly_rest else None
        banks, train, validation, results, active = {}, None, None, [], None
        began = time.monotonic()
        try:
            data = contract['data']
            train = load_development_split(data['archive_path'], root / data['split_dir'], 'train')
            validation = load_development_split(data['archive_path'], root / data['split_dir'], 'validation')
            conditions = legacy._conditions(root / checks.BANK_ROOT)
            real_metadata = load_real_metadata(root, train)
            for entry in contract['banks']:
                banks[entry['generator']] = np.load(root / entry['eeg_path'], mmap_mode='r', allow_pickle=False)
            from .c_g5_utility_training import run_job
            for number, job in enumerate(contract['jobs'], 1):
                active = job
                print(f"Job {number}/{total}: {job['predictor']} / {job['arm']}", flush=True)
                if cooling:
                    cooling.check()
                atomic_json(output / 'progress.json', dict(status='running', active_job=job,
                    completed=len(results), total=total, updated_at_utc=_utc(), **FLAGS))
                view = G5Dataset(train, banks, conditions, job['arm'], contract['selection'], real_metadata)
                binding = dict(signature=signature, predictor=job['predictor'], arm=job['arm'], seed=11,
                    selection_sha256=contract['selection_sha256'], validation_binding=contract['validation_binding'],
                    train_count=len(view), source_archive_sha256=contract['source_archive_sha256'])
                report = run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                    destination=output / 'runs' / job['predictor'] / job['arm'],
                    settings=contract['settings'][job['predictor']], binding=binding,
                    asset_dir=root / 'assets/research_routes/vit_base_patch16_224', cooling=cooling)
                results.append(score_job(root, output, contract, job, report))
                write_comparison(output, contract, results)
            if cooling:
                cooling.finish()
            artifacts = {name: _sha(output / name) for name in ('selection.json', 'baselines.json',
                'references.json', 'estimate.json', 'queue_plan.json', 'comparison.csv', 'report.md')}
            for job in contract['jobs']:
                directory = output / 'runs' / job['predictor'] / job['arm']
                report = _read(directory / 'report.json')
                for name, digest in report['artifact_sha256'].items():
                    artifacts[(directory / name).relative_to(output).as_posix()] = digest
                for name in ('job.json', 'report.json', 'final_metrics.json'):
                    artifacts[(directory / name).relative_to(output).as_posix()] = _sha(directory / name)
            summary = dict(status='completed', signature=signature, new_training_jobs_completed=total,
                historical_results_reused=len(contract['references'])+4, comparison_rows=len(results)+len(contract['references'])+4,
                results=results, completed_at_utc=_utc(), current_invocation_seconds=time.monotonic()-began,
                cooling=cooling.snapshot() if cooling else None, artifact_sha256=artifacts, **FLAGS)
            atomic_json(output / 'summary.json', summary)
            atomic_json(output / 'progress.json', dict(status='completed', completed=total, total=total, **FLAGS))
            print(f'Completed G5 predictor queue: {output / "report.md"}', flush=True)
            return summary
        except BaseException as error:
            atomic_json(output / 'progress.json', dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                active_job=active, completed=len(results), total=total, error=f'{type(error).__name__}: {error}',
                updated_at_utc=_utc(), **FLAGS))
            raise
        finally:
            if cooling:
                cooling.finish()
            if train is not None:
                train.close()
            if validation is not None:
                validation.close()
            for value in banks.values():
                value._mmap.close()
