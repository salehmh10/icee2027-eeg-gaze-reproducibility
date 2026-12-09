"""Sixty fresh predictor jobs: three real budgets, four generators, four models.

All selections come from frozen outer TRAIN; real VALIDATION is unchanged.
No TEST signal access or training happens in preflight. Old source/output files
are read-only references. New runs resume only under the identical contract.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
import shutil
import time

import numpy as np

from . import c_predictor_utility as legacy
from . import c_population_utility as population
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .development_data import load_development_split
from .c_ratio_data import load_real_metadata, make_selections, validate_selections, arm_specs, RatioDataset

CONFIG = 'configs/c_ratio_utility_v1.json'
OUTPUT = 'artifacts/c_ratio_utility_v1'
PREDICTORS = (*legacy.PREDICTORS, 'population_readout')
NEW_CODE = (CONFIG, 'scripts/c_14_train_ratios.py',
    'src/eeg_gaze/c_ratio_utility.py', 'src/eeg_gaze/c_ratio_data.py',
    'src/eeg_gaze/c_ratio_training.py')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False,
    calibration_performed=False, generated_samples=0, full_real_reference_retrained=False)


def _validate_config(config):
    expected = dict(schema_version=1, seed=11, selection_seed=20261130,
        samples_per_bank=13793, predictors=list(PREDICTORS),
        real_budget_percent=[10, 20, 30], real_counts=[1379, 2759, 4138],
        synthetic_counts=[12414, 11034, 9655], mixed_jobs=48, real_control_jobs=12,
        new_jobs=60, validation_samples=3009, test_evaluation=False, calibration=False,
        output_root=OUTPUT, work_seconds=3600, rest_seconds=600,
        checkpoint_policy=dict(pyramidal_cnn='last', sf_raw='best',
            tcnet_no_tcn='best', population_readout='best'),
        minimum_epochs=dict(pyramidal_cnn=0, sf_raw=30, tcnet_no_tcn=0, population_readout=0))
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k, v in expected.items()),
             'Settings differ from the sixty-job ratio protocol')


def _synthetic_references(root, config, bind, baselines, validation_binding, geometry):
    """Verify and reuse the sixteen completed pure-synthetic validation results."""
    from .c_predictor_utility_training import verify_completed as verify_raw
    from .c_population_training import verify_completed as verify_population
    from .research_final_metrics import score_final_prediction
    references = []
    for source in config['completed_sources']:
        relative = source['root']
        for name in ('summary.json', 'manifest.json'):
            bind(f'{relative}/{name}', source[f'{name[:-5]}_sha256'])
        summary = _read(root / relative / 'summary.json')
        manifest = _read(root / relative / 'manifest.json')
        _require(summary['status'] == 'completed'
                 and summary['signature'] == manifest['signature'] == _signature(manifest['contract']),
                 'Completed pure-synthetic parent contract differs')
        for predictor in source['predictors']:
            baseline = baselines[predictor]
            with np.load(root / baseline['prediction_path'], allow_pickle=False) as cached:
                targets, subjects, indices = (cached[k].copy() for k in
                                              ('targets_xy', 'subject_ids', 'source_indices'))
            for generator in ('g1', 'g2', 'g3', 'g4'):
                arm = f'synthetic_{generator}'
                found = [r for r in summary['results'] if r['predictor'] == predictor and r['arm'] == arm]
                _require(len(found) == 1, 'Missing or duplicate pure-synthetic reference')
                old = found[0]
                report_path = legacy._path(root, old['report_path'])
                bind(old['report_path'], old['training_report_sha256'])
                directory = report_path.parent
                bind((directory / 'job.json').relative_to(root).as_posix())
                binding = _read(directory / 'job.json')['binding']
                _require(binding['caller']['predictor'] == predictor and binding['caller']['arm'] == arm
                         and binding['caller']['validation_binding'] == validation_binding
                         and binding['train_count'] == 13793 and binding['validation_count'] == 3009
                         and binding['settings']['seed'] == 11
                         and binding['settings']['report_checkpoint'] == config['checkpoint_policy'][predictor]
                         and binding['settings'].get('minimum_epochs', 0) == config['minimum_epochs'][predictor],
                         'Pure-synthetic reference protocol differs')
                verifier = verify_population if predictor == 'population_readout' else verify_raw
                report = verifier(directory, binding)
                for name, digest in report['artifact_sha256'].items():
                    bind((directory / name).relative_to(root).as_posix(), digest)
                with np.load(directory / 'validation_predictions.npz', allow_pickle=False) as cached:
                    _require(np.array_equal(cached['targets_xy'], targets)
                             and np.array_equal(cached['subject_ids'], subjects)
                             and np.array_equal(cached['source_indices'], indices),
                             'Pure-synthetic validation rows differ from the real baseline')
                    metrics = score_final_prediction(cached['predicted_xy'], targets, subjects.tolist(),
                        pixels_per_mm=2.0, geometry=geometry)
                legacy._same_metrics(metrics, old['metrics'])
                legacy._same_metrics(metrics, report['metrics'])
                references.append(dict(predictor=predictor, arm=arm, generator=generator,
                    real_budget_percent=0, real_fraction_train_percent=0.0,
                    status='reused', seed=11, train_count=13793, real_count=0,
                    synthetic_count=13793, metrics=metrics, checkpoint_policy=old['checkpoint_policy'],
                    selected_epoch=old['selected_epoch'], report_path=old['report_path'],
                    prediction_sha256=old['prediction_sha256'], training_steps_this_run=0, **FLAGS))
    _require(len(references) == 16 and len({(r['predictor'], r['generator']) for r in references}) == 16,
             'Expected sixteen unique pure-synthetic references')
    return references


def preflight(root, *, hourly_rest=False):
    """Read metadata/checksums only; no signal decoding, model construction or fitting."""
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    _validate_config(config)
    # Reuse the established bank/archive/baseline checks once, without running its queue.
    base = legacy.preflight(root, hourly_rest=hourly_rest)
    consumed = dict(base['consumed_sha256'])

    def bind(relative, expected=None):
        path = legacy._path(root, relative)
        if relative not in consumed:
            before = path.stat()
            consumed[relative] = _sha(path)
            after = path.stat()
            _require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                     f'Input changed while hashing: {relative}')
        _require(expected is None or consumed[relative] == expected, f'Frozen input changed: {relative}')
        return consumed[relative]

    train = validation = None
    try:
        data = base['data']
        train = load_development_split(data['archive_path'], root / data['split_dir'], 'train')
        validation = load_development_split(data['archive_path'], root / data['split_dir'], 'validation')
        pop_config = _read(root / population.CONFIG)
        population._validate_config(pop_config)
        pop_baselines, pop_data = population._baseline_members(root, pop_config, bind, train, validation)
        _require(pop_data == data, 'Population and other predictors have different outer splits')
        baselines = {**base['baselines'], **pop_baselines}
        conditions = legacy._conditions(root / base['config']['bank_root'])
        real_metadata = load_real_metadata(root, train)
        selection = make_selections(real_metadata, conditions, config['selection_seed'])
        validate_selections(real_metadata, conditions, selection)
    finally:
        if train is not None:
            train.close()
        if validation is not None:
            validation.close()
    arms = arm_specs(selection)
    jobs = [dict(predictor=p, arm=a['id']) for p in PREDICTORS for a in arms]
    _require(len(arms) == 15 and len(jobs) == len({(j['predictor'], j['arm']) for j in jobs}) == 60,
             'Expected exactly sixty unique new jobs')
    for arm in arms:
        ratio = next(p for p in (10, 20, 30) if f'r{p}' in arm['id'])
        index = (10, 20, 30).index(ratio)
        _require(arm['real_count'] == config['real_counts'][index]
                 and arm['synthetic_count'] == (0 if arm['id'].startswith('real_only_')
                                               else config['synthetic_counts'][index])
                 and arm['total_count'] == arm['real_count'] + arm['synthetic_count'],
                 'Ratio arm sample counts differ')
    from .c_ratio_training import settings_for, runtime
    settings = {p: settings_for(p, root) for p in PREDICTORS}
    environment = {p: runtime(settings[p]) for p in PREDICTORS}
    for predictor in PREDICTORS:
        current = settings[predictor]
        _require(current['seed'] == 11 and current['max_epochs'] == 500 and current['patience'] == 10
                 and current['minimum_epochs'] == config['minimum_epochs'][predictor]
                 and current['report_checkpoint'] == config['checkpoint_policy'][predictor],
                 'Predictor training policy changed')
        for key, value in baselines[predictor]['historical_environment'].items():
            if key in ('python', 'numpy', 'torch', 'cuda', 'cudnn', 'gpu', 'cpu_threads',
                       'transformers', 'safetensors'):
                _require(environment[predictor][key] == value, f'Historical runtime differs: {predictor}/{key}')
    print('Verifying sixteen completed pure-synthetic references...', flush=True)
    references = _synthetic_references(root, config, bind, baselines,
                                      base['validation_binding'], base['geometry'])
    code = tuple(dict.fromkeys((*base['code_sha256'], *population.CODE, *NEW_CODE)))
    for relative in code:
        bind(relative)
    return dict(schema_version=1, config=config, banks=base['banks'],
        bank_root=base['config']['bank_root'], baselines=baselines, synthetic_references=references,
        data=base['data'], source_archive_sha256=base['source_archive_sha256'],
        production_signature=base['production_signature'], selection=selection,
        selection_sha256=_signature(selection), arms=arms, jobs=jobs, settings=settings,
        runtime=environment, geometry=base['geometry'], validation_binding=base['validation_binding'],
        consumed_sha256=consumed, code_sha256={r: consumed[r] for r in code},
        cooling=dict(enabled=bool(hourly_rest), work_seconds=3600, rest_seconds=600), **FLAGS)


def _arm_budget(arm):
    return next(p for p in (10, 20, 30) if f'r{p}' in arm)


def score_job(root, output, contract, job, report):
    from .research_final_metrics import score_final_prediction
    directory = output / 'runs' / job['predictor'] / job['arm']
    prediction = directory / 'validation_predictions.npz'
    _require(_sha(prediction) == report['artifact_sha256']['validation_predictions.npz'],
             'Saved predictions changed')
    baseline = contract['baselines'][job['predictor']]
    with np.load(root / baseline['prediction_path'], allow_pickle=False) as cached:
        targets, subjects, indices = (cached[k].copy() for k in ('targets_xy', 'subject_ids', 'source_indices'))
    with np.load(prediction, allow_pickle=False) as cached:
        _require(np.array_equal(cached['targets_xy'], targets)
                 and np.array_equal(cached['subject_ids'], subjects)
                 and np.array_equal(cached['source_indices'], indices), 'Validation rows changed')
        metrics = score_final_prediction(cached['predicted_xy'], targets, subjects.tolist(),
            pixels_per_mm=2.0, geometry=contract['geometry'])
    legacy._same_metrics(report['metrics'], metrics)
    spec = next(a for a in contract['arms'] if a['id'] == job['arm'])
    result = dict(**job, status='completed', seed=11, real_budget_percent=_arm_budget(job['arm']),
        generator=job['arm'][-2:] if spec['synthetic_count'] else None,
        train_count=spec['total_count'], real_count=spec['real_count'], synthetic_count=spec['synthetic_count'],
        real_fraction_train_percent=100.0 * spec['real_count'] / spec['total_count'],
        checkpoint_policy=contract['settings'][job['predictor']]['report_checkpoint'],
        selected_epoch=report['selected_epoch'], metrics=metrics,
        delta_coordinate_rmse_mm=metrics['coordinate_rmse_mm'] - baseline['metrics']['coordinate_rmse_mm'],
        training_report_sha256=_sha(directory / 'report.json'),
        prediction_sha256=report['artifact_sha256']['validation_predictions.npz'],
        report_path=(directory / 'report.json').relative_to(root).as_posix(), **FLAGS)
    path = directory / 'final_metrics.json'
    if path.exists():
        _require(_read(path) == result, 'Cached ratio metrics differ')
    else:
        atomic_json(path, result)
    return result


def write_comparison(output, contract, results):
    fields = ('predictor', 'arm', 'status', 'generator', 'real_budget_percent',
        'real_fraction_train_percent', 'real_count', 'synthetic_count', 'train_count',
        'checkpoint_policy', 'selected_epoch', 'coordinate_rmse_mm', 'mean_euclidean_mm',
        'hit_rate_50mm_percent', 'r2_percent', 'macro_coordinate_rmse_mm',
        'delta_vs_full_real_rmse_mm', 'delta_vs_matched_real_rmse_mm')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    text = ['# C real-data ratio experiment — real outer validation\n',
        '60 new jobs: 48 fixed-size mixtures and 12 low-real controls. '
        'Four full-real and sixteen pure-synthetic reference results are reused. '
        'All new SF arms, including low-real controls, have minimum30 epochs; other models retain '
        'their registered stopping settings. No test evaluation or calibration.\n']
    for predictor in PREDICTORS:
        baseline = contract['baselines'][predictor]
        full_rmse = baseline['metrics']['coordinate_rmse_mm']
        controls = {r['real_budget_percent']: r for r in results
                    if r['predictor'] == predictor and r['synthetic_count'] == 0}
        rows = [dict(baseline, real_budget_percent=100, real_fraction_train_percent=100.0),
            *[r for r in contract['synthetic_references'] if r['predictor'] == predictor],
            *[r for r in results if r['predictor'] == predictor]]
        text += [f'\n## {predictor}\n',
            '| Arm | Real | Synthetic | Total | RMSE (mm) | MEE (mm) | Hit <=50mm (%) | Delta vs same-real control (mm) |',
            '|:---|---:|---:|---:|---:|---:|---:|---:|']
        for value in rows:
            metric = value['metrics']
            row = {key: value.get(key) for key in fields}
            for key in ('coordinate_rmse_mm', 'mean_euclidean_mm', 'hit_rate_50mm_percent', 'r2_percent'):
                row[key] = metric[key]
            row['macro_coordinate_rmse_mm'] = metric['macro_subject']['coordinate_rmse_mm']
            row['delta_vs_full_real_rmse_mm'] = metric['coordinate_rmse_mm'] - full_rmse
            control = controls.get(value['real_budget_percent'])
            delta = None if control is None else metric['coordinate_rmse_mm'] - control['metrics']['coordinate_rmse_mm']
            row['delta_vs_matched_real_rmse_mm'] = delta
            writer.writerow(row)
            delta_text = '—' if delta is None else f'{delta:+.3f}'
            text.append(f"| {value['arm']} | {value['real_count']} | {value['synthetic_count']} "
                f"| {value['train_count']} | {metric['coordinate_rmse_mm']:.3f} "
                f"| {metric['mean_euclidean_mm']:.3f} | {metric['hit_rate_50mm_percent']:.3f} | {delta_text} |")
    text += ['\nNegative RMSE differences mean improvement. Real budget is a percentage of the original '
        '13793 training rows; low-real controls themselves contain100%real inputs. Mixtures contain13793 rows. '
        'The matched real-only control uses exactly the same real rows, but fewer total samples/updates per epoch. '
        'Generators previously saw9656 real rows: this is a reduced direct predictor-data budget, not a reduced '
        'end-to-end real-information budget. Historical full-real SF has its original stopping policy. '
        'All results use one seed and four validation subjects.\n']
    legacy._atomic_text(output / 'comparison.csv', stream.getvalue())
    legacy._atomic_text(output / 'report.md', '\n'.join(text) + '\n')


def _verify_completed(output, summary, signature):
    _require(summary['signature'] == signature and summary['status'] == 'completed'
             and summary['new_training_jobs_completed'] == 60
             and summary['mixed_jobs_completed'] == 48 and summary['real_control_jobs_completed'] == 12,
             'Ratio completion differs')
    for relative, digest in summary['artifact_sha256'].items():
        _require(_sha(legacy._path(output, relative)) == digest, f'Completed ratio output changed: {relative}')


def run(root, *, hourly_rest=False):
    root = Path(root).resolve()
    output = legacy._path(root, OUTPUT)
    with _queue_lock(output):
        contract = preflight(root, hourly_rest=hourly_rest)
        signature = _signature(contract)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            saved = _read(manifest_path)
            _require(saved['signature'] == signature and saved['contract'] == contract,
                     'Code/data/runtime/queue changed; existing runs cannot be overwritten')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound ratio output exists')
            atomic_json(manifest_path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        for relative, digest in contract['code_sha256'].items():
            target = output / 'source_snapshot' / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, target)
            _require(_sha(target) == digest, 'Frozen source snapshot changed')
        if (output / 'summary.json').exists():
            summary = _read(output / 'summary.json')
            _verify_completed(output, summary, signature)
            print('All60 jobs and20 reused references are complete and verified.', flush=True)
            return summary
        sizes = dict(pyramidal_cnn=20*1024**2, sf_raw=12*1024**2,
                     tcnet_no_tcn=560*1024**2, population_readout=4*1024**2)
        remaining = sum(sizes[j['predictor']] for j in contract['jobs']
                        if not (output / 'runs' / j['predictor'] / j['arm'] / 'report.json').exists())
        _require(shutil.disk_usage(output).free >= remaining + 6*1024**3,
                 'Insufficient disk space for selected weights and resumable checkpoints')
        for name, value in (('selection.json', contract['selection']), ('baselines.json', contract['baselines']),
                            ('synthetic_references.json', contract['synthetic_references']),
                            ('queue_plan.json', dict(signature=signature, jobs=contract['jobs'], arms=contract['arms']))):
            if (output / name).exists():
                _require(_read(output / name) == value, f'Frozen metadata changed: {name}')
            else:
                atomic_json(output / name, value)
        train = validation = cooling = None
        banks, results = {}, []
        began = time.monotonic()
        active = None
        try:
            if hourly_rest:
                cooling = CoolingBudget(output / 'cooling.json', work_seconds=3600, rest_seconds=600)
            data = contract['data']
            train = load_development_split(data['archive_path'], root / data['split_dir'], 'train')
            validation = load_development_split(data['archive_path'], root / data['split_dir'], 'validation')
            conditions = legacy._conditions(root / contract['bank_root'])
            metadata = load_real_metadata(root, train)
            validate_selections(metadata, conditions, contract['selection'])
            for bank in contract['banks']:
                banks[bank['generator']] = np.load(root / bank['eeg_path'], mmap_mode='r', allow_pickle=False)
            from .c_ratio_training import run_job
            for number, job in enumerate(contract['jobs'], 1):
                active = job
                print(f"Job {number}/60: {job['predictor']} / {job['arm']}", flush=True)
                if cooling is not None:
                    cooling.check()
                atomic_json(output / 'progress.json', dict(status='running', active_job=job,
                    completed=len(results), total=60, updated_at_utc=_utc(), **FLAGS))
                view = RatioDataset(train, banks, conditions, job['arm'], contract['selection'],
                                    real_metadata=metadata)
                binding = dict(signature=signature, **job, seed=11,
                    selection_sha256=contract['selection_sha256'],
                    validation_binding=contract['validation_binding'], train_count=len(view),
                    source_archive_sha256=contract['source_archive_sha256'])
                report = run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                    destination=output / 'runs' / job['predictor'] / job['arm'],
                    settings=contract['settings'][job['predictor']], binding=binding,
                    asset_dir=root / 'assets/research_routes/vit_base_patch16_224', cooling=cooling)
                results.append(score_job(root, output, contract, job, report))
                write_comparison(output, contract, results)
            if cooling is not None:
                cooling.finish()
            artifacts = {}
            for name in ('selection.json', 'baselines.json', 'synthetic_references.json',
                         'queue_plan.json', 'comparison.csv', 'report.md'):
                artifacts[name] = _sha(output / name)
            for job in contract['jobs']:
                directory = output / 'runs' / job['predictor'] / job['arm']
                report = _read(directory / 'report.json')
                for name in ('job.json', 'report.json', 'final_metrics.json', *report['artifact_sha256']):
                    artifacts[(directory / name).relative_to(output).as_posix()] = _sha(directory / name)
            summary = dict(signature=signature, status='completed', completed_at_utc=_utc(),
                current_invocation_seconds=time.monotonic() - began, new_training_jobs_completed=60,
                mixed_jobs_completed=48, real_control_jobs_completed=12,
                baseline_results_reused=4, synthetic_results_reused=16, comparison_rows=80,
                baselines=contract['baselines'], synthetic_references=contract['synthetic_references'],
                results=results, cooling=cooling.snapshot() if cooling else None,
                artifact_sha256=artifacts, **FLAGS)
            atomic_json(output / 'summary.json', summary)
            atomic_json(output / 'progress.json', dict(status='completed', completed=60, total=60,
                updated_at_utc=_utc(), **FLAGS))
            print(f'Completed ratio experiment: {output / "report.md"}', flush=True)
            return summary
        except BaseException as error:
            atomic_json(output / 'progress.json', dict(
                status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', active_job=active,
                completed=len(results), total=60, error=f'{type(error).__name__}: {error}',
                updated_at_utc=_utc(), **FLAGS))
            raise
        finally:
            if cooling is not None:
                cooling.finish()
            if train is not None:
                train.close()
            if validation is not None:
                validation.close()
            for bank in banks.values():
                bank._mmap.close()
