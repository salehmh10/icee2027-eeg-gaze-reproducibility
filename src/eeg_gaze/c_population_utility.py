"""Frozen, resumable C population-readout utility queue, without real-only retraining.

Only original outer TRAIN/VALIDATION may be opened. Synthetic banks are raw
archive units. The historical population seed11 baseline is verified and reused;
it is never used as warm-start weights. Tests and calibration are outside this run.
"""
from __future__ import annotations

import csv
import io
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .development_data import load_development_split
from .c_predictor_utility_data import make_selections, arm_specs, UtilityDataset


CONFIG = 'configs/c_population_utility_v1.json'
OUTPUT = 'artifacts/c_population_utility_v1'
PREDICTORS = ('population_readout',)
BANK_IDS = ('g1_epoch_100_ddim_100', 'g2_epoch_099_ddim_100',
            'g3_epoch_060_ddim_250', 'g4_epoch_037_ddim_250')
CODE = (CONFIG, 'scripts/c_13_train_population.py',
    'src/eeg_gaze/c_population_utility.py', 'src/eeg_gaze/c_predictor_utility_data.py',
    'src/eeg_gaze/c_population_training.py', 'src/eeg_gaze/c_predictor_utility_training.py', 'src/eeg_gaze/c_generator_control.py',
    'src/eeg_gaze/c_generator_training.py', 'src/eeg_gaze/development_data.py',
    'src/eeg_gaze/training_state.py', 'src/eeg_gaze/regression_metrics.py',
    'src/eeg_gaze/research_final_metrics.py', 'src/eeg_gaze/research_ensemble_scoring.py',
    'src/eeg_gaze/paper_cnns.py', 'src/eeg_gaze/keras_adam.py',
    'src/eeg_gaze/part_b_models.py', 'src/eeg_gaze/research_route1_models.py',
    'src/eeg_gaze/research_route4_models.py', 'src/eeg_gaze/research_routes_data.py',
    'src/eeg_gaze/research_route4_direct_full_training.py', 'src/eeg_gaze/part_b_data.py',
    'src/eeg_gaze/research_routes_common.py', 'src/eeg_gaze/research_route4_direct_full_common.py',
    'configs/research_route4_direct_full_v2.json')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False, calibration_performed=False,
             generated_samples=0, real_only_models_retrained=0, matched_real_control_trained=False)


def _path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    _require(not Path(relative).is_absolute() and path != root and path.is_relative_to(root),
             f'Unsafe project path: {relative}')
    return path


def _atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temp.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _conditions(bank_root):
    with np.load(bank_root / 'conditions.npz', allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def _validate_config(config):
    expected = dict(schema_version=1, seed=11, selection_seed=20261129,
        samples_per_bank=13793, predictors=list(PREDICTORS),
        bank_root='artifacts/c_synthetic_banks_v1/n13793',
        baseline_root='artifacts/research_final_test_v2',
        checkpoint_policy=dict(population_readout='best'),
        half_bank_generators=['g3', 'g4'], work_seconds=3600, rest_seconds=600,
        new_jobs=13, validation_samples=3009, test_evaluation=False, calibration=False,
        output_root=OUTPUT, preprocessing='train_rms', minimum_epochs=0)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k, v in expected.items()),
             'Utility settings differ from the approved thirteen-arm protocol')


def _same_metrics(left, right):
    for name in ('sample_count', 'subject_count', 'coordinate_rmse_mm', 'mean_euclidean_mm',
                 'radial_rmse_mm', 'mse_px2'):
        _require(math.isclose(left[name], right[name], rel_tol=1e-10, abs_tol=1e-8),
                 f'Cached baseline metric differs: {name}')


def _baseline_members(root, config, bind, train, validation):
    base = config['baseline_root']
    bind(f'{base}/prepared.json', config['baseline_prepared_sha256'])
    bind(f'{base}/validation_summary.json', config['baseline_validation_summary_sha256'])
    prepared = _read(root / base / 'prepared.json')
    summary = _read(root / base / 'validation_summary.json')
    _require(summary['status'] == 'completed_validation' and summary['sample_count'] == len(validation),
             'Canonical validation evaluation is incomplete')
    _require(prepared['data']['archive_sha256'] == train.archive_sha256 == validation.archive_sha256,
             'Baseline and utility source archive differ')
    references = {}
    alignment = None
    for predictor in PREDICTORS:
        choices = [m for m in prepared['members'] if m['experiment'] == predictor and m['seed'] == 11]
        _require(len(choices) == 1, 'Missing or ambiguous historical seed11 baseline')
        member = choices[0]
        bind(member['run_json_path'], member['run_json_sha256'])
        bind(member['checkpoint_path'], member['checkpoint_sha256'])
        for relative, digest in {**member.get('source_sha256', {}),
                                 **member.get('frozen_file_sha256', {})}.items():
            bind(relative.replace('\\', '/'), digest)
        original = _read(root / member['run_json_path'])
        _require(original['status'] == 'completed' and original['seed'] == 11
                 and original.get('train_count', original.get('train_samples')) == len(train),
                 'Historical real-only run is not the approved full training run')
        _require(member['checkpoint_policy'] == ('best_validation_mse'),
                 'Historical checkpoint policy differs')
        from .c_population_training import settings_for
        settings = settings_for(predictor, root)
        for key, value in original['settings'].items():
            if key in settings:
                _require(settings[key] == value, f'Population baseline setting differs: {key}')
        bind(member['transform_path'], member['transform_sha256'])
        _require(_read(root / member['transform_path'])['preprocessing'] == 'train_rms'
                 and member['parameter_count'] == 494491,
                 'Historical population preprocessing/model changed')
        stem = member['member_id'].replace('/', '__')
        record_relative = f'{base}/predictions/validation/{stem}.json'
        prediction_relative = f'{base}/predictions/validation/{stem}.npz'
        bind(record_relative, summary['prediction_record_sha256'][f'predictions/validation/{stem}.json'])
        record = _read(root / record_relative)
        bind(prediction_relative, record['prediction_sha256'])
        _require(record['status'] == 'completed' and record['split'] == 'validation'
                 and record['member_id'] == member['member_id']
                 and record['member_sha256'] == _signature(member)
                 and record['prepared_sha256'] == config['baseline_prepared_sha256']
                 and record['target_dtype'] == 'float32'
                 and record['test_arrays_accessed'] is False,
                 'Cached real-only prediction provenance differs')
        _same_metrics(record['metrics'], member['expected_validation_metrics'])
        with np.load(root / prediction_relative, allow_pickle=False) as cache:
            _require(np.array_equal(cache['source_indices'], validation.indices)
                     and tuple(cache['subject_ids'].tolist()) == tuple(validation.subject_ids)
                     and cache['predicted_xy'].shape == cache['targets_xy'].shape == (len(validation), 2)
                     and cache['targets_xy'].dtype == np.dtype('float32'),
                     'Historical baseline rows do not match current outer validation')
        if alignment is None:
            alignment = record['alignment_sha256']
        _require(alignment == record['alignment_sha256'], 'Historical baselines have different validation rows')
        references[predictor] = dict(predictor=predictor, seed=11, arm='real_only_reused',
            status='reused', train_count=len(train), real_count=len(train), synthetic_count=0,
            metrics=record['metrics'], checkpoint_policy=config['checkpoint_policy'][predictor],
            selected_epoch=member.get('epoch', member.get('best_epoch')),
            original_epochs=original['last_complete_epoch'],
            historical_elapsed_seconds=original['elapsed_seconds'], training_steps_this_run=0,
            record_path=record_relative, prediction_path=prediction_relative,
            checkpoint_path=member['checkpoint_path'], checkpoint_sha256=member['checkpoint_sha256'],
            run_json_path=member['run_json_path'], alignment_sha256=alignment,
            historical_environment=member['environment'],
            interpretation='Matching seed11 reference, not the five-seed historical average')
    return references, prepared['data']


def preflight(root, *, hourly_rest=False):
    """Hashes and metadata only: no EEG decoding, network construction or fitting."""
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    _validate_config(config)
    consumed = {}

    def bind(relative, expected=None):
        path = _path(root, relative)
        if relative not in consumed:
            before = path.stat()
            digest = _sha(path)
            after = path.stat()
            _require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                     f'Input changed while hashing: {relative}')
            consumed[relative] = digest
        _require(expected is None or consumed[relative] == expected, f'Frozen input changed: {relative}')
        return consumed[relative]

    bank_root = _path(root, config['bank_root'])
    print('Verifying four completed bank checksums and frozen real-only references...', flush=True)
    for name in ('manifest.json', 'summary.json'):
        bind(f"{config['bank_root']}/{name}")
    manifest, bank_summary = _read(bank_root / 'manifest.json'), _read(bank_root / 'summary.json')
    production = manifest['contract']
    signature = _signature(production)
    count = config['samples_per_bank']
    _require(signature == manifest['signature'] == bank_summary['signature'] == config['production_signature']
             and bank_summary['status'] == 'completed' and bank_summary['samples_per_model'] == count
             and bank_summary['total_samples'] == 4 * count
             and [r['candidate'] for r in bank_summary['banks']] == list(BANK_IDS),
             'Production bank contract, selection or completion differs')
    for relative, digest in bank_summary['artifact_sha256'].items():
        _path(bank_root, relative)
        bind(f"{config['bank_root']}/{relative}", digest)
    banks = []
    for index, name in enumerate(BANK_IDS):
        result, schema = _read(bank_root / name / 'result.json'), _read(bank_root / name / 'bank.json')
        expected_identity = dict(signature=signature, candidate=name,
            conditions_sha256=bank_summary['artifact_sha256']['conditions.npz'],
            checkpoint_sha256=production['candidates'][index]['sha256'])
        _require(result['status'] == 'completed' and result['identity'] == schema['identity'] == expected_identity
                 and result['shape'] == schema['shape'] == [count, 128, 500]
                 and result['dtype'] == schema['dtype'] == 'float32'
                 and result['units'] == schema['units'] == 'original_archive_eeg_units'
                 and result['eeg_sha256'] == bank_summary['artifact_sha256'][f'{name}/eeg.npy'],
                 'Bank units, dimensions or provenance differ')
        # NPY header and read-only mapping only; no signal row is fetched.
        mapped = np.load(bank_root / name / 'eeg.npy', mmap_mode='r', allow_pickle=False)
        try:
            _require(mapped.shape == (count, 128, 500) and mapped.dtype == np.dtype('float32'),
                     'Bank NPY header differs')
        finally:
            mapped._mmap.close()
        banks.append(dict(generator=f'g{index + 1}', candidate=name,
                          eeg_path=f"{config['bank_root']}/{name}/eeg.npy"))
    for relative, digest in production['code_sha256'].items():
        bind(relative, digest)
    conditions = _conditions(bank_root)
    from .c_generator_data import load_generator_split, load_normalization
    from .c_generator_training_data import _load_role_metadata
    from .c_synthetic_bank_evaluation import validate_conditions
    spec = load_generator_split(root)
    normalizer = load_normalization(root, 'artifacts/c_generator_normalization_v1')
    roles, _ = _load_role_metadata(spec)
    validate_conditions(conditions, spec, roles['train'], normalizer, count)
    for relative, digest in spec.input_sha256.items():
        bind(relative, digest)
    bind('artifacts/c_generator_normalization_v1/normalization.json')
    bind('artifacts/c_generator_normalization_v1/manifest.json')
    prepared = _read(root / config['baseline_root'] / 'prepared.json')
    archive = Path(prepared['data']['archive_path']).resolve()
    split_relative = prepared['data']['split_dir']
    for name in ('validation.json', 'split_manifest.json', 'split_indices.npz'):
        bind(f'{split_relative}/{name}')
    train = validation = None
    try:
        train = load_development_split(archive, root / split_relative, 'train')
        validation = load_development_split(archive, root / split_relative, 'validation')
        _require(len(train) == count and len(validation) == config['validation_samples']
                 and spec.archive_sha256 == train.archive_sha256 == validation.archive_sha256
                 and not set(train.subject_ids) & set(validation.subject_ids)
                 and set(map(int, conditions['source_index'])) <= set(map(int, train.indices)),
                 'Utility splits or bank-condition source membership differ')
        baselines, data = _baseline_members(root, config, bind, train, validation)
        validation_binding = _signature(dict(indices=validation.indices.tolist(), subjects=list(validation.subject_ids)))
    finally:
        if train is not None:
            train.close()
        if validation is not None:
            validation.close()
    selection = make_selections(conditions, config['selection_seed'])
    arms = arm_specs(count, selection)
    jobs = [dict(predictor=p, arm=arm['id']) for p in PREDICTORS for arm in arms]
    _require(len(jobs) == config['new_jobs'], 'Unexpected number of utility training jobs')
    from .c_population_training import settings_for, runtime
    settings = {p: settings_for(p, root) for p in PREDICTORS}
    for p, value in settings.items():
        _require(value['seed'] == 11 and value['max_epochs'] == 500 and value['patience'] == 10
                 and value['preprocessing'] == 'train_rms'
                 and value['report_checkpoint'] == config['checkpoint_policy'][p],
                 'Training policy must match the reused real-only baseline')
    environment = {p: runtime(settings[p]) for p in PREDICTORS}
    for predictor in PREDICTORS:
        previous_env = baselines[predictor]['historical_environment']
        for key in ('python', 'numpy', 'torch', 'cuda', 'cudnn', 'gpu', 'cpu_threads',
                    'transformers', 'safetensors'):
            if key in previous_env:
                _require(environment[predictor][key] == previous_env[key],
                         f'Runtime differs from reused {predictor} baseline: {key}')
    extra_code = ('src/eeg_gaze/c_generator_data.py', 'src/eeg_gaze/c_generator_training_data.py',
                  'src/eeg_gaze/c_synthetic_bank_evaluation.py', 'src/eeg_gaze/data/io.py')
    for relative in (*CODE, *extra_code):
        bind(relative)
    bind('configs/research_final_test_v2.json')
    geometry = _read(root / 'configs/research_final_test_v2.json')['geometry']
    return dict(schema_version=1, config=config, banks=banks, baselines=baselines,
        data=data, source_archive_sha256=prepared['data']['archive_sha256'],
        production_signature=signature, selection=selection, selection_sha256=_signature(selection),
        arms=arms, jobs=jobs, settings=settings, runtime=environment, geometry=geometry,
        validation_binding=validation_binding, consumed_sha256=consumed,
        code_sha256={relative: consumed[relative] for relative in (*CODE, *extra_code)},
        cooling=dict(enabled=bool(hourly_rest), work_seconds=3600, rest_seconds=600), **FLAGS)


def score_job(root, output, contract, job, report):
    """Reuse saved predictions to calculate the same full metrics as historical A/B."""
    from .research_final_metrics import score_final_prediction
    directory = output / 'runs' / job['predictor'] / job['arm']
    prediction_path = directory / 'validation_predictions.npz'
    _require(_sha(prediction_path) == report['artifact_sha256']['validation_predictions.npz'],
             'Utility predictions changed after training')
    baseline = contract['baselines'][job['predictor']]
    with np.load(root / baseline['prediction_path'], allow_pickle=False) as reference:
        targets = reference['targets_xy'].copy()
        subjects = reference['subject_ids'].copy()
        indices = reference['source_indices'].copy()
    with np.load(prediction_path, allow_pickle=False) as arrays:
        _require(np.array_equal(arrays['targets_xy'], targets)
                 and np.array_equal(arrays['subject_ids'], subjects)
                 and np.array_equal(arrays['source_indices'], indices),
                 'New and historical validation predictions are not row-aligned')
        metrics = score_final_prediction(arrays['predicted_xy'], targets, subjects.tolist(),
                                         pixels_per_mm=2.0, geometry=contract['geometry'])
    _same_metrics(report['metrics'], metrics)
    spec = next(a for a in contract['arms'] if a['id'] == job['arm'])
    result = dict(**job, status='completed', seed=11, train_count=spec['total_count'],
        real_count=spec['real_count'], synthetic_count=spec['synthetic_count'],
        checkpoint_policy=contract['settings'][job['predictor']]['report_checkpoint'],
        selected_epoch=report['selected_epoch'], metrics=metrics,
        delta_coordinate_rmse_mm=metrics['coordinate_rmse_mm'] - baseline['metrics']['coordinate_rmse_mm'],
        training_report_sha256=_sha(directory / 'report.json'),
        prediction_sha256=report['artifact_sha256']['validation_predictions.npz'],
        report_path=(directory / 'report.json').relative_to(root).as_posix(), **FLAGS)
    target = directory / 'final_metrics.json'
    if target.exists():
        _require(_read(target) == result, 'Cached utility metrics differ')
    else:
        atomic_json(target, result)
    return result


def write_comparison(output, baselines, results):
    fields = ('predictor', 'arm', 'status', 'real_count', 'synthetic_count', 'train_count',
        'checkpoint_policy', 'selected_epoch', 'coordinate_rmse_mm', 'mean_euclidean_mm',
        'radial_rmse_mm', 'macro_coordinate_rmse_mm', 'r2_percent', 'hit_rate_50mm_percent',
        'mean_angular_error_deg', 'delta_coordinate_rmse_mm')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    text = ['# C predictor utility — outer-real validation\n',
        'Seed11 for all models/arms. Real-only results are reused without training. '
        'Population uses best validation MSE; RMS scales and anchors are fitted on each training arm. '
        'Negative RMSE difference means improvement. No test or calibration results.\n']
    for predictor in PREDICTORS:
        baseline = baselines[predictor]
        text += [f'\n## {predictor}\n', '| Arm | Train samples | RMSE (mm) | MEE (mm) | RMSE change (mm) |',
                 '|:---|---:|---:|---:|---:|']
        for value in [baseline, *[r for r in results if r['predictor'] == predictor]]:
            metric = value['metrics']
            row = {key: value.get(key) for key in fields}
            for key in ('coordinate_rmse_mm', 'mean_euclidean_mm', 'radial_rmse_mm',
                        'r2_percent', 'hit_rate_50mm_percent', 'mean_angular_error_deg'):
                row[key] = metric[key]
            row['macro_coordinate_rmse_mm'] = metric['macro_subject']['coordinate_rmse_mm']
            row['delta_coordinate_rmse_mm'] = value.get('delta_coordinate_rmse_mm', 0.0)
            writer.writerow(row)
            text.append(f"| {value['arm']} | {value['train_count']} | {metric['coordinate_rmse_mm']:.3f} "
                        f"| {metric['mean_euclidean_mm']:.3f} | {row['delta_coordinate_rmse_mm']:+.3f} |")
    text += ['\nGenerator weights used9656distinct real rows; the reused reference used13793. '
             'The user omitted the extra matched-real control. Doubled data also increase updates per epoch. '
             'This single-seed development comparison is not a confirmatory untouched-test result.\n']
    _atomic_text(output / 'comparison.csv', stream.getvalue())
    _atomic_text(output / 'report.md', '\n'.join(text) + '\n')


def _verify_completed(output, summary, signature):
    _require(summary['signature'] == signature and summary['status'] == 'completed'
             and summary['new_training_jobs_completed'] == 13, 'Utility completion signature differs')
    for relative, digest in summary['artifact_sha256'].items():
        _require(_sha(_path(output, relative)) == digest, f'Completed utility output changed: {relative}')


def run(root, *, hourly_rest=False):
    root = Path(root).resolve()
    output = _path(root, OUTPUT)
    with _queue_lock(output):
        contract = preflight(root, hourly_rest=hourly_rest)
        signature = _signature(contract)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            saved = _read(manifest_path)
            _require(saved['signature'] == signature and saved['contract'] == contract,
                     'Code/data/runtime/queue contract changed; old output will not be overwritten')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Utility output lacks its manifest')
            atomic_json(manifest_path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        for relative, digest in contract['code_sha256'].items():
            target = output / 'source_snapshot' / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, target)
            _require(_sha(target) == digest, 'Frozen utility source snapshot changed')
        if (output / 'summary.json').exists():
            saved = _read(output / 'summary.json')
            _verify_completed(output, saved, signature)
            print('All 13 training jobs and one reused baseline are complete and verified.', flush=True)
            return saved
        # Completed jobs keep selected weights only; allow remaining weights plus
        # an active resumable Adam checkpoint and its atomic-save temporary file.
        selected_sizes = dict(population_readout=4*1024**2)
        remaining_bytes = sum(selected_sizes[j['predictor']] for j in contract['jobs']
                              if not (output / 'runs' / j['predictor'] / j['arm'] / 'report.json').exists())
        _require(shutil.disk_usage(output).free >= remaining_bytes + 512*1024**2,
                 'Insufficient disk space for remaining selected weights and resumable checkpoint')
        atomic_json(output / 'selection.json', contract['selection'])
        atomic_json(output / 'baselines.json', contract['baselines'])
        atomic_json(output / 'queue_plan.json', dict(signature=signature, jobs=contract['jobs'], arms=contract['arms']))
        cooling = CoolingBudget(output / 'cooling.json', work_seconds=3600, rest_seconds=600) if hourly_rest else None
        conditions = _conditions(root / contract['config']['bank_root'])
        banks, train, validation = {}, None, None
        began = time.monotonic()
        results = []
        active = None
        try:
            data = contract['data']
            train = load_development_split(data['archive_path'], root / data['split_dir'], 'train')
            validation = load_development_split(data['archive_path'], root / data['split_dir'], 'validation')
            for entry in contract['banks']:
                banks[entry['generator']] = np.load(root / entry['eeg_path'], mmap_mode='r', allow_pickle=False)
            from .c_population_training import run_job
            for number, job in enumerate(contract['jobs'], 1):
                active = job
                print(f"Job{number}/13: {job['predictor']} / {job['arm']}", flush=True)
                if cooling is not None:
                    cooling.check()
                atomic_json(output / 'progress.json', dict(status='running', active_job=job,
                    completed=len(results), total=13, updated_at_utc=_utc(), **FLAGS))
                view = UtilityDataset(train, banks, conditions, job['arm'], contract['selection'])
                binding = dict(signature=signature, predictor=job['predictor'], arm=job['arm'],
                    seed=11, selection_sha256=contract['selection_sha256'],
                    validation_binding=contract['validation_binding'], train_count=len(view),
                    source_archive_sha256=contract['source_archive_sha256'])
                report = run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                    destination=output / 'runs' / job['predictor'] / job['arm'],
                    settings=contract['settings'][job['predictor']], binding=binding, cooling=cooling)
                results.append(score_job(root, output, contract, job, report))
                write_comparison(output, contract['baselines'], results)
            if cooling is not None:
                cooling.finish()
            artifacts = {}
            for relative in ('selection.json', 'baselines.json', 'queue_plan.json', 'comparison.csv', 'report.md'):
                artifacts[relative] = _sha(output / relative)
            for job in contract['jobs']:
                directory = output / 'runs' / job['predictor'] / job['arm']
                report = _read(directory / 'report.json')
                for name, digest in report['artifact_sha256'].items():
                    artifacts[(directory / name).relative_to(output).as_posix()] = digest
                for name in ('report.json', 'final_metrics.json'):
                    artifacts[(directory / name).relative_to(output).as_posix()] = _sha(directory / name)
            summary = dict(signature=signature, status='completed', completed_at_utc=_utc(),
                current_invocation_seconds=time.monotonic() - began,
                new_training_jobs_completed=13, baseline_results_reused=1, comparison_rows=14,
                baselines=contract['baselines'], results=results,
                cooling=cooling.snapshot() if cooling else None, artifact_sha256=artifacts, **FLAGS)
            atomic_json(output / 'summary.json', summary)
            atomic_json(output / 'progress.json', dict(status='completed', completed=13, total=13,
                                                       updated_at_utc=_utc(), **FLAGS))
            print(f'Completed C utility training: {output / "report.md"}', flush=True)
            return summary
        except BaseException as error:
            atomic_json(output / 'progress.json', dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                active_job=active, completed=len(results), total=13, error=type(error).__name__ + ': ' + str(error),
                updated_at_utc=_utc(), **FLAGS))
            raise
        finally:
            if cooling is not None:
                cooling.finish()
            if train is not None:
                train.close()
            if validation is not None:
                validation.close()
            for array in banks.values():
                array._mmap.close()
