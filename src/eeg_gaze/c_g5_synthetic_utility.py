"""Append12 pure-synthetic jobs after the immutable36-job G5 ratio queue.

The existing queue keeps its exact sources, manifest, bindings and checkpoints.
Only new synthetic jobs use this separate output. Both phases share one cooling
file, protected by the original queue lock. Reports combine both phases.
"""
import csv
import io
import math
from pathlib import Path
import shutil
import time

import numpy as np

from . import c_g5_predictor_utility as parent
from . import c_g5_synthetic_training as engine
from . import c_predictor_utility as legacy
from . import c_g5_bank_checks as checks
from .c_g5_utility_data import BANKS, PREDICTORS, G5Dataset
from .c_ratio_data import load_real_metadata
from .c_ratio_utility import _synthetic_references
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .development_data import load_development_split

CONFIG = 'configs/c_g5_synthetic_utility_v1.json'
OUTPUT = 'artifacts/c_g5_synthetic_utility_v1'
CODE = (CONFIG, 'scripts/c_20_train_g5_ratios_and_synthetic.py',
        'src/eeg_gaze/c_g5_synthetic_utility.py', 'src/eeg_gaze/c_g5_synthetic_training.py')
FLAGS = parent.FLAGS


def arms_and_jobs():
    arms = [dict(id=f'synthetic_{b}', family='synthetic', generator=b,
                 real_count=0, synthetic_count=13793, total_count=13793) for b in BANKS]
    jobs = [dict(predictor=p, arm=a['id']) for p in PREDICTORS for a in arms]
    return arms, jobs


def shared_cooling_path(root):
    return Path(root) / parent.OUTPUT / 'cooling.json'


def preflight(root, *, hourly_rest=False):
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    _require(config['parent_output'] == parent.OUTPUT and config['output_root'] == OUTPUT
             and config['new_jobs'] == 12 and config['combined_jobs'] == 48
             and config['samples_per_bank'] == 13793 and config['seed'] == 11
             and config['work_seconds'] == 3600 and config['rest_seconds'] == 600,
             'Unexpected append protocol')
    base = parent.preflight(root, hourly_rest=hourly_rest)
    saved = _read(root / parent.OUTPUT / 'manifest.json')
    _require(saved['contract'] == base and saved['signature'] == _signature(base) == config['parent_signature'],
             'Original ratio binding changed; do not modify or restart existing training')
    consumed = dict(base['consumed_sha256'])
    bind = checks.binder(root, consumed)
    bind(parent.OUTPUT + '/manifest.json')
    # Verify the immutable source snapshot; active progress/checkpoints are not read or changed.
    for rel, digest in base['code_sha256'].items():
        bind(f'{parent.OUTPUT}/source_snapshot/{rel}', digest)
    original_ratio_config = _read(root / 'configs/c_ratio_utility_v1.json')
    pure_references = _synthetic_references(root, original_ratio_config, bind,
        base['baselines'], base['validation_binding'], base['geometry'])
    timing = []
    for row in pure_references:
        row['family'] = 'synthetic'
        report = _read(root / row['report_path'])
        timing.append(dict(predictor=row['predictor'], family='synthetic', epoch_seconds=report['epoch_active_seconds']))
    arms, jobs = arms_and_jobs()
    settings = {p: engine.settings_for(p, root) for p in PREDICTORS}
    _require(settings == base['settings'], 'New jobs must retain the frozen predictor settings')
    extra_estimate = parent.estimate(jobs, arms, timing, hourly_rest=hourly_rest)
    total_active = {k: base['estimate']['active_hours'][k] + extra_estimate['active_hours'][k]
                    for k in ('low_hours', 'central_hours', 'high_hours')}
    total_elapsed = {k: h + (math.floor(h)*600/3600 if hourly_rest else 0) for k, h in total_active.items()}
    for rel in CODE:
        bind(rel)
    return dict(schema_version=1, config=config, parent_signature=saved['signature'],
        banks=base['banks'], baselines=base['baselines'], references=[*base['references'], *pure_references],
        data=base['data'], source_archive_sha256=base['source_archive_sha256'], selection=base['selection'],
        selection_sha256=base['selection_sha256'], settings=settings, runtime=base['runtime'],
        geometry=base['geometry'], validation_binding=base['validation_binding'], arms=arms, jobs=jobs,
        cooling=base['cooling'], cooling_path=shared_cooling_path(root).relative_to(root).as_posix(),
        estimate=extra_estimate, combined_estimate=dict(active_hours=total_active,
            with_requested_cooling_hours=total_elapsed, scope='All48 jobs from the beginning, not current remaining time'),
        parent_jobs=base['jobs'], consumed_sha256=consumed,
        code_sha256={**base['code_sha256'], **{r: consumed[r] for r in CODE}}, **FLAGS)


def disk_requirement(root, contract):
    sizes = dict(pyramidal_cnn=20*1024**2, sf_raw=12*1024**2,
                 tcnet_no_tcn=560*1024**2, population_readout=4*1024**2)
    def unfinished_size(output, jobs):
        return sum(sizes[j['predictor']] for j in jobs
                   if not (Path(root)/output/'runs'/j['predictor']/j['arm']/'report.json').exists())
    remaining = unfinished_size(OUTPUT, contract['jobs']) + unfinished_size(parent.OUTPUT, contract['parent_jobs'])
    free, reserve = shutil.disk_usage(root).free, 6*1024**3
    return dict(free_bytes=free, remaining_selected_weight_budget=remaining,
                reserve_bytes=reserve, required_free_bytes=remaining+reserve, sufficient=free >= remaining+reserve)


def write_comparison(output, contract, ratio_results, synthetic_results):
    fields = ['predictor', 'arm', 'status', 'real_count', 'synthetic_count', 'train_count', 'selected_epoch',
              'coordinate_rmse_mm', 'mean_euclidean_mm', 'hit_rate_50mm_percent', 'r2_percent',
              'delta_vs_full_real_rmse_mm']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    lines = ['# G5 ratios and pure-synthetic utility', '',
        '36 original ratio jobs plus12 pure-synthetic jobs. Original results and bindings are preserved. '
        'The60 older ratio/control results,16 older pure-synthetic results and four full-real baselines are reused. '
        'Only real outer VALIDATION is evaluated; no TEST or calibration.', '']
    for predictor in PREDICTORS:
        baseline = contract['baselines'][predictor]
        rows = [baseline, *[r for r in contract['references'] if r['predictor'] == predictor],
                *[r for r in ratio_results if r['predictor'] == predictor],
                *[r for r in synthetic_results if r['predictor'] == predictor]]
        lines += [f'## {predictor}', '',
            '| Arm | Status | Real | Synthetic | Total | RMSE (mm) | MEE (mm) | Hit <=50mm (%) |',
            '|:---|:---|---:|---:|---:|---:|---:|---:|']
        for value in rows:
            metrics = value['metrics']
            row = {k:value.get(k) for k in fields}
            row.update({k:metrics[k] for k in ('coordinate_rmse_mm','mean_euclidean_mm','hit_rate_50mm_percent','r2_percent')})
            row['delta_vs_full_real_rmse_mm'] = metrics['coordinate_rmse_mm']-baseline['metrics']['coordinate_rmse_mm']
            writer.writerow(row)
            lines.append(f"| {value['arm']} | {value['status']} | {value['real_count']} | {value['synthetic_count']} "
                f"| {value['train_count']} | {metrics['coordinate_rmse_mm']:.3f} | {metrics['mean_euclidean_mm']:.3f} "
                f"| {metrics['hit_rate_50mm_percent']:.3f} |")
        lines.append('')
    lines += ['Single seed11. Generators saw9656 real windows; ratio percentages describe predictor inputs. '
        'SF minimum30, maximum500, patience10. Same initialization and preprocessing as the completed references.']
    legacy._atomic_text(output/'comparison.csv', stream.getvalue())
    legacy._atomic_text(output/'report.md', '\n'.join(lines)+'\n')


def run_synthetic(root, *, hourly_rest=False):
    root = Path(root).resolve()
    output = root / OUTPUT
    # Both locks use one fixed order. No other process may change shared cooling.
    with _queue_lock(root / parent.OUTPUT), _queue_lock(output):
        contract = preflight(root, hourly_rest=hourly_rest)
        signature = _signature(contract)
        ratio_summary = _read(root / parent.OUTPUT / 'summary.json')
        _require(ratio_summary['status'] == 'completed' and ratio_summary['new_training_jobs_completed'] == 36
                 and ratio_summary['signature'] == contract['parent_signature'], 'Finish original ratio queue first')
        path = output/'manifest.json'
        if path.exists():
            saved = _read(path)
            _require(saved['signature'] == signature and saved['contract'] == contract, 'Append contract changed')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound append output')
            atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        if (output/'summary.json').exists():
            saved = _read(output/'summary.json')
            _require(saved['status'] == 'completed' and saved['signature'] == signature
                     and saved['pure_synthetic_jobs_completed'] == 12, 'Invalid append completion')
            for rel, digest in saved['artifact_sha256'].items():
                _require(_sha(legacy._path(output, rel)) == digest, f'Append artifact changed: {rel}')
            print('All48 jobs complete and verified; no repeat training.', flush=True)
            return saved
        disk = disk_requirement(root, contract)
        _require(disk['sufficient'], f'Need {disk["required_free_bytes"]/1e9:.2f} GB free for remaining jobs')
        for rel, digest in contract['code_sha256'].items():
            target = output/'source_snapshot'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(root/rel, target)
            _require(_sha(target) == digest, 'Append source snapshot differs')
        lineage = dict(parent_signature=contract['parent_signature'],
            parent_summary_sha256=_sha(root/parent.OUTPUT/'summary.json'), results=ratio_summary['results'])
        if (output/'ratio_results.json').exists():
            _require(_read(output/'ratio_results.json') == lineage, 'Frozen ratio results changed')
        else:
            atomic_json(output/'ratio_results.json', lineage)
        for name in ('selection', 'baselines', 'references', 'estimate', 'combined_estimate'):
            atomic_json(output/(name+'.json'), contract[name])
        atomic_json(output/'queue_plan.json', dict(signature=signature, jobs=contract['jobs'], arms=contract['arms']))
        cooling = CoolingBudget(shared_cooling_path(root), work_seconds=3600, rest_seconds=600) if hourly_rest else None
        banks, train, validation, results, active = {}, None, None, [], None
        began = time.monotonic()
        try:
            data = contract['data']
            train = load_development_split(data['archive_path'], root/data['split_dir'], 'train')
            validation = load_development_split(data['archive_path'], root/data['split_dir'], 'validation')
            conditions = legacy._conditions(root/checks.BANK_ROOT)
            real_metadata = load_real_metadata(root, train)
            for row in contract['banks']:
                banks[row['generator']] = np.load(root/row['eeg_path'], mmap_mode='r', allow_pickle=False)
            for number, job in enumerate(contract['jobs'], 1):
                active = job
                print(f"Additional job {number}/12, combined {36+number}/48: {job['predictor']} / {job['arm']}", flush=True)
                if cooling:
                    cooling.check()
                atomic_json(output/'progress.json', dict(status='running', active_job=job, completed=len(results),
                    total=12, combined_completed=36+len(results), combined_total=48, updated_at_utc=_utc(), **FLAGS))
                view = G5Dataset(train, banks, conditions, job['arm'], contract['selection'], real_metadata)
                binding = dict(signature=signature, predictor=job['predictor'], arm=job['arm'], seed=11,
                    selection_sha256=contract['selection_sha256'], validation_binding=contract['validation_binding'],
                    train_count=len(view), source_archive_sha256=contract['source_archive_sha256'])
                report = engine.run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                    destination=output/'runs'/job['predictor']/job['arm'], settings=contract['settings'][job['predictor']],
                    binding=binding, asset_dir=root/'assets/research_routes/vit_base_patch16_224', cooling=cooling)
                results.append(parent.score_job(root, output, contract, job, report))
                write_comparison(output, contract, ratio_summary['results'], results)
            if cooling:
                cooling.finish()
            files = ['ratio_results.json','selection.json','baselines.json','references.json','estimate.json',
                     'combined_estimate.json','queue_plan.json','comparison.csv','report.md']
            artifacts = {name:_sha(output/name) for name in files}
            for job in contract['jobs']:
                directory = output/'runs'/job['predictor']/job['arm']
                report = _read(directory/'report.json')
                for name, digest in report['artifact_sha256'].items():
                    artifacts[(directory/name).relative_to(output).as_posix()] = digest
                for name in ('job.json','report.json','final_metrics.json'):
                    artifacts[(directory/name).relative_to(output).as_posix()] = _sha(directory/name)
            result = dict(status='completed', signature=signature, pure_synthetic_jobs_completed=12,
                ratio_jobs_preserved=36, combined_jobs_completed=48, historical_results_reused=80,
                comparison_rows=128, results=results, completed_at_utc=_utc(),
                current_invocation_seconds=time.monotonic()-began, cooling=cooling.snapshot() if cooling else None,
                artifact_sha256=artifacts, **FLAGS)
            atomic_json(output/'summary.json', result)
            atomic_json(output/'progress.json', dict(status='completed', completed=12,total=12,combined_completed=48,combined_total=48,**FLAGS))
            print(f'All48 G5 jobs finished: {output/"report.md"}',flush=True)
            return result
        except BaseException as error:
            atomic_json(output/'progress.json', dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                active_job=active, completed=len(results),total=12,error=f'{type(error).__name__}: {error}',updated_at_utc=_utc(),**FLAGS))
            raise
        finally:
            if cooling:
                cooling.finish()
            if train is not None:
                train.close()
            if validation is not None:
                validation.close()
            for array in banks.values():
                array._mmap.close()


def run_all(root, *, hourly_rest=False):
    print('Phase1/2: resume original36 ratio jobs with their exact existing bindings.',flush=True)
    parent.run(root,hourly_rest=hourly_rest)
    print('Phase2/2: append12 pure-synthetic jobs; keep the shared hourly cooling clock.',flush=True)
    return run_synthetic(root,hourly_rest=hourly_rest)
