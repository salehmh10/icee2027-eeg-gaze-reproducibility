"""Eight new real-only controls, after resuming the frozen G8 mixture queue."""
from pathlib import Path
import shutil
import time

from . import c_g8_extended_ratio_utility as mixtures
from . import c_g8_real_control_training as engine
from . import c_g5_predictor_utility as scoring
from . import c_predictor_utility as legacy
from .c_g8_real_control_data import G8MatchedRealDataset, PREDICTORS, arm_specs, jobs_in_order
from .c_g6_predictor_utility import write_comparison
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_ratio_data import load_real_metadata
from .development_data import load_development_split

OUTPUT = 'artifacts/c_g8_real_control_utility_v1'
CONFIG = 'configs/c_g8_real_control_utility_v1.json'
CODE = (CONFIG, 'scripts/c_46_resume_g8_with_real_controls.py',
        'src/eeg_gaze/c_g8_real_control_utility.py',
        'src/eeg_gaze/c_g8_real_control_data.py',
        'src/eeg_gaze/c_g8_real_control_training.py')
FLAGS = mixtures.FLAGS


def _verified_mixtures(root, base):
    directory = root/mixtures.OUTPUT
    saved = _read(directory/'summary.json')
    _require(saved['status'] == 'completed' and saved['signature'] == _signature(base)
             and saved['new_training_jobs_completed'] == 8,
             'Finish/resume the original eight mixtures before real controls')
    _require({(r['predictor'], r['arm']) for r in saved['results']} ==
             {(j['predictor'], j['arm']) for j in base['jobs']}
             and len(saved['results']) == 8, 'Mixture results differ')
    for relative, digest in saved['artifact_sha256'].items():
        _require(_sha(legacy._path(directory, relative)) == digest,
                 f'Completed mixture artifact changed: {relative}')
    return [dict(r, status='reused', training_steps_this_run=0) for r in saved['results']]


def preflight(root, *, require_completed_mixtures=True):
    root = Path(root).resolve()
    base = mixtures.preflight(root)
    mixtures._check_existing(root, base)
    config = _read(root/CONFIG)
    _require(config['new_jobs'] == 8 and config['seed'] == 11
             and config['arms'] == arm_specs() and config['predictors'] == list(PREDICTORS)
             and config['output_root'] == OUTPUT and config['validation_samples'] == 3009,
             'Real-control configuration differs')
    consumed = dict(base['consumed_sha256'])
    for rel, expected in config['frozen_inputs_sha256'].items():
        consumed[rel] = _sha(root/rel)
        _require(consumed[rel] == expected, f'Frozen mixture source changed: {rel}')
    for rel in CODE:
        consumed[rel] = _sha(root/rel)
    settings = {p: engine.settings_for(p, root) for p in PREDICTORS}
    _require(settings == base['settings'], 'Matched-control predictor settings differ')
    completed = (root/mixtures.OUTPUT/'summary.json').exists()
    if require_completed_mixtures:
        _require(completed, 'Mixtures must complete first; use the combined launcher')
    extra = _verified_mixtures(root, base) if completed else []
    if completed:
        for name in ('manifest.json', 'summary.json'):
            rel = mixtures.OUTPUT+'/'+name
            consumed[rel] = _sha(root/rel)
    contract = dict(schema_version=1, protocol_id='g8_memory_matched_real_r40_r50_v1',
        config=config, mixture_signature=_signature(base), data=base['data'],
        source_archive_sha256=base['source_archive_sha256'],
        selection=base['selection'], selection_sha256=base['selection_sha256'],
        historical_selection=base['historical_selection'], baselines=base['baselines'],
        references=base['references']+extra, settings=settings, runtime=base['runtime'],
        geometry=base['geometry'], validation_binding=base['validation_binding'],
        arms=arm_specs(), jobs=jobs_in_order(), cooling_path=base['cooling_path'],
        consumed_sha256=consumed,
        code_sha256={p: h for p, h in consumed.items() if p.startswith(('src/', 'scripts/', 'configs/'))},
        **FLAGS)
    return contract, base


def disk_requirement(root, contract):
    sizes = dict(pyramidal_cnn=20*1024**2, sf_raw=12*1024**2,
                 tcnet_no_tcn=560*1024**2, population_readout=4*1024**2)
    remaining = sum(sizes[j['predictor']] for j in contract['jobs']
        if not (Path(root)/OUTPUT/'runs'/j['predictor']/j['arm']/'report.json').exists())
    free, required = shutil.disk_usage(root).free, remaining+6*1024**3
    return dict(free_bytes=free, required_free_bytes=required, sufficient=free >= required)


def _check_existing(root, contract):
    path = root/OUTPUT/'manifest.json'
    if path.exists():
        saved = _read(path)
        _require(saved['contract'] == contract and saved['signature'] == _signature(contract),
                 'Real-control contract changed; preserve existing results')


def readiness(root):
    root = Path(root).resolve()
    contract, base = preflight(root, require_completed_mixtures=False)
    if (root/mixtures.OUTPUT/'summary.json').exists():
        _check_existing(root, contract)
    done = [j for j in base['jobs'] if (root/mixtures.OUTPUT/'runs'/j['predictor']/j['arm']/'report.json').exists()]
    return dict(status='ready', mixture_jobs_with_reports=len(done), total_mixture_jobs=8,
        new_real_only_jobs=8, real_only_arms=contract['arms'],
        real_rows='Exactly the frozen real rows of the corresponding mixture, without duplication',
        mixture_disk=mixtures.disk_requirement(root, base), real_control_disk=disk_requirement(root, contract),
        training_steps=0, models_constructed=0, real_eeg_rows_read=0, **FLAGS)


def _run_locked(root, contract):
    output, signature = root/OUTPUT, _signature(contract)
    _check_existing(root, contract)
    if (output/'summary.json').exists():
        saved = _read(output/'summary.json')
        _require(saved['status'] == 'completed' and saved['signature'] == signature
                 and saved['new_real_only_jobs_completed'] == 8, 'Invalid real-control completion')
        for rel, digest in saved['artifact_sha256'].items():
            _require(_sha(legacy._path(output, rel)) == digest, 'Completed real-control artifact changed')
        print('All eight real-only controls are complete and verified.', flush=True)
        return saved
    _require(disk_requirement(root, contract)['sufficient'], 'Insufficient disk space')
    if not (output/'manifest.json').exists():
        _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound real-control output')
        atomic_json(output/'manifest.json', dict(signature=signature, contract=contract, created_at_utc=_utc()))
    for rel, digest in contract['code_sha256'].items():
        target = output/'source_snapshot'/rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/rel, target)
        _require(_sha(target) == digest, 'Real-control source snapshot changed')
    for name in ('selection', 'references', 'baselines'):
        atomic_json(output/(name+'.json'), contract[name])
    atomic_json(output/'queue_plan.json', dict(signature=signature, jobs=contract['jobs'], arms=contract['arms']))
    cooling = CoolingBudget(root/contract['cooling_path'], work_seconds=3600, rest_seconds=600)
    train = validation = None
    results, active = [], None
    began = time.monotonic()
    try:
        data = contract['data']
        train = load_development_split(data['archive_path'], root/data['split_dir'], 'train')
        validation = load_development_split(data['archive_path'], root/data['split_dir'], 'validation')
        metadata = load_real_metadata(root, train)
        conditions = legacy._conditions(root/mixtures.historical.parent.BANK_ROOT)
        for number, job in enumerate(contract['jobs'], 1):
            active = job
            print(f'Real-only job {number}/8: {job["predictor"]} / {job["arm"]}', flush=True)
            cooling.check()
            atomic_json(output/'progress.json', dict(status='running', active_job=job,
                completed=len(results), total=8, updated_at_utc=_utc(), **FLAGS))
            view = G8MatchedRealDataset(train, conditions, job['arm'], contract['selection'],
                metadata, contract['historical_selection'])
            binding = dict(signature=signature, predictor=job['predictor'], arm=job['arm'], seed=11,
                selection_sha256=contract['selection_sha256'], validation_binding=contract['validation_binding'],
                train_count=len(view), source_archive_sha256=contract['source_archive_sha256'])
            report = engine.run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                destination=output/'runs'/job['predictor']/job['arm'], settings=contract['settings'][job['predictor']],
                binding=binding, asset_dir=root/'assets/research_routes/vit_base_patch16_224', cooling=cooling)
            results.append(scoring.score_job(root, output, contract, job, report))
            write_comparison(output, contract, results)
        cooling.finish()
        artifacts = {n: _sha(output/n) for n in
            ('selection.json', 'references.json', 'baselines.json', 'queue_plan.json', 'comparison.csv')}
        for job in contract['jobs']:
            directory = output/'runs'/job['predictor']/job['arm']
            report = _read(directory/'report.json')
            for name, digest in report['artifact_sha256'].items():
                artifacts[(directory/name).relative_to(output).as_posix()] = digest
            for name in ('job.json', 'report.json', 'final_metrics.json'):
                artifacts[(directory/name).relative_to(output).as_posix()] = _sha(directory/name)
        saved = dict(status='completed', signature=signature, new_real_only_jobs_completed=8,
            preserved_g8_jobs=24, comparison_rows=36, results=results,
            validation_samples=3009, validation_role='real_outer_validation',
            completed_at_utc=_utc(), current_invocation_seconds=time.monotonic()-began,
            cooling=cooling.snapshot(), artifact_sha256=artifacts, **FLAGS)
        atomic_json(output/'summary.json', saved)
        atomic_json(output/'progress.json', dict(status='completed', completed=8, total=8, **FLAGS))
        print('Real controls complete:', output/'comparison.csv', flush=True)
        return saved
    except BaseException as error:
        atomic_json(output/'progress.json', dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
            active_job=active, completed=len(results), total=8, error=f'{type(error).__name__}: {error}',
            updated_at_utc=_utc(), **FLAGS))
        raise
    finally:
        cooling.finish()
        for split in (train, validation):
            if split is not None:
                split.close()


def run(root):
    root = Path(root).resolve()
    with _queue_lock(root/mixtures.historical.parent.OUTPUT), _queue_lock(root/mixtures.historical.OUTPUT), \
            _queue_lock(root/mixtures.OUTPUT), _queue_lock(root/OUTPUT):
        contract, _ = preflight(root)
        return _run_locked(root, contract)
