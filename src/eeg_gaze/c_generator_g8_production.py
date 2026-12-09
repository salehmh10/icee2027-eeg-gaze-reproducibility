"""Build the explicitly selected G8 memory TRAIN bank; no training/evaluation.

Independent entry point: all earlier experiment sources remain immutable.
Uses the exact G6 production conditions and row-addressed waveform noise.
Only --manual-run in the companion CLI starts inference.
"""
from pathlib import Path
import math
import os
import shutil
import time

import numpy as np

from . import c_generator_g8_sampling as sampling
from . import c_generator_g8_training as training
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_g6_training import _runtime_settings
from .c_synthetic_banks import initial_noise, original_units, write_bank, _array_sha
from .c_synthetic_g5_banks import _copy_conditions

VARIANT, CHECKPOINT, EPOCH, COUNT = 'g8_memory', 'best_flow.pt', 32, 13793
WEIGHTS_SHA = '6c9575cb9f93db53d1f802841d589be65e95aff5eaa4902154fb6e1fc4efd768'
CANDIDATE = 'g8_memory_epoch_032_euler_100'
OUTPUT = f'artifacts/c_generator_g8_production_v1/{CANDIDATE}/best_flow'
G6_BANK = 'artifacts/c_generator_g6_sampling_v1/production/g6_epoch_030_euler_100/milestone_epoch_030'
VALIDATION = 'artifacts/c_generator_g8_validation_v1'
CODE = ('scripts/c_39_build_g8_bank.py', 'src/eeg_gaze/c_generator_g8_production.py',
        'src/eeg_gaze/c_generator_g8_sampling.py', 'src/eeg_gaze/c_generator_g6_sampling.py',
        'src/eeg_gaze/c_synthetic_banks.py', 'src/eeg_gaze/c_synthetic_g5_banks.py',
        'src/eeg_gaze/c_generator_control.py')
MATCH_FIELDS = ('variant', 'epoch', 'checkpoint', 'checkpoint_sha256', 'training_signature',
                'training_contract', 'reference_sha256', 'sampling_steps', 'batch_size',
                'precision', 'sampler', 'signal_clipping')


def output_path(root):
    root = Path(root).resolve()
    path = root/OUTPUT
    _require(path.resolve().is_relative_to(root), 'Production output escaped the project')
    return path


def _bind(root, consumed, relative, expected=None):
    path = root/relative
    _require(path.resolve().is_relative_to(root), 'Production input escaped the project')
    digest = _sha(path)
    _require(expected is None or digest == expected, f'Frozen input changed: {relative}')
    consumed[relative] = digest
    return digest


def _verify_validation_match(contract, validation):
    _require(validation['mode'] == 'validation' and validation['count'] == 500,
             'A completed 500-case development panel is required')
    for key in MATCH_FIELDS:
        _require(contract[key] == validation[key], f'Production/validation mismatch: {key}')


def _validation_evidence(root, contract, consumed):
    directory = sampling.output_path(root, VARIANT, CHECKPOINT)
    manifest = _read(directory/'manifest.json')
    _require(_signature(manifest['contract']) == manifest['signature'], 'Panel manifest changed')
    _verify_validation_match(contract, manifest['contract'])
    for relative, digest in manifest['contract']['code_sha256'].items():
        _bind(root, consumed, relative, digest)
    completed = sampling._verify_completed(directory, manifest['signature'])
    _require(completed is not None and completed['count'] == completed['bank']['samples'] == 500
             and completed['variant'] == VARIANT and completed['epoch'] == EPOCH,
             'Selected memory panel is incomplete')
    for name in ('manifest.json', 'summary.json', *completed['artifact_sha256']):
        _bind(root, consumed, (directory/name).relative_to(root).as_posix())

    evidence_manifest = _read(root/VALIDATION/'manifest.json')
    summary = _read(root/VALIDATION/'summary.json')
    _require(_signature(evidence_manifest['contract']) == evidence_manifest['signature']
             == summary['signature'] and summary['status'] == 'completed', 'Signal comparison is incomplete')
    report_path = f'{VARIANT}/report.json'
    _bind(root, consumed, f'{VALIDATION}/{report_path}', summary['artifact_sha256'][report_path])
    cached = _read(root/VALIDATION/report_path)
    report = cached['report']
    matches = [item for item in summary['candidates'] if item['id'] == CANDIDATE]
    _require(matches == [report] and _signature(report) == cached['report_sha256']
             and cached['identity'] == dict(signature=summary['signature'], role=f'{VARIANT}/report',
                 bank_sha256=completed['bank']['eeg_sha256'])
             and report['checkpoint_sha256'] == contract['checkpoint_sha256']
             and report['epoch'] == EPOCH, 'Signal evidence is not for these weights/panel')
    for name in ('manifest.json', 'summary.json'):
        _bind(root, consumed, f'{VALIDATION}/{name}')
    seconds = float(completed['bank']['generation_seconds'])
    _require(math.isfinite(seconds) and seconds > 0 and seconds == report['generation_seconds'],
             'Invalid observed panel timing')
    return dict(panel_signature=manifest['signature'], comparison_signature=summary['signature'],
                generation_seconds=seconds, panel_count=500, predictor_utility_evaluated=False)


def preflight(root, *, hourly_rest=False):
    """Read/hash metadata and weights only; never construct a model or decode EEG."""
    import torch
    from .c_generator_g6_sampling import preflight as g6_preflight, _load_conditions
    root = Path(root).resolve()
    output_path(root)
    _, current = training._prepare(root)
    manifest = _read(root/training.OUTPUT/'manifest.json')
    trained, signature = manifest['contract'], manifest['signature']
    _require(_signature(trained) == signature
             and {k: v for k, v in trained.items() if k != 'runtime'} == current,
             'Memory training code/data binding changed')
    training._verify_bindings(root, trained)
    for relative, digest in trained['code_sha256'].items():
        _require(_sha(root/training.OUTPUT/'source_snapshot'/relative) == digest,
                 'Memory training snapshot changed')
    reference_sha = _read(root/training.PARENT/'feature_reference.json')['sha256']
    result = training._completed(root/training.OUTPUT/VARIANT, signature, reference_sha)
    _require(result is not None and result['best_flow_epoch'] == EPOCH
             and result['artifact_sha256'][CHECKPOINT] == WEIGHTS_SHA,
             'Expected the completed, reviewed memory checkpoint at epoch 32')
    checkpoint = f'{training.OUTPUT}/{VARIANT}/{CHECKPOINT}'
    saved = torch.load(root/checkpoint, map_location='cpu', weights_only=True)
    sampling._validate_checkpoint(saved, VARIANT, trained, signature, reference_sha, EPOCH)
    del saved

    historical = g6_preflight(root, 'milestone_epoch_030.pt', mode='production', hourly_rest=False)
    consumed = dict(historical['consumed_sha256'])
    for key in ('normalization_sha256', 'split_input_sha256'):
        _require(trained[key] == historical['training_contract'][key], 'Production split differs')
    for path in (f'{training.OUTPUT}/manifest.json', f'{training.OUTPUT}/{VARIANT}/result.json'):
        _bind(root, consumed, path)
    _bind(root, consumed, checkpoint, WEIGHTS_SHA)
    source = historical['source_conditions']
    source_sha = consumed[source]
    source_manifest = _read((root/source).parent/'manifest.json')['contract']
    _require(source_manifest['samples_per_model'] == COUNT
             and source_manifest['config']['initial_seed'] == 20261117
             and source_manifest['config']['condition_seed'] == 20261118, 'Historical production seeds differ')
    old = _read(root/G6_BANK/'manifest.json')
    old_summary = _read(root/G6_BANK/'summary.json')
    _require(_signature(old['contract']) == old['signature'] == old_summary['signature']
             and old_summary['status'] == 'completed' and old_summary['bank']['samples'] == COUNT,
             'G6 comparison bank is not complete')
    for key in ('checkpoint_sha256', 'source_conditions', 'count', 'mode', 'initial_seed',
                'sampling_steps', 'batch_size', 'precision', 'sampler', 'clipping', 'normalization_sha256'):
        _require(old['contract'][key] == historical[key], f'G6 production protocol changed: {key}')
    for relative, digest in old['contract']['code_sha256'].items():
        _bind(root, consumed, relative, digest)
    for name in ('manifest.json', 'summary.json', 'conditions.json'):
        _bind(root, consumed, f'{G6_BANK}/{name}')
    _bind(root, consumed, f'{G6_BANK}/conditions.npz', source_sha)
    conditions, normalization, _ = _load_conditions(root, historical)
    _require(len(np.unique(conditions['source_index'])) == 9656
             and len(normalization['subject_to_index']) == 20, 'Unexpected TRAIN coverage')

    contract = dict(schema_version=1, variant=VARIANT, epoch=EPOCH, candidate=CANDIDATE,
        checkpoint=checkpoint, checkpoint_alias=CHECKPOINT, checkpoint_sha256=WEIGHTS_SHA,
        training_signature=signature, training_contract=trained, reference_sha256=reference_sha,
        mode='production', count=COUNT, sampling_steps=100, batch_size=4, precision='float32',
        sampler='flow_explicit_euler', signal_clipping=False, source_conditions=source,
        source_conditions_sha256=source_sha, initial_seed=20261117, condition_seed=20261118,
        noise_policy='PCG64 SeedSequence([initial_seed, bank_row]); identical to G6 production',
        condition_policy='Exact frozen inner TRAIN continuous gaze and subject IDs; same order as G6',
        hourly_rest=bool(hourly_rest), cooling_policy=dict(work_seconds=3600, rest_seconds=600),
        consumed_sha256=consumed, code_sha256={p: _sha(root/p) for p in CODE},
        selection='User-selected memory variant after the 500-case signal comparison',
        optimizer_updates=0, test_accessed=False, metrics_evaluated=False,
        data_budget_note='13793 generated rows use 9656 unique generator TRAIN conditions, with 4137 repeats.')
    contract['validation_evidence'] = _validation_evidence(root, contract, consumed)
    return contract


def disk_requirement(root, contract):
    path = output_path(root)/'bank/eeg.npy'
    allocated = path.stat().st_size if path.exists() else 0
    additional = max(0, contract['count']*128*500*4 + 4096 - allocated)
    required = additional + 1024**3
    free = shutil.disk_usage(root).free
    return dict(free_bytes=free, additional_bank_bytes=additional, required_free_bytes=required,
                sufficient=free >= required)


def _estimate(contract):
    seconds = contract['count']/500*contract['validation_evidence']['generation_seconds']
    rests = max(0, math.ceil(seconds/3600)-1) if contract['hourly_rest'] else 0
    return dict(compute_seconds=seconds, nominal_rest_count=rests,
                compute_plus_rest_seconds=seconds+600*rests, historical_extrapolation=True)


def _verify_inputs(root, contract):
    training._verify_bindings(root, contract['training_contract'])
    for relative, digest in {**contract['code_sha256'], **contract['consumed_sha256']}.items():
        _require(_sha(root/relative) == digest, f'Production input changed: {relative}')


def _verify_completed(destination, signature):
    return sampling._verify_completed(destination, signature)


def readiness(root, *, hourly_rest=False):
    from .c_generator_pilot import _runtime_identity
    root = Path(root).resolve()
    contract = preflight(root, hourly_rest=hourly_rest)
    _require(_runtime_identity('cuda') == contract['training_contract']['runtime'], 'Production runtime differs')
    destination, signature = output_path(root), _signature(contract)
    if (destination/'manifest.json').exists():
        _require(_read(destination/'manifest.json') == dict(signature=signature, contract=contract),
                 'Existing production contract differs; use the identical command')
    done = _verify_completed(destination, signature)
    disk = disk_requirement(root, contract)
    return dict(status='already_completed' if done else ('ready' if disk['sufficient'] else 'needs_disk_space'),
        variant=VARIANT, epoch=EPOCH, count=COUNT, checkpoint_sha256=WEIGHTS_SHA,
        output=str(destination), disk=disk, estimate=_estimate(contract),
        generated_samples=0, optimizer_updates=0, models_constructed=0,
        real_eeg_rows_read=0, metrics_evaluated=False, test_accessed=False)


def _bind_output(root, destination, contract, signature):
    manifest = destination/'manifest.json'
    expected = dict(signature=signature, contract=contract)
    if manifest.exists():
        _require(_read(manifest) == expected, 'Production contract changed; use the identical command')
    else:
        _require({p.name for p in destination.iterdir()} == {'queue.lock'}, 'Unbound production output')
        atomic_json(manifest, expected)
    # Manifest comes first; interrupted snapshot copies can safely resume.
    for relative, digest in contract['code_sha256'].items():
        target = destination/'source_snapshot'/relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+'.copying')
            shutil.copy2(root/relative, temporary)
            _require(_sha(temporary) == digest, 'Production source changed during snapshot')
            os.replace(temporary, target)
        _require(_sha(target) == digest, 'Production source snapshot changed')


def _produce(root, destination, contract, conditions, normalization, signature, cooling=None):
    import torch
    from .c_generator_g5_model import flow_sample
    model = None
    count, last_log = contract['count'], time.monotonic()

    def make_batch(start, end):
        nonlocal model
        if model is None:
            model, prior = sampling._load_models(root, contract, len(normalization['subject_to_index']))
            _require(prior is None, 'Memory production must not use a statistical prior')
        noise = initial_noise(contract['initial_seed'], start, end)
        torch.cuda.synchronize()
        began = time.monotonic()
        with torch.inference_mode():
            generated = flow_sample(model, torch.from_numpy(noise).to('cuda'),
                torch.as_tensor(conditions['xy_normalized'][start:end], dtype=torch.float32, device='cuda'),
                torch.as_tensor(conditions['subject_index'][start:end], dtype=torch.long, device='cuda'),
                steps=contract['sampling_steps'])
        torch.cuda.synchronize()
        return original_units(generated.cpu().numpy(), normalization), time.monotonic()-began, _array_sha(noise)

    def progress(done, cached, fresh_rows, fresh_seconds):
        nonlocal last_log
        if cooling is not None and not cached:
            cooling.flush()
        if done == count or time.monotonic()-last_log >= 30:
            rate = fresh_seconds/fresh_rows if fresh_rows else contract['validation_evidence']['generation_seconds']/500
            remaining = (count-done)*rate
            atomic_json(destination/'progress.json', dict(signature=signature, saved_samples=done, count=count,
                estimated_remaining_compute_seconds=remaining, updated_at_utc=_utc()))
            print(f'{VARIANT}: {done}/{count} saved; remaining compute ~{remaining/3600:.2f} h', flush=True)
            last_log = time.monotonic()
    try:
        return write_bank(destination/'bank', identity=dict(signature=signature, candidate=CANDIDATE,
            variant=VARIANT, epoch=EPOCH, conditions_sha256=contract['source_conditions_sha256'],
            checkpoint_sha256=contract['checkpoint_sha256']), count=count, batch_size=contract['batch_size'],
            make_batch=make_batch, progress=progress, before_batch=cooling.check if cooling else None)
    finally:
        if cooling is not None:
            cooling.flush()
        del model
        torch.cuda.empty_cache()


def run(root, *, hourly_rest=False):
    from .c_generator_g6_sampling import _load_conditions
    from .c_generator_pilot import _runtime_identity
    root = Path(root).resolve()
    print('Checking frozen memory weights and matched TRAIN conditions; no training.', flush=True)
    contract = preflight(root, hourly_rest=hourly_rest)
    _require(_runtime_identity('cuda') == contract['training_contract']['runtime'], 'Production runtime differs')
    _runtime_settings(contract['training_contract']['config'])
    signature, destination = _signature(contract), output_path(root)
    with _queue_lock(destination):
        _bind_output(root, destination, contract, signature)
        done = _verify_completed(destination, signature)
        if done:
            print('The memory bank is complete and verified; no inference repeated.', flush=True)
            return done
        _require(disk_requirement(root, contract)['sufficient'], 'Insufficient production disk space')
        conditions = _copy_conditions(root, destination, contract, signature)
        expected, normalization, _ = _load_conditions(root, contract)
        _require(set(conditions) == set(expected) and all(np.array_equal(conditions[k], expected[k]) for k in expected),
                 'Copied conditions differ from frozen TRAIN order')
        dataset = dict(signature=signature, candidate=CANDIDATE, samples_per_model=COUNT,
            channel_names=[f'E{i}' for i in range(1,129)], omitted_channel='Cz', sampling_hz=500,
            time_samples=500, eeg_units='original_archive_eeg_units', gaze_units='pixels',
            subject_to_index=normalization['subject_to_index'], conditions_sha256=contract['source_conditions_sha256'],
            unique_training_conditions=9656, repeated_conditions=4137,
            source_index_meaning='Source of TRAIN condition only; synthetic EEG has no paired real waveform',
            subject_index_usage='Generator provenance, not a gaze-predictor input',
            synthetic_only_rule='Train predictors from scratch; do not reuse real-trained predictor weights',
            budget_note=contract['data_budget_note'])
        if (destination/'dataset.json').exists():
            _require(_read(destination/'dataset.json') == dataset, 'Production dataset metadata changed')
        else:
            atomic_json(destination/'dataset.json', dataset)
        cooling = CoolingBudget(destination/'cooling.json') if hourly_rest else None
        print(f'{VARIANT}: epoch {EPOCH}, {COUNT} samples, FP32 Euler100, batch 4.', flush=True)
        print('Cooling: ten minutes after each hour of work.' if cooling else 'No scheduled rests.', flush=True)
        try:
            bank = _produce(root, destination, contract, conditions, normalization, signature, cooling)
            _verify_inputs(root, contract)
            if cooling:
                cooling.finish()
            files = ['bank/eeg.npy', 'bank/bank.json', 'bank/result.json',
                     'conditions.npz', 'conditions.json', 'dataset.json']
            result = dict(status='completed', signature=signature, variant=VARIANT, epoch=EPOCH,
                candidate=CANDIDATE, count=COUNT, mode='production', bank=bank, output=str(destination),
                optimizer_updates=0, predictors_trained=0, test_accessed=False, metrics_evaluated=False,
                real_eeg_rows_read=0, downstream_utility_evaluated=False,
                cooling_state=cooling.snapshot() if cooling else None,
                artifact_sha256={p: _sha(destination/p) for p in files}, completed_at_utc=_utc())
            atomic_json(destination/'summary.json', result)
            print(f'Memory TRAIN bank complete: {destination}', flush=True)
            return result
        except BaseException as exc:
            atomic_json(destination/'interruption.json', dict(signature=signature, type=type(exc).__name__,
                message=str(exc), at_utc=_utc(), resume='Repeat the identical command; committed chunks are retained.'))
            raise
        finally:
            if cooling:
                cooling.finish()
