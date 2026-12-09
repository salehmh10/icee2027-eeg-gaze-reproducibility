"""Three G5 production banks with exact reuse of the frozen TRAIN conditions.

Only selected checkpoint bytes, metadata and cached TRAIN labels are needed.
No raw archive, validation/test arrays, optimizer or evaluator is accessed.
The existing journaled writer stores one original-unit FP32 NPY per bank;
completed chunks survive interruption without duplicate full-bank files.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import atomic_json, CoolingBudget
from .c_generator_data import load_generator_split, load_normalization
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_g5_validation import _load_model, sample_flow_batch
from .c_synthetic_banks import (_safe_path, _array_sha, _verify_summary, choose_positions,
    initial_noise, original_units, write_bank, load_completed_bank)

CONFIG = 'configs/c_synthetic_g5_banks_v1.json'
OUTPUT = 'artifacts/c_synthetic_g5_banks_v1/n13793'
CODE = (CONFIG, 'scripts/c_17_generate_g5_banks.py', 'src/eeg_gaze/c_synthetic_g5_banks.py')
VALIDATION = 'artifacts/c_generator_g5_validation_v1'
TRAINING = 'artifacts/c_generator_g5_training_v1'
OLD_BANKS = 'artifacts/c_synthetic_banks_v1/n13793'
VALIDATION_SIGNATURE = '9a94c29bb0f968f55c25c47e940e9aeaa5191e9cbf7dc67fb0353aae9406a5a9'
OLD_BANK_SIGNATURE = 'e97dabefd3da4fb4e4847ce9eb39f9a90f96f44ab12fba59bc63a1261a167dbb'
CONDITIONS_SHA = '9f2e926c1efc5212fea38bb21aba0f770454589da53880cd97813e4ae2b977f6'
APPROVED = [('g5_response', 74, 'best_flow.pt'), ('g5_base', 82, 'best_flow.pt'),
            ('g5_base', 40, 'milestone_epoch_040.pt')]


def preflight(root, *, hourly_rest=False):
    """Read/check metadata and bytes only; never construct a model or decode EEG."""
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    expected = dict(schema_version=1, samples_per_bank=13793, batch_size=4, sampling_steps=100,
        initial_seed=20261117, condition_seed=20261118, precision='float32', training_steps=0,
        sampler='flow_explicit_euler_noise_to_data_no_clipping', storage_units='original_archive_eeg_units')
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k, v in expected.items())
             and set(config) == set(expected) | {'candidates', 'selection_rationale', 'condition_policy'}
             and config['candidates'] == [dict(model=m, epoch=e, file=f) for m, e, f in APPROVED],
             'Production protocol differs from the three selected G5 checkpoints')
    _require(type(hourly_rest) is bool, 'Expected Boolean hourly-rest choice')
    config = dict(config, rest_seconds=600 if hourly_rest else 0)
    consumed = {}

    def bind(relative, expected_sha=None):
        digest = _sha(_safe_path(root, relative))
        _require(expected_sha is None or digest == expected_sha, f'Frozen file changed: {relative}')
        consumed[relative] = digest

    validation_manifest = _read(root / VALIDATION / 'manifest.json')
    validation = validation_manifest['contract']
    report = _read(root / VALIDATION / 'summary.json')
    _require(_signature(validation) == validation_manifest['signature'] == VALIDATION_SIGNATURE
             and report['status'] == 'completed' and report['signature'] == VALIDATION_SIGNATURE
             and report['synthetic_sample_count'] == 3000, 'Reviewed G5 validation is missing or changed')
    for name in ('manifest.json', 'summary.json'):
        bind(f'{VALIDATION}/{name}')
    parent, trained = validation['parent_contract'], validation['training_contract']
    training_manifest = _read(root / TRAINING / 'manifest.json')
    _require(training_manifest['contract'] == trained and
             _signature(trained) == training_manifest['signature'] == validation['training_signature'],
             'G5 training contract differs from validation')
    bind(f'{TRAINING}/manifest.json', validation['consumed_sha256'][f'{TRAINING}/manifest.json'])
    bind(trained['geometry']['path'], trained['geometry']['sha256'])
    dependencies = {**validation['dependency_code_sha256'], **validation['code_sha256']}
    for relative, digest in dependencies.items():
        bind(relative, digest)
    for relative, digest in trained['code_sha256'].items():
        bind(f'{TRAINING}/source_snapshot/{relative}', digest)
    for relative, digest in validation['code_sha256'].items():
        bind(f'{VALIDATION}/source_snapshot/{relative}', digest)

    spec = load_generator_split(root)
    load_normalization(root, 'artifacts/c_generator_normalization_v1')
    _require(parent['split_input_sha256'] == spec.input_sha256
             and trained['split_input_sha256'] == spec.input_sha256
             and parent['source_archive_sha256'] == trained['source_archive_sha256'] == spec.archive_sha256
             and parent['panel']['subject_to_index'] == spec.subject_to_index
             and trained['normalization_sha256'] == parent['normalization_sha256'],
             'G5 data split, identity mapping or normalization differs')
    for relative, digest in spec.input_sha256.items():
        bind(relative, digest)
    for name, key in [('normalization.json', 'normalization_sha256'),
                      ('manifest.json', 'normalization_manifest_sha256')]:
        bind('artifacts/c_generator_normalization_v1/' + name, parent[key])

    old_manifest = _read(root / OLD_BANKS / 'manifest.json')
    old = old_manifest['contract']
    old_summary = _read(root / OLD_BANKS / 'summary.json')
    _require(_signature(old) == old_manifest['signature'] == OLD_BANK_SIGNATURE
             and old_summary['status'] == 'completed' and old_summary['signature'] == OLD_BANK_SIGNATURE
             and old['samples_per_model'] == config['samples_per_bank']
             and old['parent_contract']['split_input_sha256'] == spec.input_sha256
             and old['parent_contract']['normalization_sha256'] == trained['normalization_sha256']
             and old['runtime'] == validation['runtime']
             and old['config']['initial_seed'] == config['initial_seed']
             and old['config']['condition_seed'] == config['condition_seed'], 'Earlier bank protocol differs')
    for name in ('manifest.json', 'summary.json'):
        bind(f'{OLD_BANKS}/{name}')
    for name in ('conditions.npz', 'conditions.json', 'dataset.json'):
        bind(f'{OLD_BANKS}/{name}', old_summary['artifact_sha256'][name])
    metadata = _read(root / OLD_BANKS / 'conditions.json')
    dataset = _read(root / OLD_BANKS / 'dataset.json')
    _require(metadata['identity'] == dict(signature=OLD_BANK_SIGNATURE, role='inner_train_conditions')
             and metadata['sha256'] == dataset['conditions_sha256'] == CONDITIONS_SHA
             and consumed[f'{OLD_BANKS}/conditions.npz'] == CONDITIONS_SHA
             and dataset['signature'] == OLD_BANK_SIGNATURE
             and dataset['subject_to_index'] == spec.subject_to_index
             and dataset['samples_per_model'] == 13793
             and dataset['unique_training_conditions'] == len(spec.train_indices) == 9656,
             'Earlier production conditions do not match the reviewed bank')
    # The production writer/noise implementation is frozen by the earlier bank.
    for relative, digest in old['code_sha256'].items():
        bind(relative, digest)

    candidates = []
    for model, epoch, filename in APPROVED:
        selected = next(c for c in validation['candidates'] if (c['model'], c['epoch']) == (model, epoch))
        quality = next(c for c in report['candidates'] if c['id'] == selected['id'])
        bind(selected['path'], selected['sha256'])
        relative = f'{TRAINING}/{model}/result.json'
        bind(relative, validation['consumed_sha256'][relative])
        result = _read(root / relative)
        _require(selected['file'] == filename and result['status'] == 'completed'
                 and result['signature'] == validation['training_signature'] and result['variant'] == model
                 and result['artifact_sha256'][filename] == selected['sha256'] == quality['checkpoint_sha256']
                 and quality['epoch'] == epoch and quality['sampler'] == 'Euler' and quality['steps'] == 100,
                 'Selected checkpoint is not the evaluated G5 weight')
        relative = f'{selected["id"]}/report.json'
        bind(f'{VALIDATION}/{relative}', report['artifact_sha256'][relative])
        cached = _read(root / VALIDATION / relative)
        _require(cached['report'] == quality and _signature(quality) == cached['report_sha256'],
                 'Checkpoint report and validation summary disagree')
        seconds = float(quality['generation_seconds'])
        _require(math.isfinite(seconds) and seconds > 0, 'Invalid historical timing')
        candidates.append(dict(selected, sampling_steps=100, historical_seconds_per_500=seconds))
    count = config['samples_per_bank']
    estimates = {c['id']: count/500*c['historical_seconds_per_500'] for c in candidates}
    seconds = sum(estimates.values())
    rests = max(0, math.ceil(seconds/3600)-1) if hourly_rest else 0
    return dict(schema_version=1, config=config, samples_per_model=count, candidates=candidates,
        validation_signature=VALIDATION_SIGNATURE, training_signature=validation['training_signature'],
        training_contract=trained, parent_contract=parent, runtime=validation['runtime'],
        numpy_version=np.__version__, source_conditions=f'{OLD_BANKS}/conditions.npz',
        source_conditions_sha256=CONDITIONS_SHA, source_dataset=f'{OLD_BANKS}/dataset.json',
        consumed_sha256=consumed, code_sha256={p: _sha(root/p) for p in CODE},
        cooling_policy=dict(work_seconds=3600, rest_seconds=config['rest_seconds'],
            boundary='After a committed batch and before fresh generation; shared across banks; no final rest'),
        estimate=dict(generation_seconds_by_bank=estimates, generation_seconds_total=seconds,
            nominal_rest_count=rests, generation_plus_rest_seconds=seconds+600*rests,
            eeg_storage_bytes=3*count*128*500*4, timing_is_historical_extrapolation=True),
        noise_policy='Same PCG64 SeedSequence([20261117, bank_row]) as G1-G4 production; distinct from validation noise.',
        scope='Three TRAIN-conditioned banks only; no raw archive, held-out arrays, evaluation or training.')


def disk_requirement(root, contract):
    """Dynamic readiness, excluded from the immutable experiment signature."""
    root = Path(root).resolve()
    output = _safe_path(root, OUTPUT)
    one = contract['samples_per_model']*128*500*4 + 4096
    needed = sum(max(0, one - (path.stat().st_size if path.exists() else 0))
                 for c in contract['candidates'] for path in [output/c['id']/'eeg.npy'])
    free = shutil.disk_usage(output if output.exists() else root).free
    required = needed + 1024**3
    return dict(free_bytes=free, additional_bank_bytes=needed, reserve_bytes=1024**3,
                required_free_bytes=required, shortage_bytes=max(0, required-free), sufficient=free >= required)


def _copy_conditions(root, output, contract, signature):
    """Copy exact old label bytes atomically; interruption is safe before metadata."""
    source = _safe_path(root, contract['source_conditions'])
    target, meta = output/'conditions.npz', output/'conditions.json'
    expected = contract['source_conditions_sha256']
    identity = dict(signature=signature, role='inner_train_conditions')
    _require(_sha(source) == expected, 'Source conditions changed')
    if meta.exists():
        saved = _read(meta)
        _require(saved['identity'] == identity and saved['sha256'] == expected and target.exists(),
                 'Stored conditions metadata changed or payload is missing')
    if not target.exists():
        temp = output/'conditions.npz.copying'
        with source.open('rb') as src, temp.open('wb') as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        _require(_sha(temp) == expected, 'Condition copy failed checksum')
        os.replace(temp, target)
    _require(_sha(target) == expected, 'Production conditions changed; refusing replacement')
    if not meta.exists():
        atomic_json(meta, dict(identity=identity, sha256=expected, created_at_utc=_utc()))
    with np.load(target, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def validate_conditions(conditions, spec, normalization, *, count, seed):
    """Check full TRAIN coverage/order, IDs, nominal-cell strata and one-time XY scaling."""
    from .c_generator_training_data import _load_role_metadata
    roles, _ = _load_role_metadata(spec)
    stimulus = roles['train'].stimulus_indices
    subjects = np.asarray([spec.subject_to_index[s] for s in spec.train_subject_ids], dtype=np.int64)
    positions = choose_positions(subjects, stimulus, count, seed)
    expected = dict(bank_row=np.arange(count), train_position=positions,
        source_index=spec.train_indices[positions], subject_index=subjects[positions],
        subject_id=np.asarray(spec.train_subject_ids)[positions], stimulus_index=stimulus[positions])
    seen, occurrence = {}, []
    for pos in positions:
        occurrence.append(seen.get(int(pos), 0))
        seen[int(pos)] = seen.get(int(pos), 0)+1
    expected['condition_occurrence'] = np.asarray(occurrence)
    _require(set(conditions) == set(expected) | {'xy_pixels', 'xy_normalized'}, 'Unexpected condition fields')
    for key, values in expected.items():
        _require(np.array_equal(conditions[key], values), f'TRAIN condition mapping differs: {key}')
    xy, normalized = conditions['xy_pixels'], conditions['xy_normalized']
    _require(xy.shape == normalized.shape == (count, 2) and xy.dtype == np.float64
             and normalized.dtype == np.float32 and np.isfinite(xy).all() and np.isfinite(normalized).all(),
             'Measured gaze must be finite float64 pixels and float32 normalized coordinates')
    rebuilt = ((xy-np.asarray(normalization['xy_mean']))/np.asarray(normalization['xy_std'])).astype(np.float32)
    _require(np.array_equal(normalized, rebuilt), 'Measured gaze normalization differs')


def _produce(root, directory, candidate, contract, conditions, normalization, identity, cooling=None):
    import torch
    model = None
    last_log = time.monotonic()
    count = contract['samples_per_model']

    def make_batch(start, end):
        nonlocal model, last_log
        if model is None:
            model = _load_model(root, candidate, contract)
        initial = initial_noise(contract['config']['initial_seed'], start, end)
        torch.cuda.synchronize()
        began = time.monotonic()
        step = 0
        def tick():
            nonlocal last_log, step
            step += 1
            if time.monotonic()-last_log >= 30:
                print(f'{candidate["id"]}: rows {start}:{end}, Euler {step}/100', flush=True)
                last_log = time.monotonic()
        normalized = sample_flow_batch(model, initial=initial,
            gaze=conditions['xy_normalized'][start:end], subjects=conditions['subject_index'][start:end],
            device='cuda', sampling_steps=100, progress=tick)
        torch.cuda.synchronize()
        duration = time.monotonic()-began
        return original_units(normalized, normalization), duration, _array_sha(initial)

    def progress(done, cached, fresh_rows, fresh_seconds):
        nonlocal last_log
        if cooling is not None and not cached:
            cooling.flush()
        rate = fresh_seconds/fresh_rows if fresh_rows else candidate['historical_seconds_per_500']/500
        if done == count or time.monotonic()-last_log >= 20:
            remaining = (count-done)*rate
            atomic_json(directory/'progress.json', dict(saved_samples=done, samples=count,
                estimated_remaining_generation_seconds=remaining, updated_at_utc=_utc()))
            print(f'{candidate["id"]}: {done}/{count} saved; remaining generation ~{remaining/3600:.2f} h', flush=True)
            last_log = time.monotonic()
    try:
        return write_bank(directory, identity=identity, count=count, batch_size=contract['config']['batch_size'],
            make_batch=make_batch, progress=progress, before_batch=cooling.check if cooling is not None else None)
    finally:
        if model is not None:
            del model
            torch.cuda.empty_cache()


def _prepare_device(contract):
    import torch
    from .c_generator_pilot import _runtime_identity
    _require(torch.cuda.is_available() and _runtime_identity('cuda') == contract['runtime'],
             'CUDA/runtime differs from validated G5; no automatic fallback')
    torch.set_num_threads(contract['parent_contract']['config']['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def run(root, *, hourly_rest=False):
    root = Path(root).resolve()
    print('Verifying three selected G5 checkpoints and frozen TRAIN conditions. No training.', flush=True)
    contract = preflight(root, hourly_rest=hourly_rest)
    signature, count = _signature(contract), contract['samples_per_model']
    output = _safe_path(root, OUTPUT)
    with _queue_lock(output):
        manifest = output/'manifest.json'
        if manifest.exists():
            saved = _read(manifest)
            _require(saved['signature'] == signature and saved['contract'] == contract,
                     'Production contract changed; resume with the identical command and files')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Output lacks its manifest')
        if (output/'summary.json').exists():
            saved = _read(output/'summary.json')
            _verify_summary(output, saved, signature)
            print('All three banks are complete and verified. No generation repeated.', flush=True)
            return saved
        disk = disk_requirement(root, contract)
        _require(disk['sufficient'], f'Insufficient D: disk space: {disk["free_bytes"]/1e9:.2f} GB free; '
            f'{disk["required_free_bytes"]/1e9:.2f} GB required including reserve. Free space and rerun the same command.')
        if not manifest.exists():
            atomic_json(manifest, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        for relative in CODE:
            target = output/'source_snapshot'/relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root/relative, target)
            _require(_sha(target) == contract['code_sha256'][relative], 'Production source snapshot changed')
        conditions = _copy_conditions(root, output, contract, signature)
        spec = load_generator_split(root)
        normalization = load_normalization(root, 'artifacts/c_generator_normalization_v1')
        validate_conditions(conditions, spec, normalization, count=count, seed=contract['config']['condition_seed'])
        dataset = _read(root/contract['source_dataset'])
        dataset.update(signature=signature, condition_source=contract['source_conditions'],
            condition_source_signature=OLD_BANK_SIGNATURE, conditions_sha256=contract['source_conditions_sha256'],
            bank_ids=[c['id'] for c in contract['candidates']], condition_rows_identical_to_previous_banks=True)
        atomic_json(output/'dataset.json', dataset)
        _prepare_device(contract)
        from threadpoolctl import threadpool_limits
        cooling = CoolingBudget(output/'cooling.json', work_seconds=3600, rest_seconds=600) if hourly_rest else None
        print('Cooling: 10 minutes after each hour across all three banks.' if hourly_rest else 'No scheduled rests.', flush=True)
        began, results = time.monotonic(), []
        try:
            with threadpool_limits(limits=contract['parent_contract']['config']['cpu_threads']):
                for index, candidate in enumerate(contract['candidates'], 1):
                    print(f'[{index}/3] {candidate["id"]}: {count} TRAIN-conditioned samples.', flush=True)
                    identity = dict(signature=signature, candidate=candidate['id'],
                        conditions_sha256=contract['source_conditions_sha256'], checkpoint_sha256=candidate['sha256'])
                    result = _produce(root, output/candidate['id'], candidate, contract, conditions,
                                      normalization, identity, cooling=cooling)
                    results.append(dict(candidate=candidate['id'], **result))
                    atomic_json(output/'progress.json', dict(signature=signature, completed_banks=index,
                        total_banks=3, last_bank=candidate['id'], updated_at_utc=_utc()))
            for relative, digest in {**contract['consumed_sha256'], **contract['code_sha256']}.items():
                _require(_sha(_safe_path(root, relative)) == digest, f'Input changed during generation: {relative}')
            hashes = {name: _sha(output/name) for name in ('conditions.npz', 'conditions.json', 'dataset.json')}
            for result in results:
                cid = result['candidate']
                hashes[f'{cid}/eeg.npy'] = result['eeg_sha256']
                for name in ('bank.json', 'result.json'):
                    hashes[f'{cid}/{name}'] = _sha(output/cid/name)
                for path in sorted((output/cid/'commits').glob('*.json')):
                    hashes[path.relative_to(output).as_posix()] = _sha(path)
            for relative in CODE:
                hashes[f'source_snapshot/{relative}'] = contract['code_sha256'][relative]
            summary = dict(signature=signature, status='completed', banks=results, samples_per_model=count,
                total_samples=3*count, channels=128, time_samples=500, training_steps=0, predictors_trained=0,
                scheduled_rest_seconds=contract['config']['rest_seconds'],
                cooling_state=cooling.snapshot() if cooling is not None else None,
                raw_source_archive_accessed=False, real_eeg_decoded=False,
                inner_heldout_labels_decoded=False, outer_heldout_labels_decoded=False,
                condition_rows_identical_to_previous_banks=True, quality_evaluation_run=False,
                quality_claim='Prior validation selected these checkpoints; downstream utility remains untested.',
                artifact_sha256=hashes, current_invocation_seconds=time.monotonic()-began,
                committed_generation_seconds=sum(r['generation_seconds'] for r in results), completed_at_utc=_utc())
            atomic_json(output/'summary.json', summary)
            print(f'All three G5 banks complete: {output / "summary.json"}', flush=True)
            return summary
        except BaseException as exc:
            atomic_json(output/'interruption.json', dict(signature=signature, type=type(exc).__name__,
                message=str(exc), at_utc=_utc(), resume='Use the identical command; only uncommitted rows repeat.'))
            raise
        finally:
            if cooling is not None:
                cooling.finish()
