"""Production C training banks; selected frozen models, bounded resumable writes.

Only inner-TRAIN labels are decoded. No real EEG is mapped, no held-out labels
are decoded, and no optimizer is created. Every generated four-row chunk is
flushed before its checksum commit. One uncompressed memory-mapped NPY per
model avoids keeping or duplicating the complete EEG bank in RAM/on disk.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import atomic_json, CoolingBudget
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_data import load_generator_split, load_normalization
from .c_generator_validation import _cached_npz

CONFIG = 'configs/c_synthetic_banks_v1.json'
OUTPUT = 'artifacts/c_synthetic_banks_v1'
CODE = (CONFIG, 'scripts/c_09_generate_synthetic_banks.py', 'src/eeg_gaze/c_synthetic_banks.py')
G4_VALIDATION = 'artifacts/c_generator_g4_validation_v1'
APPROVED = [('g1', 100, 100), ('g2', 99, 100), ('g3', 60, 250), ('g4', 37, 250)]
G4_REFERENCE_SIGNATURE = 'a937c77b7f382cc5fe632b611d6b4a616d8a31a95cb29f88c34433c77d42a5a3'


def _safe_path(root, relative):
    path = (root / relative).resolve()
    _require(not Path(relative).is_absolute() and path.is_relative_to(root) and path != root,
             f'Path escapes expected directory: {relative}')
    return path


def preflight(root, samples_per_model=None, *, hourly_rest=False):
    """Metadata/checksums only. Check selected weights, not old signal banks."""
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    _require(config['schema_version'] == 1 and config['batch_size'] == 4
             and config['initial_seed'] == 20261117 and config['condition_seed'] == 20261118
             and config['training_steps'] == config['rest_seconds'] == 0
             and config['precision'] == 'float32'
             and config['sampler'] == 'ddim_velocity_eta0_no_clipping'
             and config['storage_units'] == 'original_archive_eeg_units'
             and config['default_samples_per_model'] == 13793
             and config['allowed_samples_per_model'] == [9656, 13793]
             and [(c['model'], c['epoch'], c['sampling_steps']) for c in config['candidates']] == APPROVED,
             'Production protocol differs from the selected checkpoints/settings')
    count = config['default_samples_per_model'] if samples_per_model is None else samples_per_model
    _require(type(count) is int and count in config['allowed_samples_per_model'], 'Unsupported bank size')
    _require(type(hourly_rest) is bool, 'Expected a Boolean hourly-rest option')
    # The file supplies the default; the explicit CLI choice is frozen in this run's contract.
    config = dict(config, rest_seconds=600 if hourly_rest else 0)
    consumed = {}

    def bind(relative, expected=None):
        digest = _sha(_safe_path(root, relative))
        _require(expected is None or digest == expected, f'Frozen file changed: {relative}')
        consumed[relative] = digest
        return digest

    reference = _read(root / G4_VALIDATION / 'manifest.json')
    g4 = reference['contract']
    _require(reference['signature'] == _signature(g4) == G4_REFERENCE_SIGNATURE,
             'G4 validation contract differs from the reviewed experiment')
    parent = g4['parent_contract']
    spec = load_generator_split(root)
    load_normalization(root, 'artifacts/c_generator_normalization_v1')
    _require(parent['split_input_sha256'] == spec.input_sha256
             and parent['source_archive_sha256'] == spec.archive_sha256
             and parent['panel']['subject_to_index'] == spec.subject_to_index,
             'Generator split/source/identity mapping changed')
    for relative, digest in spec.input_sha256.items():
        bind(relative, digest)
    for name, key in [('normalization.json', 'normalization_sha256'),
                      ('manifest.json', 'normalization_manifest_sha256')]:
        bind('artifacts/c_generator_normalization_v1/' + name, parent[key])
    for relative, digest in {**g4['dependency_code_sha256'], **g4['code_sha256']}.items():
        bind(relative, digest)
    bind(f'{G4_VALIDATION}/manifest.json')
    reports = {}
    for name, relative, signature in [
        ('original', 'artifacts/c_generator_validation_v1/summary.json', g4['parent_signature']),
        ('g3', 'artifacts/c_generator_sampler_check_v1/summary.json', g4['short_signature']),
        ('g4', f'{G4_VALIDATION}/summary.json', reference['signature'])]:
        bind(relative, g4['consumed_sha256'].get(relative))
        report = _read(root / relative)
        _require(report['status'] == 'completed' and report['signature'] == signature,
                 f'Validation incomplete: {name}')
        reports[name] = report

    trainings = {}
    for name, relative, expected in [
        ('original', 'artifacts/c_generator_training_v1', parent['training_signature']),
        ('g4', 'artifacts/c_generator_g4_training_v1', g4['training_signature'])]:
        for filename in ('manifest.json', 'summary.json'):
            bind(f'{relative}/{filename}', g4['consumed_sha256'].get(f'{relative}/{filename}'))
        manifest = _read(root / relative / 'manifest.json')
        trained = manifest['contract']
        completed = _read(root / relative / 'summary.json')
        _require(manifest['signature'] == _signature(trained) == expected
                 and completed['status'] == 'completed' and completed['signature'] == expected
                 and trained['normalization_sha256'] == parent['normalization_sha256']
                 and trained['runtime'] == g4['runtime'], 'Training provenance differs')
        bind(trained['geometry']['path'], trained['geometry']['sha256'])
        for source, digest in trained['code_sha256'].items():
            bind(source, digest)
            _require(_sha(root / relative / 'source_snapshot' / source) == digest,
                     f'Training source snapshot changed: {source}')
        trainings[name] = completed

    candidates = []
    for model, epoch, steps in APPROVED:
        selection = next(c for c in (g4['candidates'] if model == 'g4' else parent['candidates'])
                         if c['model'] == model and c['epoch'] == epoch)
        bind(selection['path'], selection['sha256'])
        training = trainings['g4' if model == 'g4' else 'original']
        result = next(row for row in training['models'] if row['model'] == model)
        recorded = {**result['artifact_sha256'], **result['checkpoint_sha256']}
        _require(recorded.get(selection['file']) == selection['sha256'], 'Selected weight is unrecorded')
        if model == 'g3':
            quality = reports['g3']['comparison']
            _require(reports['g3']['checkpoint']['sha256'] == selection['sha256']
                     and reports['g3']['sampling']['comparison_steps'] == steps, 'G3 reference differs')
        else:
            report = reports['g4' if model == 'g4' else 'original']
            quality = next(c for c in report['candidates'] if c['model'] == model and c['epoch'] == epoch)
            _require(quality['checkpoint_sha256'] == selection['sha256'], 'Quality report weight differs')
        seconds = float(quality['generation_seconds'])
        _require(np.isfinite(seconds) and seconds > 0, 'Invalid historical timing')
        candidates.append(dict(selection, id=f'{model}_epoch_{epoch:03d}_ddim_{steps}',
                               sampling_steps=steps, historical_seconds_per_500=seconds))
    estimates = {c['model']: count / 500 * c['historical_seconds_per_500'] for c in candidates}
    nominal_rests = max(0, math.ceil(sum(estimates.values()) / 3600)-1) if hourly_rest else 0
    return dict(schema_version=1, config=config, samples_per_model=count, candidates=candidates,
        cooling_policy=dict(work_seconds=3600, rest_seconds=config['rest_seconds'],
                            boundary='Before the next uncommitted batch; shared across models; no final rest'),
        parent_contract=parent, training_contract=g4['training_contract'],
        training_signature=g4['training_signature'], runtime=g4['runtime'], numpy_version=np.__version__,
        consumed_sha256=consumed, code_sha256={p: _sha(root / p) for p in CODE},
        estimate=dict(generation_seconds_by_model=estimates, generation_seconds_total=sum(estimates.values()),
                      nominal_rest_count=nominal_rests,
                      generation_plus_rest_seconds=sum(estimates.values()) + nominal_rests*600,
                      eeg_storage_bytes=4 * count * 128 * 500 * 4, timing_is_historical_extrapolation=True),
        scope='Only inner-TRAIN conditions; fresh noise; no real EEG, held-out labels or predictor training',
        data_budget_note='Generator fit used 9656 real rows. A/B used 13793. Equal bank sizes do not equalize real information budgets.',
        noise_policy='Independent PCG64 SeedSequence([initial_seed, bank_row]) per row; shared across four models')


def choose_positions(subjects, stimulus, count, seed):
    """Preserve empirical subject/cell proportions; include every TRAIN row."""
    subjects, stimulus = np.asarray(subjects), np.asarray(stimulus)
    n = len(subjects)
    _require(n > 0 and stimulus.shape == (n,) and type(count) is int and n <= count <= 2*n,
             'Expected one full TRAIN pass and at most one top-up')
    rng = np.random.default_rng(seed)
    keys = sorted(set(zip(subjects.tolist(), stimulus.tolist())))
    groups = [np.flatnonzero((subjects == s) & (stimulus == t)) for s, t in keys]
    extra = count-n
    quotas = np.array([len(g)*extra/n for g in groups])
    allocation = np.floor(quotas).astype(np.int64)
    # Random tie-breaking is seeded; largest remainders sum to exact total.
    order = rng.permutation(len(groups))
    order = order[np.argsort(-(quotas-allocation)[order], kind='stable')]
    allocation[order[:extra-int(allocation.sum())]] += 1
    extras = [rng.choice(group, size=int(amount), replace=False) for group, amount in zip(groups, allocation)]
    positions = np.concatenate([np.arange(n, dtype=np.int64), *extras])
    _require(len(positions) == count, 'Condition allocation count differs')
    return positions[rng.permutation(count)]


def read_training_conditions(spec, normalization, *, count, seed):
    """Map ONLY labels.npy; only authorized TRAIN rows are indexed."""
    from .c_generator_training_data import _load_role_metadata
    from .development_data import _member_headers, _verified_archive_hash, _stat_key
    roles, _ = _load_role_metadata(spec)
    role = roles['train']
    subjects = np.array([spec.subject_to_index[s] for s in spec.train_subject_ids], dtype=np.int64)
    positions = choose_positions(subjects, role.stimulus_indices, count, seed)
    stamp = _verified_archive_hash(spec.archive_path, spec.archive_sha256)
    descriptors = _member_headers(spec.archive_path)
    _require(tuple(descriptors['EEG.npy']['shape']) == spec.archive_shape
             and _stat_key(spec.archive_path) == stamp, 'Source changed before label access')
    labels = np.memmap(spec.archive_path, mode='r', **descriptors['labels.npy'])
    try:
        # Copy only selected training rows; repeated conditions reuse this small array.
        chosen = np.array(labels[spec.train_indices], copy=True)
        _require(np.array_equal(chosen[:, 0], spec.stored_label_ids)
                 and np.isfinite(chosen[:, 1:3]).all(), 'TRAIN labels changed or are nonfinite')
        _require(_stat_key(spec.archive_path) == stamp, 'Source changed during label access')
        xy = np.asarray(chosen[positions, 1:3], dtype=np.float64)
    finally:
        labels._mmap.close()
    normalized = ((xy-np.asarray(normalization['xy_mean'])) / np.asarray(normalization['xy_std'])).astype(np.float32)
    _require(np.isfinite(normalized).all(), 'Normalized gaze overflow')
    seen, occurrence = {}, []
    for pos in positions:
        pos = int(pos)
        occurrence.append(seen.get(pos, 0))
        seen[pos] = seen.get(pos, 0)+1
    return dict(bank_row=np.arange(count, dtype=np.int64), train_position=positions,
        source_index=spec.train_indices[positions], subject_index=subjects[positions],
        subject_id=np.asarray(spec.train_subject_ids)[positions],
        stimulus_index=role.stimulus_indices[positions], condition_occurrence=np.array(occurrence, dtype=np.int64),
        xy_pixels=xy, xy_normalized=normalized)


def initial_noise(seed, start, end, channels=128, time_samples=500):
    """Random-access noise; independent of batch size, model and resume point."""
    _require(type(seed) is int and seed >= 0 and 0 <= start < end, 'Invalid noise address')
    return np.stack([np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, row])))
                     .standard_normal((channels, time_samples), dtype=np.float32)
                     for row in range(start, end)])


def original_units(eeg, normalization):
    _require(eeg.ndim == 3 and eeg.shape[1] == len(normalization['eeg_mean']), 'EEG shape differs')
    values = (eeg.astype(np.float64) * np.asarray(normalization['eeg_std'])[None, :, None]
              + np.asarray(normalization['eeg_mean'])[None, :, None]).astype(np.float32)
    _require(np.isfinite(values).all(), 'Generated signal overflows original units')
    return values


def _array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _flush_eeg(array, path):
    array.flush()
    with path.open('r+b') as stream:
        os.fsync(stream.fileno())


def write_bank(directory, *, identity, count, batch_size, make_batch, progress=None,
               channels=128, time_samples=500, before_batch=None):
    """Journaled single NPY; callbacks are called ONLY for uncommitted chunks.

    make_batch(start,end) returns EEG in original units, seconds, noise checksum.
    A valid commit is never silently regenerated, including after corruption.
    An uncommitted chunk can be rewritten after interruption.
    before_batch runs only before fresh generation, after earlier chunks are
    committed. It may rest without contaminating generation timings.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _require(count > 0 and batch_size > 0 and channels > 0 and time_samples > 0, 'Invalid dimensions')
    descriptor = dict(identity=identity, shape=[count, channels, time_samples], dtype='float32',
                      axis_order=['sample', 'channel', 'time'], units='original_archive_eeg_units', batch_size=batch_size)
    metadata, data_path = directory / 'bank.json', directory / 'eeg.npy'
    if metadata.exists():
        _require(_read(metadata) == descriptor, 'Bank identity/schema changed; preserve prior output')
    else:
        _require(not any(directory.iterdir()), 'Bank has output without its descriptor')
        atomic_json(metadata, descriptor)
    commits = directory / 'commits'
    commits.mkdir(exist_ok=True)
    expected_names = {f'{start:08d}.json' for start in range(0, count, batch_size)}
    _require({p.name for p in commits.glob('*.json')} <= expected_names, 'Unexpected committed chunk')
    if not data_path.exists():
        _require(not any(commits.glob('*.json')), 'Committed bank data is missing')
        temporary = directory / 'eeg.npy.initializing'
        _require(shutil.disk_usage(directory).free >= count*channels*time_samples*4 + 512*1024**2,
                 'Insufficient disk space for this bank')
        new = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32,
                                        shape=(count, channels, time_samples))
        try:
            _flush_eeg(new, temporary)
        finally:
            new._mmap.close()
        os.replace(temporary, data_path)
    eeg = np.load(data_path, mmap_mode='r+', allow_pickle=False)
    try:
        _require(eeg.shape == (count, channels, time_samples) and eeg.dtype == np.float32
                 and eeg.flags.c_contiguous, 'On-disk bank has the wrong shape/dtype')
        seconds, new_rows, new_seconds = 0.0, 0, 0.0
        # Check all commits before generating anything (including non-prefix commits).
        saved = {}
        for start in range(0, count, batch_size):
            end = min(start+batch_size, count)
            path = commits / f'{start:08d}.json'
            if path.exists():
                record = _read(path)
                _require(record['identity'] == identity and record['start'] == start and record['end'] == end
                         and record['eeg_sha256'] == _array_sha(eeg[start:end])
                         and np.isfinite(record['generation_seconds']) and record['generation_seconds'] >= 0,
                         f'Committed chunk changed: {path}')
                saved[start] = record
        if (directory / 'result.json').exists():
            result = _read(directory / 'result.json')
            _require(result['status'] == 'completed' and result['identity'] == identity
                     and len(saved) == len(expected_names) and result['eeg_sha256'] == _sha(data_path),
                     'Completed bank is inconsistent')
            return result
        for start in range(0, count, batch_size):
            end = min(start+batch_size, count)
            cached = start in saved
            if cached:
                record = saved[start]
            else:
                if before_batch is not None:
                    before_batch()
                batch, duration, noise_sha = make_batch(start, end)
                _require(batch.shape == (end-start, channels, time_samples) and batch.dtype == np.float32
                         and np.isfinite(batch).all() and np.isfinite(duration) and duration >= 0,
                         'Invalid generated batch; no commit made')
                eeg[start:end] = batch
                _flush_eeg(eeg, data_path)
                record = dict(identity=identity, start=start, end=end, eeg_sha256=_array_sha(batch),
                              generation_seconds=float(duration), initial_noise_sha256=noise_sha)
                atomic_json(commits / f'{start:08d}.json', record)
                new_rows += end-start
                new_seconds += duration
            seconds += record['generation_seconds']
            if progress is not None:
                progress(end, cached, new_rows, new_seconds)
        result = dict(status='completed', identity=identity, samples=count, shape=list(eeg.shape),
                      dtype='float32', units='original_archive_eeg_units', eeg_file='eeg.npy',
                      eeg_sha256=_sha(data_path), generation_seconds=seconds, completed_at_utc=_utc())
        atomic_json(directory / 'result.json', result)
        return result
    finally:
        eeg._mmap.close()


def _produce(root, directory, candidate, contract, conditions, normalization, identity, cooling=None):
    import torch
    from .c_generator_pilot import cosine_alpha_bar
    from .c_generator_g4_validation import sample_ddim_batch, _load_model as load_g4
    from .c_generator_full_sampling import _load_model as load_original
    model, schedule = None, None
    last_log = time.monotonic()
    count = contract['samples_per_model']

    def make_batch(start, end):
        nonlocal model, schedule, last_log
        if model is None:
            model = (load_g4 if candidate['model'] == 'g4' else load_original)(root, candidate, contract)
            schedule = cosine_alpha_bar('cuda')
        initial = initial_noise(contract['config']['initial_seed'], start, end)
        torch.cuda.synchronize()
        began = time.monotonic()
        step = 0
        def tick():
            nonlocal last_log, step
            step += 1
            if time.monotonic()-last_log >= 30:
                print(f'{candidate["id"]}: rows {start}:{end}, step {step}/{candidate["sampling_steps"]}', flush=True)
                last_log = time.monotonic()
        normalized = sample_ddim_batch(model, alpha_bar=schedule, initial=initial,
            gaze=conditions['xy_normalized'][start:end], subjects=conditions['subject_index'][start:end],
            device='cuda', sampling_steps=candidate['sampling_steps'], progress=tick)
        torch.cuda.synchronize()
        duration = time.monotonic()-began
        return original_units(normalized, normalization), duration, _array_sha(initial)

    def progress(done, cached, fresh_rows, fresh_seconds):
        nonlocal last_log
        if cooling is not None and not cached:
            cooling.flush()  # Persist work at the same four-row commit boundary.
        rate = fresh_seconds/fresh_rows if fresh_rows else candidate['historical_seconds_per_500']/500
        remaining = (count-done)*rate
        if done == count or time.monotonic()-last_log >= 20:
            atomic_json(directory / 'progress.json', dict(saved_samples=done, samples=count,
                estimated_remaining_generation_seconds=remaining, updated_at_utc=_utc()))
            print(f'{candidate["id"]}: {done}/{count} saved, remaining generation ~{remaining/3600:.2f} h', flush=True)
            last_log = time.monotonic()
    try:
        return write_bank(directory, identity=identity, count=count, batch_size=contract['config']['batch_size'],
                          make_batch=make_batch, progress=progress,
                          before_batch=cooling.check if cooling is not None else None)
    finally:
        del model
        torch.cuda.empty_cache()


def load_completed_bank(directory, *, verify=True):
    """Return (EEG memmap, conditions) without loading the whole bank into RAM.

    EEG is [N,128,500] in original units. xy_pixels is the regression target.
    subject_index is generator provenance, NOT a gaze-predictor input.
    Close eeg._mmap after use. Further predictor preprocessing is fitted only
    on its permitted training data; do not inverse-normalize EEG again.
    """
    directory = Path(directory).resolve()
    result, metadata = _read(directory / 'result.json'), _read(directory / 'bank.json')
    _require(result['status'] == 'completed' and result['identity'] == metadata['identity'], 'Bank incomplete')
    condition_path = directory.parent / 'conditions.npz'
    if verify:
        _require(_sha(directory / 'eeg.npy') == result['eeg_sha256'], 'Bank EEG checksum differs')
        _require(_sha(condition_path) == result['identity']['conditions_sha256'], 'Bank conditions changed')
    with np.load(condition_path, allow_pickle=False) as source:
        conditions = {key: source[key].copy() for key in source.files}
    eeg = np.load(directory / 'eeg.npy', mmap_mode='r', allow_pickle=False)
    if eeg.shape != tuple(metadata['shape']) or len(eeg) != len(conditions['xy_pixels']):
        eeg._mmap.close()
        raise ValueError('Bank shape/condition count differs')
    return eeg, conditions


def _verify_summary(output, summary, signature):
    _require(summary['status'] == 'completed' and summary['signature'] == signature, 'Invalid bank summary')
    for relative, digest in summary['artifact_sha256'].items():
        _require(_sha(_safe_path(output, relative)) == digest, f'Completed output changed: {relative}')


def run(root, samples_per_model=None, *, hourly_rest=False):
    root = Path(root).resolve()
    print('Checking selected frozen weights and reports. No training.', flush=True)
    contract = preflight(root, samples_per_model, hourly_rest=hourly_rest)
    print('Cooling: 10 minutes after each hour of work.' if hourly_rest else 'No scheduled rests.', flush=True)
    count, signature = contract['samples_per_model'], _signature(contract)
    output = _safe_path(root, f'{OUTPUT}/n{count}')
    with _queue_lock(output):
        manifest = output / 'manifest.json'
        if manifest.exists():
            saved = _read(manifest)
            _require(saved['signature'] == signature and saved['contract'] == contract,
                     'Bank contract changed; existing banks will not be overwritten')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Output lacks manifest')
            atomic_json(manifest, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        for relative in CODE:
            target = output / 'source_snapshot' / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, target)
            _require(_sha(target) == contract['code_sha256'][relative], 'Bank source snapshot differs')
        if (output / 'summary.json').exists():
            saved = _read(output / 'summary.json')
            _verify_summary(output, saved, signature)
            print('All four banks are complete and verified. No inference repeated.', flush=True)
            return saved
        # Check total remaining logical allocation before mapping labels or models.
        needed = sum(count*128*500*4 for c in contract['candidates']
                     if not (output / c['id'] / 'eeg.npy').exists())
        _require(shutil.disk_usage(output).free >= needed + 1024**3, 'Insufficient disk space for four banks')
        import torch
        from threadpoolctl import threadpool_limits
        from .c_generator_pilot import _runtime_identity
        _require(torch.cuda.is_available() and _runtime_identity('cuda') == contract['runtime'],
                 'CUDA/runtime differs from frozen validation; no fallback')
        torch.set_num_threads(contract['parent_contract']['config']['cpu_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cooling = CoolingBudget(output / 'cooling.json', work_seconds=3600, rest_seconds=600) if hourly_rest else None
        began = time.monotonic()
        try:
            spec = load_generator_split(root)
            normalization = load_normalization(root, 'artifacts/c_generator_normalization_v1')
            conditions = _cached_npz(output, 'conditions', dict(signature=signature, role='inner_train_conditions'),
                lambda: read_training_conditions(spec, normalization, count=count, seed=contract['config']['condition_seed']))
            condition_sha = _sha(output / 'conditions.npz')
            _require(len(conditions['source_index']) == count
                     and set(conditions['source_index']) == set(spec.train_indices), 'Condition scope/coverage differs')
            atomic_json(output / 'dataset.json', dict(signature=signature, samples_per_model=count,
                channel_names=[f'E{i}' for i in range(1, 129)], omitted_channel='Cz', sampling_hz=500,
                time_samples=500, eeg_units='original_archive_eeg_units', gaze_units='pixels',
                subject_to_index=spec.subject_to_index, conditions_sha256=condition_sha,
                unique_training_conditions=len(spec.train_indices), repeated_conditions=count-len(spec.train_indices),
                stimulus_off_condition_count=int(np.sum(conditions['stimulus_index'] < 0)),
                subject_stimulus_counts=[dict(subject_id=str(subject), stimulus_index=int(stimulus),
                    count=int(np.sum((conditions['subject_id'] == subject) & (conditions['stimulus_index'] == stimulus))))
                    for subject, stimulus in sorted(set(zip(conditions['subject_id'], conditions['stimulus_index'])))],
                source_index_meaning='Source of TRAIN condition only; synthetic EEG has no paired real waveform',
                synthetic_only_rule='Train predictors from scratch; do not reuse real-trained predictor weights',
                budget_note=contract['data_budget_note']))
            results = []
            with threadpool_limits(limits=contract['parent_contract']['config']['cpu_threads']):
                for index, candidate in enumerate(contract['candidates'], 1):
                    print(f'[{index}/4] {candidate["id"]}: {count} fresh TRAIN-conditioned rows.', flush=True)
                    identity = dict(signature=signature, candidate=candidate['id'], conditions_sha256=condition_sha,
                                    checkpoint_sha256=candidate['sha256'])
                    result = _produce(root, output / candidate['id'], candidate, contract, conditions, normalization,
                                      identity, cooling=cooling)
                    results.append(dict(candidate=candidate['id'], **result))
            # Inputs must still match at closure; hashes read bytes, not held-out arrays.
            for relative, digest in {**contract['consumed_sha256'], **contract['code_sha256']}.items():
                _require(_sha(root / relative) == digest, f'Input changed during production: {relative}')
            artifact_paths = ['conditions.npz', 'conditions.json', 'dataset.json']
            for candidate in contract['candidates']:
                artifact_paths += [f'{candidate["id"]}/{name}' for name in ('bank.json', 'result.json', 'eeg.npy')]
            artifact_hashes = {}
            for relative in artifact_paths:
                if relative.endswith('/eeg.npy'):
                    artifact_hashes[relative] = next(r['eeg_sha256'] for r in results if relative.startswith(r['candidate']+'/'))
                else:
                    artifact_hashes[relative] = _sha(output / relative)
            summary = dict(signature=signature, status='completed', banks=results,
                samples_per_model=count, total_samples=4*count, channels=128, time_samples=500,
                training_steps=0, predictors_trained=0, scheduled_rest_seconds=contract['config']['rest_seconds'],
                cooling_state=cooling.snapshot() if cooling is not None else None,
                real_eeg_decoded=False, inner_heldout_labels_decoded=False, outer_heldout_labels_decoded=False,
                quality_claim='Checkpoint selection uses prior validation; downstream gaze utility remains untested',
                artifact_sha256=artifact_hashes, current_invocation_seconds=time.monotonic()-began,
                committed_generation_seconds=sum(r['generation_seconds'] for r in results), completed_at_utc=_utc())
            atomic_json(output / 'summary.json', summary)
            print(f'All four training banks complete: {output / "summary.json"}', flush=True)
            return summary
        except BaseException as exc:
            atomic_json(output / 'interruption.json', dict(signature=signature, type=type(exc).__name__,
                message=str(exc), at_utc=_utc(), resume='Use the identical command; at most four uncommitted samples repeat.'))
            raise
        finally:
            if cooling is not None:
                cooling.finish()  # Record work/partial rest; never add a rest after completion.
