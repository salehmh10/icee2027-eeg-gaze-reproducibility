"""Exploratory, resumable TRAIN bank from the reviewed ZUNA targeted-e2 adapter.

No optimizer, real EEG decoding, predictor, quality evaluation, or TEST access.
The public decoder and all earlier experiment files remain immutable.
"""
from __future__ import annotations

from pathlib import Path
import math
import os
import shutil
import signal
import time

import numpy as np
import torch

from .c_generator_control import atomic_json, CoolingBudget
from .c_generator_training import _read, _sha, _signature, _require, _utc, _queue_lock
from .c_synthetic_banks import write_bank, initial_noise, _array_sha, load_completed_bank
from .c_zuna_alignment_diagnostic import preflight as diagnostic_preflight, OUTPUT as DIAGNOSTIC
from .c_zuna_sampling import load_npz, euler_from_noise, NORMALIZATION
from .c_zuna_training import make_model, runtime
from .c_zuna_data import export_original_units

CONFIG = 'configs/c_zuna_production_v1.json'
OUTPUT = 'artifacts/c_zuna_production_v1/zuna_targeted_additional_epoch_002_euler_100'
CODE = (CONFIG, 'scripts/c_62_build_zuna_bank.py', 'src/eeg_gaze/c_zuna_production.py')
COUNTS = (9656, 13793)
CHECKPOINT_SHA = '81d677950d41b8235b9abaf91838985bb093bb615f92d33480a9d61c7e23fbd9'


def output_path(root, count):
    _require(type(count) is int and count in COUNTS, 'Choose 9656 or 13793 samples')
    root = Path(root).resolve()
    destination = (root/OUTPUT/f'n{count}').resolve()
    _require(destination.is_relative_to(root), 'Output escapes project')
    return destination


def plan_conditions(source, train_indices, train_xy, train_subjects, normalization, count):
    """Validate actual TRAIN labels; never truncate a shuffled oversampled bank."""
    n = len(train_indices)
    size = len(source['source_index'])
    _require(count in (n, size) and len(np.unique(train_indices)) == n, 'Invalid TRAIN coverage/count')
    _require(all(len(v) == size for v in source.values()), 'Condition lengths differ')
    lookup = {int(v): i for i, v in enumerate(train_indices)}
    _require(set(source['source_index'].tolist()) == set(lookup), 'Conditions must cover only complete inner TRAIN')
    positions = np.array([lookup[int(v)] for v in source['source_index']], dtype=np.int64)
    _require(np.array_equal(positions, source['train_position']), 'TRAIN positions differ')
    _require(np.array_equal(source['subject_index'], train_subjects[positions]), 'TRAIN subject differs')
    _require(np.array_equal(source['xy_normalized'], train_xy[positions]), 'Actual continuous TRAIN gaze differs')
    normalized = ((source['xy_pixels']-np.asarray(normalization['xy_mean'])) /
                  np.asarray(normalization['xy_std'])).astype(np.float32)
    _require(np.isfinite(normalized).all() and np.array_equal(normalized, source['xy_normalized']),
             'Pixel labels and frozen gaze normalization differ')
    labels = {v: k for k, v in normalization['subject_to_index'].items()}
    _require(np.array_equal(source['subject_id'], [labels[int(v)] for v in source['subject_index']]),
             'Subject ID mapping differs')
    _require(np.array_equal(source['bank_row'], np.arange(size)), 'Canonical bank addresses differ')
    seen, occurrences, first = {}, [], {}
    for row, index in enumerate(source['source_index']):
        index = int(index)
        occurrences.append(seen.get(index, 0))
        seen[index] = seen.get(index, 0)+1
        first.setdefault(index, row)
    _require(np.array_equal(source['condition_occurrence'], occurrences), 'Condition occurrence metadata differs')
    rows = (np.arange(size, dtype=np.int64) if count == size else
            np.asarray([first[int(v)] for v in train_indices], dtype=np.int64))
    result = {k: v[rows].copy() for k, v in source.items()}
    result['bank_row'] = np.arange(count, dtype=np.int64)
    if count == n:
        result['condition_occurrence'] = np.zeros(n, dtype=np.int64)
    _require(len(np.unique(result['source_index'])) == n, 'Incomplete TRAIN coverage')
    return result, rows


def preflight(root, count=9656):
    """Read/verify inputs only; no model construction or forward call."""
    root = Path(root).resolve()
    output_path(root, count)
    c = _read(root/CONFIG)
    expected = dict(schema_version=1, default_count=9656, allowed_counts=list(COUNTS), batch_size=4,
        candidate='zuna_targeted_additional_epoch_002_euler_100',
        sampling_steps=100, precision='bfloat16_forward_float32_state', initial_seed=20261126,
        native_sampling_hz=256, export_sampling_hz=500, work_seconds=3600, rest_seconds=600,
        signal_clipping=False, optimizer_updates=0, test_accessed=False, predictor_training=False)
    _require(all(type(c.get(k)) is type(v) and c[k] == v for k, v in expected.items()), 'Production protocol changed')
    print('Verifying frozen ZUNA weights, completed diagnostic and TRAIN-only conditions...', flush=True)
    parent, train = diagnostic_preflight(root)
    candidate = parent['candidates']['targeted']
    _require(c['checkpoint'] == candidate['checkpoint'] and c['checkpoint_sha256'] ==
             candidate['checkpoint_sha256'] == CHECKPOINT_SHA, 'Expected targeted additional epoch 2')
    consumed = {}
    def bind(relative, expected=None):
        path = (root/relative).resolve()
        _require(path.is_relative_to(root), 'Input escapes project')
        digest = _sha(path)
        _require(expected is None or digest == expected, f'Bound input changed: {relative}')
        consumed[relative] = digest
        return digest
    manifest = _read(root/DIAGNOSTIC/'manifest.json')
    complete = _read(root/DIAGNOSTIC/'result.json')
    _require(manifest['contract'] == parent and manifest['signature'] == _signature(parent) == complete['signature']
             and complete['status'] == 'completed', 'Reviewed diagnostic is incomplete or changed')
    for name in ('manifest.json', 'result.json'):
        bind(f'{DIAGNOSTIC}/{name}')
    report_name = 'targeted/final_epoch_002/report.json'
    bind(f'{DIAGNOSTIC}/{report_name}', complete['sha256'][report_name])
    report = _read(root/DIAGNOSTIC/report_name)
    _require(report['sample_count'] == 500 and report['identity']['checkpoint_sha256'] == CHECKPOINT_SHA
             and report['identity']['signature'] == complete['signature'], 'Wrong 500-row diagnostic')
    fresh_path = f'{DIAGNOSTIC}/targeted/fresh_400/bank'
    fresh = _read(root/fresh_path/'result.json')
    _require(fresh['status'] == 'completed' and fresh['samples'] == 400
             and fresh['generation_seconds'] == report['generation_seconds'] > 0
             and fresh['identity']['parent']['checkpoint_sha256'] == CHECKPOINT_SHA
             and fresh['identity']['parent']['signature'] == complete['signature'], 'Invalid fresh-only timing evidence')
    bind(f'{fresh_path}/result.json')
    bind(f'{fresh_path}/eeg.npy', fresh['eeg_sha256'])
    bind(c['source_conditions'], c['source_conditions_sha256'])
    bind(c['checkpoint'], CHECKPOINT_SHA)
    bind(NORMALIZATION)
    arrays = {}
    for key in ('source_index', 'xy', 'subject'):
        relative = f'{train["cache"]}/train_{key}.npy'
        bind(relative)
        arrays[key] = np.load(root/relative, allow_pickle=False)
    _require(len(arrays['source_index']) == 9656, 'Unexpected inner TRAIN size')
    norm = _read(root/NORMALIZATION)
    conditions, rows = plan_conditions(load_npz(root/c['source_conditions']), arrays['source_index'],
                                      arrays['xy'], arrays['subject'], norm, count)
    contract = dict(config=c, count=count, candidate=c['candidate'], checkpoint=c['checkpoint'],
        checkpoint_sha256=CHECKPOINT_SHA, original_identity=candidate['original_identity'],
        parent_diagnostic_signature=_signature(parent), consumed_sha256=consumed,
        code_sha256={p: _sha(root/p) for p in CODE},
        condition_array_sha256={k: _array_sha(v) for k, v in conditions.items()},
        source_row_sha256=_array_sha(rows), unique_training_conditions=9656, repeated_conditions=count-9656,
        minimum_post_generation_free_bytes=math.ceil(parent['config']['minimum_free_gib']*1024**3),
        condition_policy=('Exactly one sample per TRAIN row in frozen TRAIN order' if count == 9656 else
                          'Exact 13793-row G8 production condition order; 4137 repeated TRAIN conditions'),
        noise_policy='PCG64 SeedSequence([20261126, source_condition_row]); native 128x256 Gaussian sigma=0.1; distinct from validation noise',
        signal_processing=parent['base']['signal_processing'],
        validation_evidence=dict(samples=500, fresh_timing_samples=400, fresh_generation_seconds=fresh['generation_seconds'],
                                 original_guard_decision=candidate['original_guard_decision'],
                                 full_panel_guard_decision=report['selection']),
        scope='Exploratory synthetic TRAIN bank; no validation conditions, predictor training, or TEST evaluation',
        optimizer_updates=0, test_accessed=False, scientific_winner=False)
    return contract, train, conditions, rows, norm


def estimate(contract):
    evidence = contract['validation_evidence']
    rate = evidence['fresh_generation_seconds']/evidence['fresh_timing_samples']
    compute = contract['count']*rate
    rests = max(0, math.ceil(compute/3600)-1)
    nominal = (compute+600*rests)/3600
    return dict(observed_seconds_per_sample=rate, compute_hours=compute/3600,
                nominal_rest_count=rests, nominal_wall_hours=nominal,
                planning_wall_hours=[round(nominal*.95, 1), round(nominal*1.2, 1)],
                note='Extrapolated from 400 freshly generated rows, not the merged 500-row panel; runtime varies with sustained GPU load and I/O.')


def disk_requirement(root, contract):
    path = output_path(root, contract['count'])/'bank/eeg.npy'
    additional = max(0, contract['count']*128*500*4+4096-(path.stat().st_size if path.exists() else 0))
    free = shutil.disk_usage(root).free
    # The final immutable-parent verification also requires its original reserve.
    reserve = max(1024**3, contract['minimum_post_generation_free_bytes'])
    return dict(additional_bank_bytes=additional, free_bytes=free,
                post_generation_reserve_bytes=reserve,
                required_free_bytes=additional+reserve, sufficient=free >= additional+reserve)


def load_selected_model(root, contract, train, device):
    saved = torch.load(root/contract['checkpoint'], map_location='cpu', weights_only=True)
    _require(saved['identity'] == contract['original_identity'] and saved['epoch'] == 2
             and saved['optimizer_updates'] == 4828, 'Checkpoint metadata differs')
    _require(all(bool(torch.isfinite(v).all()) for v in saved['adapters'].values()), 'Nonfinite adapter weights')
    model = make_model(root, train, device)
    model.load_trainable_state(saved['adapters'])
    return model.eval()


def verify_completed(destination, signature):
    path = destination/'summary.json'
    if not path.exists():
        return None
    saved = _read(path)
    _require(saved['status'] == 'completed' and saved['signature'] == signature, 'Completion signature differs')
    required = {'bank/eeg.npy', 'bank/bank.json', 'bank/result.json', 'conditions.npz',
                'condition_source_rows.npz', 'conditions.json', 'dataset.json'}
    _require(required <= set(saved['artifact_sha256']), 'Completion checksums are incomplete')
    for relative, digest in saved['artifact_sha256'].items():
        file = (destination/relative).resolve()
        _require(file.is_relative_to(destination.resolve()) and _sha(file) == digest, 'Completed output changed')
    return saved


def check(root, count=9656):
    root = Path(root).resolve()
    contract, train, _, _, _ = preflight(root, count)
    destination, signature = output_path(root, count), _signature(contract)
    if (destination/'manifest.json').exists():
        _require(_read(destination/'manifest.json') == dict(signature=signature, contract=contract),
                 'Existing bank contract differs')
    done = verify_completed(destination, signature)
    torch.set_num_threads(train['cpu_threads'])
    model = load_selected_model(root, contract, train, torch.device('cpu'))
    parameters = model.parameter_summary()
    del model
    disk = disk_requirement(root, contract)
    result = dict(status='already_completed' if done else ('ready' if disk['sufficient'] else 'needs_disk_space'),
        signature=signature, count=count, candidate=contract['candidate'], output=str(destination),
        parameters=parameters, checkpoint_strictly_loaded_on_cpu=True, model_forward_calls=0,
        generated_samples=0, optimizer_updates=0, test_accessed=False, estimate=estimate(contract), disk=disk,
        original_validation_guards_passed=False, scientific_winner=False)
    atomic_json(root/f'reports/zuna_production_20261125/check_n{count}.json', result)
    return result


def initialize(root, destination, contract, conditions, rows):
    signature = _signature(contract)
    expected = dict(signature=signature, contract=contract)
    path = destination/'manifest.json'
    if path.exists():
        _require(_read(path) == expected, 'Bank bound to different code/config/weights; preserve output')
    else:
        _require({p.name for p in destination.iterdir()} <= {'queue.lock'}, 'Unbound output directory is not empty')
        atomic_json(path, expected)
    for relative, digest in contract['code_sha256'].items():
        target = destination/'source_snapshot'/relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name+'.copying')
            shutil.copy2(root/relative, temp)
            _require(_sha(temp) == digest, 'Source changed during snapshot')
            os.replace(temp, target)
        _require(_sha(target) == digest, 'Source snapshot changed')
    for name, values in (('conditions.npz', conditions), ('condition_source_rows.npz', {'source_row': rows})):
        target = destination/name
        if not target.exists():
            temp = target.with_name(target.name+'.writing')
            with temp.open('wb') as stream:
                np.savez(stream, **values)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, target)
        old = load_npz(target)
        _require(set(old) == set(values) and all(np.array_equal(old[k], v) for k, v in values.items()),
                 'Saved TRAIN conditions/address plan changed')
    condition_sha = _sha(destination/'conditions.npz')
    metadata = dict(identity=dict(signature=signature, role='production_conditions'),
                    sha256=condition_sha, source=contract['config']['source_conditions'])
    dataset = dict(signature=signature, candidate=contract['candidate'], samples_per_model=contract['count'],
        channel_names=[f'E{i}' for i in range(1,129)], omitted_channel='Cz', sampling_hz=500,
        time_samples=500, eeg_units='original_archive_eeg_units', gaze_units='pixels',
        conditions_sha256=condition_sha, subject_to_index=_read(root/NORMALIZATION)['subject_to_index'],
        unique_training_conditions=9656, repeated_conditions=contract['count']-9656,
        source_index_meaning='Source of TRAIN condition only; synthetic EEG has no paired real waveform',
        subject_index_usage='Generator provenance, not a gaze-predictor input',
        synthetic_only_rule='Train predictors from scratch; do not reuse real-trained predictor weights',
        budget_note=contract['condition_policy'], native_sampling_hz=256,
        original_validation_guards_passed=False, exploratory=True, downstream_utility_evaluated=False)
    for name, value in (('conditions.json', metadata), ('dataset.json', dataset)):
        if (destination/name).exists():
            _require(_read(destination/name) == value, 'Dataset metadata changed')
        else:
            atomic_json(destination/name, value)
    return condition_sha


def noise_for_rows(rows, seed, sigma):
    return np.concatenate([initial_noise(seed, int(row), int(row)+1, time_samples=256) for row in rows])*sigma


def produce(root, destination, contract, train, conditions, rows, norm, condition_sha, cooling, cancelled):
    model, device = None, None
    c, count, signature = contract['config'], contract['count'], _signature(contract)
    last_log = [time.monotonic()]
    def batch(start, end):
        nonlocal model, device
        if model is None:
            device = runtime(train)
            model = load_selected_model(root, contract, train, device)
        noise = noise_for_rows(rows[start:end], c['initial_seed'], train['noise_sigma'])
        torch.cuda.synchronize()
        began = time.monotonic()
        native = euler_from_noise(model, torch.from_numpy(noise).to(device),
            torch.from_numpy(conditions['xy_normalized'][start:end]).to(device),
            torch.from_numpy(conditions['subject_index'][start:end]).to(device), steps=c['sampling_steps'])
        eeg = np.ascontiguousarray(export_original_units(native.cpu().numpy(), norm, train), dtype=np.float32)
        torch.cuda.synchronize()
        return eeg, time.monotonic()-began, _array_sha(noise)
    def progress(done, cached, fresh_count, seconds):
        if not cached:
            cooling.flush()
        if cancelled():
            raise KeyboardInterrupt
        rate = seconds/fresh_count if fresh_count else estimate(contract)['observed_seconds_per_sample']
        if done == count or time.monotonic()-last_log[0] >= 30:
            left = (count-done)*rate
            atomic_json(destination/'progress.json', dict(saved_samples=done, count=count,
                remaining_generation_seconds=left, remaining_excludes_cooling=True, updated_at_utc=_utc()))
            print(f'ZUNA targeted +2: {done}/{count} saved; remaining generation ~{left/3600:.2f} h', flush=True)
            last_log[0] = time.monotonic()
    try:
        return write_bank(destination/'bank', identity=dict(signature=signature, candidate=contract['candidate'],
            checkpoint_sha256=contract['checkpoint_sha256'], conditions_sha256=condition_sha,
            source_row_sha256=contract['source_row_sha256']), count=count, batch_size=c['batch_size'],
            make_batch=batch, progress=progress, before_batch=cooling.check)
    finally:
        del model
        if device is not None:
            torch.cuda.empty_cache()


def run(root, count=9656):
    root = Path(root).resolve()
    contract, train, conditions, rows, norm = preflight(root, count)
    destination, signature = output_path(root, count), _signature(contract)
    cancelled = [False]
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *_: cancelled.__setitem__(0, True))
    try:
        with _queue_lock(root/'artifacts/c_zuna_gpu_lock'), _queue_lock(destination):
            condition_sha = initialize(root, destination, contract, conditions, rows)
            completed = verify_completed(destination, signature)
            if completed:
                print('This bank is complete and verified; no generation repeated.', flush=True)
                return {k: v for k, v in completed.items() if k != 'artifact_sha256'}
            _require(disk_requirement(root, contract)['sufficient'], 'Insufficient disk space')
            cooling = CoolingBudget(destination/'cooling.json', 3600, 600, cancelled=lambda: cancelled[0])
            print(f'ZUNA targeted +2: {count} TRAIN-condition samples, Euler100, batch4, BF16 forward / FP32 state.', flush=True)
            print('Ten-minute rest after every hour; Ctrl+C pauses after a committed batch.', flush=True)
            try:
                bank = produce(root, destination, contract, train, conditions, rows, norm,
                               condition_sha, cooling, lambda: cancelled[0])
                # Re-read all frozen dependencies after a potentially long run.
                current, _, _, _, _ = preflight(root, count)
                _require(current == contract, 'Input changed during bank generation')
                eeg, loaded_conditions = load_completed_bank(destination/'bank')
                try:
                    _require(all(np.array_equal(loaded_conditions[k], v) for k, v in conditions.items()),
                             'Completed bank condition alignment differs')
                finally:
                    eeg._mmap.close()
                files = ['bank/eeg.npy', 'bank/bank.json', 'bank/result.json', 'conditions.npz',
                         'condition_source_rows.npz', 'conditions.json', 'dataset.json']
                files += [p.relative_to(destination).as_posix() for p in sorted((destination/'bank/commits').glob('*.json'))]
                result = dict(status='completed', signature=signature, candidate=contract['candidate'],
                    count=count, mode='production', bank=bank, output=str(destination),
                    optimizer_updates=0, predictors_trained=0, test_accessed=False, metrics_evaluated=False,
                    real_eeg_decoded=False, downstream_utility_evaluated=False, scientific_winner=False,
                    original_validation_guards_passed=False, cooling_state=cooling.snapshot(),
                    artifact_sha256={p: _sha(destination/p) for p in files}, completed_at_utc=_utc())
                atomic_json(destination/'summary.json', result)
                return {k: v for k, v in result.items() if k != 'artifact_sha256'}
            except KeyboardInterrupt:
                paused = dict(status='paused', output=str(destination), count=count,
                    resume=f'Repeat the identical run command with --count {count}; committed batches are retained.')
                atomic_json(destination/'interruption.json', dict(**paused, at_utc=_utc()))
                return paused
            finally:
                cooling.finish()
    finally:
        signal.signal(signal.SIGINT, old_handler)
