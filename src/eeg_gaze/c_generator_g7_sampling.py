"""Completed G7 -> 500 validation signals/evaluation -> matched TRAIN bank.

No training, no mutable latest.pt, no raw EEG archive loading. Reuse the frozen
DDIM250 implementation and journaled original-unit bank writer. Existing model,
training, normalization, evaluation and bank modules are never edited.
"""
from pathlib import Path
import math
import re
import shutil
import time
import numpy as np

from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_g7_training import OUTPUT as TRAINING, _prepare
from .c_synthetic_banks import write_bank, original_units, initial_noise, _array_sha
from .c_generator_g7_evaluation import bind_references, evaluate

OUTPUT = 'artifacts/c_generator_g7_sampling_v1'
PRODUCTION_SOURCE = 'artifacts/c_synthetic_banks_v1/n13793'
CODE = ('scripts/c_29_sample_g7.py', 'src/eeg_gaze/c_generator_g7_sampling.py',
        'src/eeg_gaze/c_generator_g7_evaluation.py', 'src/eeg_gaze/c_synthetic_banks.py',
        'src/eeg_gaze/c_synthetic_g5_banks.py', 'src/eeg_gaze/c_generator_g4_validation.py',
        'src/eeg_gaze/c_generator_validation.py', 'src/eeg_gaze/c_generator_validation_metrics.py',
        'src/eeg_gaze/c_generator_g5_validation.py', 'src/eeg_gaze/c_generator_g6_validation.py')
MATCH_FIELDS = ('checkpoint', 'checkpoint_sha256', 'training_signature', 'normalization_sha256',
                'epoch', 'sampling_steps', 'batch_size', 'precision', 'sampler', 'clipping')


def checkpoint_file(name):
    _require(isinstance(name, str) and re.fullmatch(r'(best_denoising|milestone_epoch_\d{3})\.pt', name),
             'Use best_denoising.pt or a retained milestone_epoch_NNN.pt; latest.pt is not a sampling checkpoint')
    return name


def output_path(root, checkpoint, mode):
    checkpoint_file(checkpoint)
    _require(mode in ('validation', 'production'), 'Unknown sampling mode')
    path = root / OUTPUT / mode / Path(checkpoint).stem
    _require(path.resolve().is_relative_to(root / OUTPUT) and not path.is_symlink(), 'Unsafe sampling output')
    return path


def _bind(root, consumed, relative, expected=None):
    path = root / relative
    _require(path.resolve().is_relative_to(root), 'Input escaped project')
    digest = _sha(path)
    _require(expected is None or digest == expected, f'Frozen input changed: {relative}')
    consumed[relative] = digest
    return digest


def _training(root, *, require_complete=True):
    if require_complete:
        _require((root / TRAINING / 'summary.json').is_file(),
                 'Complete G7 training before sampling. No signals were generated.')
    _, _, binding = _prepare(root)
    manifest = _read(root / TRAINING / 'manifest.json')
    trained, signature = manifest['contract'], manifest['signature']
    _require(_signature(trained) == signature and {k: trained[k] for k in binding} == binding,
             'Current code/data differs from trained G7')
    for path, digest in trained['code_sha256'].items():
        _require(_sha(root / TRAINING / 'source_snapshot' / path) == digest, 'G7 training snapshot changed')
    if not (root / TRAINING / 'summary.json').exists():
        return trained, signature, None
    summary = _read(root / TRAINING / 'summary.json')
    result = _read(root / TRAINING / 'g7/result.json')
    _require(summary['status'] == result['status'] == 'completed' and
             summary['signature'] == result['signature'] == signature and summary['models'] == [result]
             and result['model'] == 'g7', 'G7 training completion is inconsistent')
    return trained, signature, result


def _source_bindings(root, trained, mode, consumed):
    bind = lambda path, expected=None: _bind(root, consumed, path, expected)
    if mode == 'validation':
        reference = bind_references(root, trained, bind)
        return 'artifacts/c_generator_validation_v1/real_panel.npz', reference
    parent = PRODUCTION_SOURCE
    manifest = _read(root / parent / 'manifest.json')
    meta = _read(root / parent / 'conditions.json')
    _require(_signature(manifest['contract']) == manifest['signature'] and
             meta['identity'] == dict(signature=manifest['signature'], role='inner_train_conditions'),
             'Production condition identity changed')
    for key in ('normalization_sha256', 'split_input_sha256'):
        _require(manifest['contract']['parent_contract'][key] == trained[key], f'Production split differs: {key}')
    for name in ('manifest.json', 'conditions.json'):
        bind(f'{parent}/{name}')
    source = f'{parent}/conditions.npz'
    bind(source, meta['sha256'])
    return source, None


def verify_validation_match(production, validation):
    _require(validation['mode'] == 'validation' and validation['count'] == 500,
             'Production requires the completed 500-case validation stage')
    for key in MATCH_FIELDS:
        _require(production[key] == validation[key], f'Production/validation mismatch: {key}')


def _completed(destination, signature):
    path = destination / 'summary.json'
    if not path.exists():
        return None
    result = _read(path)
    _require(result['status'] == 'completed' and result['signature'] == signature, 'Completed output differs')
    for relative, digest in result['artifact_sha256'].items():
        target = destination / relative
        _require(target.resolve().is_relative_to(destination) and _sha(target) == digest,
                 f'Completed artifact changed: {relative}')
    return result


def _validation_evidence(root, contract, consumed):
    directory = output_path(root, Path(contract['checkpoint']).name, 'validation')
    _require((directory / 'summary.json').exists(),
             'Run the 500-case validation stage for this checkpoint before production')
    manifest = _read(directory / 'manifest.json')
    _require(_signature(manifest['contract']) == manifest['signature'], 'Validation manifest changed')
    verify_validation_match(contract, manifest['contract'])
    result = _completed(directory, manifest['signature'])
    _require(result['validation_evaluated'] and result['bank']['samples'] == 500,
             'Validation signal evaluation is incomplete')
    for name in ('manifest.json', 'summary.json', *result['artifact_sha256']):
        relative = (directory / name).relative_to(root).as_posix()
        _bind(root, consumed, relative)
    return dict(signature=manifest['signature'], generation_seconds=result['bank']['generation_seconds'],
                output=directory.relative_to(root).as_posix())


def preflight(root, checkpoint='best_denoising.pt', *, mode='validation', hourly_rest=False):
    """Read/hash only. Fails before touching output if training is unfinished."""
    root = Path(root).resolve()
    checkpoint = checkpoint_file(checkpoint)
    destination = output_path(root, checkpoint, mode)
    trained, signature, result = _training(root)
    recorded = {**result['artifact_sha256'], **result['checkpoint_sha256']}
    _require(checkpoint in recorded, 'Checkpoint was not retained by the completed G7 run')
    epoch = result['best_denoising_epoch'] if checkpoint == 'best_denoising.pt' else int(checkpoint[-6:-3])
    _require(1 <= epoch <= result['completed_epochs'], 'Checkpoint epoch is outside completed training')
    consumed = dict(trained['data_binding_sha256'])
    for name in ('manifest.json', 'summary.json', 'g7/result.json'):
        _bind(root, consumed, f'{TRAINING}/{name}')
    relative = f'{TRAINING}/g7/{checkpoint}'
    _bind(root, consumed, relative, recorded[checkpoint])
    source, reference = _source_bindings(root, trained, mode, consumed)
    contract = dict(schema_version=1, training_signature=signature, training_contract=trained,
        checkpoint=relative, checkpoint_sha256=recorded[checkpoint], epoch=epoch,
        candidate=f'g7_epoch_{epoch:03d}_ddim_250', source_conditions=source, mode=mode,
        count=500 if mode == 'validation' else 13793, sampling_steps=250, batch_size=4,
        precision='float32', sampler='ddim_velocity_eta0_no_clipping', clipping=False,
        initial_seed=20261111 if mode == 'validation' else 20261117,
        expected_noise_sha256=reference['initial_noise_sha256'] if reference else None,
        normalization_sha256=trained['normalization_sha256'], evaluation_reference=reference,
        hourly_rest=bool(hourly_rest), consumed_sha256=consumed,
        code_sha256={p: _sha(root / p) for p in CODE}, optimizer_updates=0,
        checkpoint_selection='Lowest fixed-noise validation loss' if checkpoint == 'best_denoising.pt'
                             else 'Explicit retained milestone',
        scientific_quality_winner_claimed=False)
    if mode == 'production':
        contract['validation_evidence'] = _validation_evidence(root, contract, consumed)
    required = (0 if (destination / 'bank/eeg.npy').exists() else contract['count'] * 128 * 500 * 4) + 1024**3
    _require(shutil.disk_usage(root).free >= required, f'Need at least {required / 1024**3:.2f} GiB free')
    return contract


def readiness(root, checkpoint='best_denoising.pt', *, mode='validation', hourly_rest=False):
    """Check prerequisites while training continues, without decoding EEG/CUDA."""
    root = Path(root).resolve()
    checkpoint_file(checkpoint)
    output_path(root, checkpoint, mode)
    trained, _, result = _training(root, require_complete=False)
    _source_bindings(root, trained, mode, {})
    if result is None:
        status = 'waiting_for_training'
    elif mode == 'production' and not (output_path(root, checkpoint, 'validation') / 'summary.json').exists():
        status = 'waiting_for_validation'
    else:
        preflight(root, checkpoint, mode=mode, hourly_rest=hourly_rest)
        status = 'ready'
    return dict(status=status, inputs_verified=True, checkpoint=checkpoint, mode=mode,
                generated_samples=0, optimizer_updates=0, models_constructed=0,
                output=str(output_path(root, checkpoint, mode)), hourly_rest=hourly_rest)


def _load_conditions(root, contract):
    from .c_generator_data import load_generator_split, load_normalization
    from .c_generator_training_data import _load_role_metadata
    from .c_synthetic_g5_banks import validate_conditions
    spec = load_generator_split(root)
    normalization = load_normalization(root, root / 'artifacts/c_generator_normalization_v1')
    with np.load(root / contract['source_conditions'], allow_pickle=False) as stored:
        data = {key: stored[key].copy() for key in stored.files if key != 'eeg'}
    if contract['mode'] == 'production':
        validate_conditions(data, spec, normalization, count=13793, seed=20261118)
        _require(len(np.unique(data['source_index'])) == 9656, 'Incomplete inner TRAIN coverage')
        return data, normalization
    roles, _ = _load_role_metadata(spec)
    valid = roles['validation']
    _require(data['xy'].shape == (500, 2) and data['subject_index'].shape == data['source_index'].shape == (500,)
             and np.isfinite(data['xy']).all() and len(np.unique(data['source_index'])) == 500
             and np.isin(data['source_index'], valid.source_indices).all(), 'Invalid inner VALIDATION conditions')
    labels = {int(i): spec.subject_to_index[s] for i, s in zip(valid.source_indices, valid.subject_ids)}
    _require(np.array_equal(data['subject_index'], [labels[int(i)] for i in data['source_index']]),
             'Validation subject identity differs')
    return dict(source_index=data['source_index'], subject_index=data['subject_index'],
                xy_normalized=data['xy']), normalization


def estimate(seconds_per_500, count, *, hourly_rest=False):
    _require(math.isfinite(seconds_per_500) and seconds_per_500 > 0, 'Invalid measured sampling time')
    nominal = seconds_per_500 * count / 500
    active = [nominal * 1.08, nominal * 1.30]
    elapsed = [x + (600 * max(0, math.ceil(x / 3600) - 1) if hourly_rest else 0) for x in active]
    return dict(seconds_per_500=seconds_per_500, nominal_compute_seconds=nominal,
                active_seconds_range=active, elapsed_seconds_range=elapsed,
                assumption='Measured 500-case sampling scaled by count; 8-30% I/O margin, same hardware speed')


def _verify(root, contract):
    files = {**contract['training_contract']['code_sha256'], **contract['code_sha256'],
             **contract['consumed_sha256']}
    for path, digest in files.items():
        _require(_sha(root / path) == digest, f'Sampling input changed: {path}')


def _load_model(root, contract, subject_count):
    import torch
    from .c_generator_g7_model import build_g7
    _require(_sha(root / contract['checkpoint']) == contract['checkpoint_sha256'], 'G7 checkpoint changed')
    saved = torch.load(root / contract['checkpoint'], map_location='cpu', weights_only=True)
    _require(saved['signature'] == contract['training_signature'] and saved['epoch'] == contract['epoch'],
             'G7 checkpoint metadata differs')
    model = build_g7(subject_count, contract['training_contract']['architectures']['g7'])
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device='cuda', dtype=torch.float32).eval()


def run(root, checkpoint='best_denoising.pt', *, mode='validation', hourly_rest=False):
    root = Path(root).resolve()
    contract = preflight(root, checkpoint, mode=mode, hourly_rest=hourly_rest)
    destination = output_path(root, checkpoint, mode)
    signature = _signature(contract)
    with _queue_lock(root / OUTPUT):
        with _queue_lock(destination):
            manifest = destination / 'manifest.json'
            if manifest.exists():
                _require(_read(manifest) == dict(signature=signature, contract=contract),
                         'Existing output differs; keep the same checkpoint, code and rest policy when resuming')
            else:
                _require({p.name for p in destination.iterdir()} == {'queue.lock'}, 'Unbound sampling output')
                for path in CODE:
                    target = destination / 'source_snapshot' / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(root / path, target)
                atomic_json(manifest, dict(signature=signature, contract=contract))
            for path, digest in contract['code_sha256'].items():
                _require(_sha(destination / 'source_snapshot' / path) == digest, 'Sampling snapshot changed')
            completed = _completed(destination, signature)
            if completed:
                print('G7 stage already completed; no inference repeated.', flush=True)
                return completed
            return _generate(root, destination, contract, signature)


def _generate(root, destination, contract, signature):
    import torch
    from .c_generator_pilot import _runtime_identity, cosine_alpha_bar
    from .c_generator_g4_validation import sample_ddim_batch
    from .c_generator_validation import _atomic_npz
    torch.set_num_threads(contract['training_contract']['config']['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _require(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
    _require(_runtime_identity('cuda') == contract['training_contract']['runtime'], 'G7 runtime changed')
    conditions, normalization = _load_conditions(root, contract)
    labels, meta_path = destination / 'conditions.npz', destination / 'conditions.json'
    if meta_path.exists():
        meta = _read(meta_path)
        _require(meta['signature'] == signature and _sha(labels) == meta['sha256'], 'Saved conditions changed')
    else:
        _atomic_npz(labels, conditions)
        atomic_json(meta_path, dict(signature=signature, sha256=_sha(labels)))
    if contract['mode'] == 'validation':
        initial = torch.randn((500, 128, 500), generator=torch.Generator('cpu').manual_seed(20261111)).numpy()
        _require(_array_sha(initial) == contract['expected_noise_sha256'], 'Shared validation noise differs')
    else:
        initial = None
        timing = estimate(contract['validation_evidence']['generation_seconds'], contract['count'],
                          hourly_rest=contract['hourly_rest'])
        atomic_json(destination / 'time_estimate.json', timing)
        low, high = timing['elapsed_seconds_range']
        print(f'Measured production estimate: {low/3600:.1f}-{high/3600:.1f} hours.', flush=True)
    model = schedule = None
    cooling = CoolingBudget(destination / 'cooling.json') if contract['hourly_rest'] else None
    last_log = time.monotonic()

    def make_batch(start, end):
        nonlocal model, schedule
        if model is None:
            model = _load_model(root, contract, len(normalization['subject_to_index']))
            schedule = cosine_alpha_bar('cuda')
        noise = initial[start:end] if initial is not None else initial_noise(20261117, start, end)
        torch.cuda.synchronize()
        began = time.monotonic()
        generated = sample_ddim_batch(model, alpha_bar=schedule, initial=noise,
            gaze=conditions['xy_normalized'][start:end], subjects=conditions['subject_index'][start:end],
            device='cuda', sampling_steps=250)
        torch.cuda.synchronize()
        return original_units(generated, normalization), time.monotonic() - began, _array_sha(noise)

    def progress(done, cached, fresh_rows, fresh_seconds):
        nonlocal last_log
        if done == contract['count'] or time.monotonic() - last_log >= 30:
            remaining = (contract['count'] - done) * fresh_seconds / fresh_rows if fresh_rows else None
            atomic_json(destination / 'progress.json', dict(signature=signature, phase='sampling',
                saved_samples=done, total_samples=contract['count'],
                estimated_remaining_compute_seconds=remaining, updated_at_utc=_utc()))
            suffix = '' if remaining is None else f'; remaining compute ~{remaining/60:.1f} min'
            print(f'{contract["candidate"]}: {done}/{contract["count"]} saved{suffix}', flush=True)
            last_log = time.monotonic()
    try:
        bank = write_bank(destination / 'bank', identity=dict(signature=signature, candidate=contract['candidate']),
            count=contract['count'], batch_size=4, make_batch=make_batch, progress=progress,
            before_batch=cooling.check if cooling else None)
        model = schedule = initial = None
        torch.cuda.empty_cache()
        if contract['mode'] == 'validation':
            print('500 signals saved; evaluating cached real-reference metrics on CPU.', flush=True)
            evaluate(root, destination, contract, signature, bank, conditions)
        if cooling:
            cooling.finish()
        _verify(root, contract)
        names = ['bank/eeg.npy', 'bank/bank.json', 'bank/result.json', 'conditions.npz', 'conditions.json']
        if contract['mode'] == 'validation':
            names += ['features.npz', 'features.json', 'report.json', 'comparison.csv', 'comparison.json']
        result = dict(status='completed', signature=signature, candidate=contract['candidate'],
            epoch=contract['epoch'], mode=contract['mode'], bank=bank, output=str(destination),
            validation_evaluated=contract['mode'] == 'validation', optimizer_updates=0,
            predictor_consistency_evaluated=False, automatic_winner_selection=False,
            inner_test_accessed=False, outer_test_accessed=False,
            artifact_sha256={name: _sha(destination / name) for name in names}, completed_at_utc=_utc(),
            limitations=['500-case development panel, not a final test or gaze-predictor accuracy.',
                         'Historical comparison includes different samplers/step counts; columns retain them.',
                         'Default checkpoint minimizes denoising validation loss; no quality winner is claimed.'])
        atomic_json(destination / 'summary.json', result)
        atomic_json(destination / 'progress.json', dict(signature=signature, phase='completed',
                    saved_samples=contract['count'], total_samples=contract['count'], updated_at_utc=_utc()))
        print(f'G7 {contract["mode"]} completed: {destination}', flush=True)
        return result
    finally:
        if cooling:
            cooling.flush()
        del model, schedule, initial
        torch.cuda.empty_cache()
