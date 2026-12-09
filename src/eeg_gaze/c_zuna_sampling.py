"""Frozen ZUNA epoch-17 validation panel; no optimizer or TEST access.

Generation consumes continuous gaze and subject labels, never real EEG features.
All comparisons reuse the established 500-Hz, original-unit feature definitions.
The trained implementation remains immutable; this is a separately bound queue.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .c_generator_control import atomic_json, CoolingBudget
from .c_generator_training import _read, _sha, _signature, _require, _utc, _queue_lock
from .c_synthetic_banks import initial_noise, write_bank, _array_sha
from .c_zuna_data import read_config, export_original_units
from .c_zuna_training import binding, runtime, autocast, make_model

CONFIG = 'configs/c_zuna_sampling_v1.json'
PANEL = 'artifacts/c_generator_validation_v1'
G8 = 'artifacts/c_generator_g8_sampling_v1/validation/g8_memory/best_flow'
NORMALIZATION = 'artifacts/c_generator_normalization_v1/normalization.json'
CODE = (CONFIG, 'scripts/c_59_sample_zuna.py', 'src/eeg_gaze/c_zuna_sampling.py',
        'src/eeg_gaze/c_synthetic_banks.py', 'src/eeg_gaze/c_generator_validation_metrics.py')


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return {k: saved[k] for k in saved.files}


def panel_positions(conditions, indices, gaze, subjects):
    """Reject foreign rows, reordering mistakes and mismatched actual gaze."""
    source = conditions['source_index']
    _require(source.ndim == 1 and len(np.unique(source)) == len(source), 'Duplicated/invalid panel rows')
    lookup = {int(value): i for i, value in enumerate(indices)}
    _require(all(int(i) in lookup for i in source), 'Panel row outside inner VALIDATION')
    positions = np.array([lookup[int(i)] for i in source], dtype=np.int64)
    _require(np.array_equal(conditions['subject_index'], subjects[positions]), 'Subject condition mismatch')
    _require(np.array_equal(conditions['xy_normalized'], gaze[positions]), 'Continuous gaze condition mismatch')
    _require(np.isfinite(conditions['xy_normalized']).all(), 'Nonfinite gaze')
    return positions


def preflight(root):
    root = Path(root).resolve()
    cfg, train = _read(root / CONFIG), read_config(root)
    _require((cfg['schema_version'], cfg['count'], cfg['batch_size'], cfg['sampling_steps'],
              cfg['work_seconds'], cfg['rest_seconds'], cfg['precision'], cfg['initial_seed']) ==
             (1, 500, 4, 100, 3600, 600, 'bfloat16_forward_float32_state', 20261124), 'Sampling protocol changed')
    _require(not cfg['test_accessed'] and not cfg['signal_clipping'] and cfg['optimizer_updates'] == 0,
             'Unexpected data scope or signal processing')
    for key in ('output', 'report'):
        path = (root / cfg[key]).resolve()
        _require(not Path(cfg[key]).is_absolute() and path.is_relative_to(root) and path != root,
                 'Output escapes project')
    consumed = {}

    def bind(relative, expected=None):
        digest = _sha(root / relative)
        _require(expected is None or digest == expected, f'Changed input: {relative}')
        consumed[relative] = digest
        return digest

    print('Checking trained weights, frozen data/conditions and historical comparator...', flush=True)
    current = binding(root, train)
    manifest = _read(root / train['output'] / 'manifest.json')
    result = _read(root / train['output'] / 'result.json')
    _require(_signature(current) == manifest['signature'] == result['signature'] == cfg['training_signature']
             and manifest['contract'] == current and result['status'] == 'completed', 'Training binding mismatch')
    _require(result['best_flow_epoch'] == cfg['checkpoint_epoch'], 'Selected epoch changed')
    for name in ('manifest.json', 'result.json'):
        bind(f"{train['output']}/{name}")
    for name, digest in result['files_sha256'].items():
        bind(f"{train['output']}/{name}", digest)
    for name, digest in current['code_sha256'].items():
        _require(_sha(root / train['output'] / 'source_snapshot' / name) == digest, 'Training snapshot changed')
    checkpoint = f"{train['output']}/best_flow.pt"
    bind(checkpoint, cfg['checkpoint_sha256'])
    saved = torch.load(root / checkpoint, map_location='cpu', weights_only=True)
    _require(saved['signature'] == result['signature'] and saved['epoch'] == cfg['checkpoint_epoch']
             and saved['validation_flow_mse'] == result['best_validation_flow_mse'], 'Checkpoint metadata mismatch')
    _require(all(bool(torch.isfinite(v).all()) for v in saved['adapters'].values()), 'Nonfinite adapter weights')
    history = _read(root / train['output'] / 'history.json')
    _require(len(history) == result['completed_epochs'] == 20
             and [r['epoch'] for r in history] == list(range(1, 21))
             and history[-1]['optimizer_updates'] == result['optimizer_updates'] == 48280
             and all(np.isfinite([r['train_flow_mse'], r['validation_flow_mse']]).all() for r in history),
             'Incomplete/nonfinite training history')
    winner = min(history, key=lambda r: r['validation_flow_mse'])
    _require(winner['epoch'] == saved['epoch'] and winner['validation_flow_mse'] == saved['validation_flow_mse'],
             'Best checkpoint disagrees with history')

    parent = _read(root / PANEL / 'manifest.json')
    _require(_signature(parent['contract']) == parent['signature'], 'Panel manifest changed')
    pc = parent['contract']
    _require(pc['normalization_sha256'] == current['normalization_sha256']
             and pc['source_archive_sha256'] == current['source_archive_sha256']
             and pc['panel']['subject_to_index'] == current['subject_to_index'], 'Panel preprocessing differs')
    bind(f'{PANEL}/manifest.json')
    for stem in ('real_panel', 'real_features', 'real_reference_panel', 'real_reference_features'):
        meta = _read(root / PANEL / f'{stem}.json')
        _require(meta['identity'] == dict(role=stem, signature=parent['signature']), 'Panel cache identity differs')
        bind(f'{PANEL}/{stem}.json')
        bind(f'{PANEL}/{stem}.npz', meta['sha256'])
    _require(_sha(root / 'src/eeg_gaze/c_generator_validation_metrics.py') ==
             pc['code_sha256']['src/eeg_gaze/c_generator_validation_metrics.py'], 'Historical metric definitions changed')
    bind(NORMALIZATION, current['normalization_sha256'])
    gm, gs = _read(root / G8 / 'manifest.json'), _read(root / G8 / 'summary.json')
    _require(_signature(gm['contract']) == gm['signature'] == gs['signature']
             and gs['status'] == 'completed' and gs['variant'] == 'g8_memory' and gs['epoch'] == 32
             and gm['contract']['source_conditions'] == f'{PANEL}/real_panel.npz'
             and gm['contract']['sampling_steps'] == 100 and gs['bank']['units'] == 'original_archive_eeg_units',
             'Wrong G8 comparator')
    for name in ('manifest.json', 'summary.json'):
        bind(f'{G8}/{name}')
    for name, digest in gs['artifact_sha256'].items():
        bind(f'{G8}/{name}', digest)
    conditions = load_npz(root / G8 / 'conditions.npz')
    _require(conditions['source_index'].tolist() == pc['panel']['source_indices']
             and conditions['subject_index'].tolist() == pc['panel']['subject_indices']
             and conditions['xy_normalized'].shape == (500, 2), 'Canonical 500-row order differs')
    arrays = {key: np.load(root / train['cache'] / f'validation_{key}.npy', allow_pickle=False)
              for key in ('source_index', 'xy', 'subject')}
    panel_positions(conditions, arrays['source_index'], arrays['xy'], arrays['subject'])
    _require(shutil.disk_usage(root).free >= 1024**3, 'Need at least 1 GiB free for this panel and reports')
    contract = dict(config=cfg, training_signature=result['signature'], checkpoint=checkpoint,
        checkpoint_epoch=saved['epoch'], checkpoint_sha256=cfg['checkpoint_sha256'],
        consumed_sha256=consumed, code_sha256={p: _sha(root / p) for p in CODE},
        source_conditions=f'{G8}/conditions.npz', reference_signature=parent['signature'],
        noise_policy='PCG64 SeedSequence([20261124, row]), float32 Gaussian sigma=0.1 at 128x256; not common G8 waveform noise',
        solver='Explicit Euler: t=1 to 0; x <- x - velocity/100; BF16 forward, FP32 state',
        signal_processing='Native 256 Hz -> resample_poly(125,64), then frozen inner-TRAIN inverse normalization once; no extra filter/clipping',
        evaluation_scope='500 fixed inner-VALIDATION conditions, 20 subject IDs / 18 conservative identity components; development only',
        optimizer_updates=0, test_accessed=False, predictor_evaluated=False)
    audit = dict(status='verified_completed', completed_epochs=20, best_flow_epoch=saved['epoch'],
        optimizer_updates=48280, first_validation_flow_mse=history[0]['validation_flow_mse'],
        best_validation_flow_mse=saved['validation_flow_mse'], last_validation_flow_mse=history[-1]['validation_flow_mse'],
        relative_validation_loss_reduction_percent=100*(1-saved['validation_flow_mse']/history[0]['validation_flow_mse']),
        active_hours=history[-1]['total_active_seconds']/3600, stop_reason=result['stop_reason'],
        training_signature=result['signature'], checkpoint_sha256=cfg['checkpoint_sha256'],
        scientific_quality_established=False, generated_samples=result['generated_samples'])
    return contract, train, audit


def load_model(root, contract, train, device):
    model = make_model(root, train, device)
    saved = torch.load(root / contract['checkpoint'], map_location='cpu', weights_only=True)
    model.load_trainable_state(saved['adapters'])
    return model.eval()


def check(root):
    root = Path(root).resolve()
    contract, train, audit = preflight(root)
    torch.set_num_threads(train['cpu_threads'])
    model = load_model(root, contract, train, torch.device('cpu'))
    params = model.parameter_summary()
    del model
    probe = _read(root / train['readiness'] / 'readiness.json')
    _require(probe['contract_signature'] == contract['training_signature'], 'Timing benchmark binding differs')
    pure = 500 * 100 * probe['forward_seconds_per_example']
    report = dict(status='ready', contract_signature=_signature(contract), training=audit,
        parameters=params, checkpoint_strictly_loaded_on_cpu=True, model_forward_calls=0,
        generated_samples=0, metrics_evaluated=False, test_accessed=False,
        estimated_generation_minutes_from_short_probe=pure/60,
        planning_total_minutes=[50, 75], estimate_is_extrapolation=True,
        estimate_note='Short batch-4 BF16 benchmark, not a completed 100-step trajectory; allow sustained slowdown, I/O, CPU metrics and a 10-minute rest if active work crosses one hour.',
        output=str(root / contract['config']['output']), created_at_utc=_utc())
    atomic_json(root / contract['config']['report'] / 'readiness.json', report)
    atomic_json(root / contract['config']['report'] / 'training_audit.json', audit)
    return report


@torch.inference_mode()
def euler_from_noise(model, initial, gaze, subjects, *, steps=100, mixed_precision=True):
    _require(not model.training and type(steps) is int and steps > 0, 'Invalid sampler state/steps')
    x = initial.clone().float()
    _require(x.shape == (len(gaze), model.channels, model.expected_samples), 'Initial noise shape differs')
    _require(bool(torch.isfinite(x).all()), 'Nonfinite initial noise')
    context = autocast(x.device) if mixed_precision else nullcontext()
    with context:
        for step in range(steps):
            t = torch.full((len(x),), 1-step/steps, device=x.device, dtype=torch.float32)
            velocity = model(x, t, gaze, subjects).float()
            _require(velocity.shape == x.shape, 'Velocity shape differs')
            x = x - velocity / steps
    _require(bool(torch.isfinite(x).all()), 'Nonfinite generated batch; no output committed')
    return x


def verify_inputs(root, contract):
    for relative, digest in {**contract['consumed_sha256'], **contract['code_sha256']}.items():
        _require(_sha(root / relative) == digest, f'Input changed during execution: {relative}')


def generate(root, contract, train, output, cooling):
    cfg, signature = contract['config'], _signature(contract)
    conditions = load_npz(root / contract['source_conditions'])
    norm = _read(root / NORMALIZATION)
    device = runtime(train)
    model = None
    last_log = time.monotonic()

    def make_batch(start, end):
        nonlocal model
        if model is None:
            model = load_model(root, contract, train, device)
        noise = initial_noise(cfg['initial_seed'], start, end, time_samples=256) * train['noise_sigma']
        torch.cuda.synchronize()
        began = time.monotonic()
        generated = euler_from_noise(model, torch.from_numpy(noise).to(device),
            torch.as_tensor(conditions['xy_normalized'][start:end], device=device),
            torch.as_tensor(conditions['subject_index'][start:end], device=device), steps=cfg['sampling_steps'])
        result = export_original_units(generated.cpu().numpy(), norm, train)
        torch.cuda.synchronize()
        return result, time.monotonic()-began, _array_sha(noise)

    def progress(done, cached, fresh_rows, fresh_seconds):
        nonlocal last_log
        cooling.flush()
        remaining = (cfg['count']-done)*fresh_seconds/fresh_rows if fresh_rows else None
        atomic_json(output / 'progress.json', dict(signature=signature, saved_samples=done, count=cfg['count'],
            remaining_generation_seconds=remaining, updated_at_utc=_utc()))
        if done == cfg['count'] or time.monotonic()-last_log >= 30:
            suffix = '' if remaining is None else f'; remaining generation ~{remaining/60:.1f} min'
            print(f'ZUNA: {done}/{cfg["count"]} saved{suffix}', flush=True)
            last_log = time.monotonic()

    try:
        result = write_bank(output / 'bank', identity=dict(signature=signature, epoch=cfg['checkpoint_epoch']),
            count=cfg['count'], batch_size=cfg['batch_size'], make_batch=make_batch,
            progress=progress, before_batch=cooling.check)
        verify_inputs(root, contract)
        return result
    finally:
        del model
        torch.cuda.empty_cache()
        cooling.flush()


def chunk_features(eeg, transform=lambda x: x, boundary=lambda: None):
    from .c_generator_validation_metrics import extract_features
    pieces = []
    for start in range(0, len(eeg), 32):
        boundary()
        pieces.append(extract_features(transform(eeg[start:start+32])))
    return {key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]}


def metric_row(name, metrics):
    return dict(candidate=name, psd_log_rmse_db=metrics['spectral']['mean_psd_log_rmse_db'],
        psd_shape_log_rmse_db=metrics['spectral']['normalized_psd_shape_log_rmse_db'],
        amplitude_error_percent=100*metrics['amplitude']['mean_absolute_relative_channel_std_error'],
        channel_correlation_mae=metrics['channel_correlation']['off_diagonal_mean_absolute_error'],
        within_subject_variance_ratio=metrics['diversity']['within_subject_standardized_log_band_variance_ratio'])


def evaluate(root, contract, train, output, cooling):
    import csv
    from threadpoolctl import threadpool_limits
    from .c_generator_validation_metrics import compare_features
    cfg, signature = contract['config'], _signature(contract)
    bank = _read(output / 'bank' / 'result.json')
    _require(bank['status'] == 'completed' and bank['identity'] == dict(signature=signature, epoch=cfg['checkpoint_epoch'])
             and bank['samples'] == 500 and bank['shape'] == [500, 128, 500]
             and bank['units'] == 'original_archive_eeg_units'
             and bank['eeg_sha256'] == _sha(output / 'bank' / 'eeg.npy'),
             'Complete verified 500-window bank required before metrics')
    finished = output / 'evaluation.json'
    if finished.exists():
        saved = _read(finished)
        _require(saved['signature'] == signature and saved['bank_sha256'] == bank['eeg_sha256'], 'Evaluation identity differs')
        for relative, digest in saved['report_sha256'].items():
            _require(_sha(output / relative) == digest, 'Evaluation report changed')
        print('Signal evaluation already complete; no repetition.', flush=True)
        return saved
    start = time.monotonic()
    conditions = load_npz(root / contract['source_conditions'])
    pc = _read(root / PANEL / 'manifest.json')['contract']
    stats = dict(permutations=pc['config']['permutations'], bootstrap=pc['config']['bootstrap'],
        seed=pc['config']['statistics_seed'], bootstrap_groups=np.asarray(pc['panel']['bootstrap_component_ids']))
    real = load_npz(root / PANEL / 'real_features.npz')
    norm = _read(root / NORMALIZATION)
    reports = {}
    with threadpool_limits(limits=train['cpu_threads']):
        for name, path in [('zuna_epoch_017', output / 'bank' / 'eeg.npy'),
                           ('g8_memory_epoch_032', root / G8 / 'bank' / 'eeg.npy')]:
            print(f'Signal metrics: {name}', flush=True)
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            _require(array.shape == (500, 128, 500), 'Unexpected comparison bank shape')
            try:
                features = chunk_features(array, boundary=cooling.check)
            finally:
                array._mmap.close()
            reports[name] = compare_features(real, features, conditions['xy_normalized'], conditions['subject_index'], **stats)
        print('Signal controls: real resampling roundtrip and disjoint real reference', flush=True)
        arrays = {k: np.load(root / train['cache'] / f'validation_{k}.npy', allow_pickle=False)
                  for k in ('source_index', 'xy', 'subject')}
        positions = panel_positions(conditions, arrays['source_index'], arrays['xy'], arrays['subject'])
        native = np.load(root / train['cache'] / 'validation_eeg.npy', mmap_mode='r', allow_pickle=False)
        try:
            # These real rows enter only the diagnostic control, never the generator.
            features = chunk_features(positions,
                transform=lambda rows: export_original_units(native[rows], norm, train), boundary=cooling.check)
        finally:
            native._mmap.close()
        reports['real_500_to_256_to_500_control'] = compare_features(real, features,
            conditions['xy_normalized'], conditions['subject_index'], reference_gaze=conditions['xy_normalized'], **stats)
        with np.load(root / PANEL / 'real_reference_panel.npz', allow_pickle=False) as ref:
            reference_gaze, reference_subjects, reference_indices = ref['xy'], ref['subject_index'], ref['source_index']
        _require(np.array_equal(reference_subjects, conditions['subject_index'])
                 and reference_indices.tolist() == pc['panel']['reference_source_indices']
                 and not np.intersect1d(reference_indices, conditions['source_index']).size, 'Reference row/order mismatch')
        panel_positions(dict(source_index=reference_indices, subject_index=reference_subjects, xy_normalized=reference_gaze),
                        arrays['source_index'], arrays['xy'], arrays['subject'])
        cooling.check()
        reports['real_vs_disjoint_real_reference'] = compare_features(real,
            load_npz(root / PANEL / 'real_reference_features.npz'), conditions['xy_normalized'], conditions['subject_index'],
            reference_gaze=reference_gaze, **stats)
    rows = [metric_row(k, v) for k, v in reports.items()]
    atomic_json(output / 'signal_metrics.json', dict(signature=signature, reports=reports,
        comparisons=rows, scope=contract['evaluation_scope'], predictor_evaluated=False,
        signal_metric_units='dB, dimensionless ratios/correlations, original archive EEG units; no coordinate error',
        limitations=['Same conditions, different model families, native sample rates, noise arrays and inference precision.',
            'Main Welch metrics cover 2-44 Hz. Upsampling does not recover information above native Nyquist 128 Hz.',
            'Roundtrip control measures deterministic resampling distortion, not a second generator.',
            'Gaze/identity associations are separate descriptive diagnostics, not gaze prediction accuracy or estimator utility.',
            'No waveform-paired reconstruction loss, TEST evaluation, automatic winner selection or new estimator.']))
    with (output / 'comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# ZUNA: بررسی سیگنالی پنل ۵۰۰ نمونه', '',
        'مجموعهٔ ارزیابی: اعتبارسنجی داخلی؛ ۲۰ شناسهٔ فرد و ۱۸ گروه محافظه‌کارانهٔ هویتی.',
        'مولد زونا: دور ۱۷، Euler100، تولید ۲۵۶ هرتز و خروجی ۵۰۰ هرتز.', '',
        '| مقایسه | خطای طیف (dB) | خطای شکل طیف (dB) | خطای دامنه (%) | خطای هم‌بستگی کانال | نسبت تنوع درون فرد |',
        '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        values = [row[k] for k in list(row)[1:]]
        lines.append('| '+row['candidate']+' | '+' | '.join('تعریف‌نشده' if v is None else f'{v:.6g}' for v in values)+' |')
    lines += ['', 'خطاهای کمتر بهترند؛ برای نسبت تنوع، نزدیکی به یک ملاک شباهت پراکندگی است.',
        'توان هر باند، شاخص‌های فرد و ارتباط نگاه، بازه‌های بوت‌استرپ و محدودیت‌ها در signal_metrics.json آمده‌اند.',
        'این پنل برای توسعه است. نتیجهٔ آن به‌تنهایی حفظ شرط نگاه یا سود آموزش تخمین‌گر را اثبات نمی‌کند.',
        'خطای مختصات محاسبه نشده است. کنترل تبدیل نرخ، مولد نیست؛ مرجع واقعی نیز حد قطعی بهترین عملکرد نیست.']
    (output / 'report_FA.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    verify_inputs(root, contract)
    result = dict(status='completed', signature=signature, bank_sha256=bank['eeg_sha256'],
        evaluation_seconds=time.monotonic()-start, comparisons=rows, generated_samples=500,
        test_accessed=False, optimizer_updates=0, predictor_evaluated=False, completed_at_utc=_utc(),
        report_sha256={p: _sha(output / p) for p in ('signal_metrics.json', 'comparison.csv', 'report_FA.md')})
    atomic_json(finished, result)
    return result


def run(root, command='run'):
    _require(command in ('run', 'generate', 'evaluate'), 'Unknown command')
    root = Path(root).resolve()
    contract, train, _ = preflight(root)
    output, signature = root / contract['config']['output'], _signature(contract)
    if command == 'evaluate':
        _require((output / 'bank' / 'result.json').exists(), 'Generate the 500-sample bank first')
    with _queue_lock(root / 'artifacts/c_zuna_gpu_lock'), _queue_lock(output):
        manifest = output / 'manifest.json'
        if manifest.exists():
            _require(_read(manifest) == dict(signature=signature, contract=contract), 'Existing sampling contract differs')
        else:
            _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound sampling output exists')
            for path in CODE:
                dest = output / 'source_snapshot' / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / path, dest)
            atomic_json(manifest, dict(signature=signature, contract=contract))
        for path, digest in contract['code_sha256'].items():
            _require(_sha(output / 'source_snapshot' / path) == digest, 'Sampling snapshot changed')
        cooling = CoolingBudget(output / 'cooling.json', work_seconds=3600, rest_seconds=600)
        try:
            result = generate(root, contract, train, output, cooling) if command != 'evaluate' else None
            if command != 'generate':
                result = evaluate(root, contract, train, output, cooling)
            cooling.finish()
            return dict(status='completed', command=command, output=str(output), result=result)
        finally:
            cooling.flush()
