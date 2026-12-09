"""Four full-grid sampler comparisons using existing C weights and caches.

New writes are confined to a versioned output directory. Per-batch atomic caches
bound both the fixed initial noise and the DDPM reverse-noise stream. Existing
training, validation, 250-step outputs and their source modules are read-only.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import atomic_json
from .c_generator_training import _queue_lock, _read, _require, _sha, _signature, _utc
from .c_generator_sampler_check import preflight as short_preflight, paired_spectral_change, _load_npz
from .c_generator_validation import _atomic_text, _cached_npz, _cached_report, _extract_batches, _flat_numbers, _generate

PREVIOUS = 'artifacts/c_generator_validation_v1'
SHORT = 'artifacts/c_generator_sampler_check_v1'
OUTPUT = 'artifacts/c_generator_full_sampling_v1'
CONFIG = 'configs/c_generator_full_sampling_v1.json'
CODE = (CONFIG, 'scripts/c_06_compare_full_sampling.py',
        'src/eeg_gaze/c_generator_full_sampling.py', 'src/eeg_gaze/c_generator_full_sampler.py')
APPROVED = [('g1', 100, 'ddpm'), ('g2', 99, 'ddpm'), ('g3', 60, 'ddpm'), ('g3', 60, 'ddim')]


def preflight(root):
    """Read/hash metadata and opaque files only; no arrays, model or CUDA load."""
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    expected = dict(schema_version=1, panel_count=500, sampling_steps=1000, batch_size=4,
        precision='float32', initial_seed=20261111, reverse_seed=20261114,
        paired_bootstrap=1999, paired_seed=20261115, replay_count_per_checkpoint=4,
        training_steps=0, rest_seconds=0)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k, v in expected.items()),
             'Unexpected full-sampling protocol')
    _require([(c['model'], c['epoch'], c['method']) for c in config['candidates']] == APPROVED,
             'Expected three DDPM banks and one G3 DDIM bank')
    short = short_preflight(root)
    short_manifest = _read(root / SHORT / 'manifest.json')
    short_summary = _read(root / SHORT / 'summary.json')
    _require(short_manifest['contract'] == short and short_manifest['signature'] == _signature(short) and
             short_summary['status'] == 'completed' and short_summary['signature'] == _signature(short),
             'Completed 250-step comparison is inconsistent')
    consumed = dict(short['consumed_sha256'])
    for relative, digest in short_summary['artifact_sha256'].items():
        path = root / SHORT / relative
        _require(path.resolve().is_relative_to(root / SHORT) and _sha(path) == digest,
                 f'250-step artifact changed: {relative}')
        consumed[f'{SHORT}/{relative}'] = digest
    for relative in ('manifest.json', 'summary.json'):
        consumed[f'{SHORT}/{relative}'] = _sha(root / SHORT / relative)
    for relative, digest in short['code_sha256'].items():
        _require(_sha(root / SHORT / 'source_snapshot' / relative) == digest,
                 f'250-step source snapshot changed: {relative}')
    for stem in ('generated_250', 'features_250'):
        meta = _read(root / SHORT / (stem + '.json'))
        _require(meta['identity'] == dict(signature=_signature(short), role=stem) and
                 meta['sha256'] == consumed[f'{SHORT}/{stem}.npz'], f'250-step cache binding changed: {stem}')
    report250 = _read(root / SHORT / 'comparison_250.json')
    _require(report250['identity'] == dict(signature=_signature(short), role='comparison_250') and
             report250['report_sha256'] == _signature(report250['report']) and
             report250['report'] == short_summary['comparison'], '250-step report/summary mismatch')
    parent = short['parent_contract']
    old_summary = _read(root / PREVIOUS / 'summary.json')
    _require(config['initial_seed'] == parent['config']['sampling_seed'] ==
             short_summary['baseline_replay']['sampling_seed'], 'Initial noise seed changed')
    candidates = []
    for wanted in config['candidates']:
        checkpoint_id = f'{wanted["model"]}_epoch_{wanted["epoch"]:03d}'
        original = next(c for c in parent['candidates'] if c['id'] == checkpoint_id)
        _require(wanted['id'] == checkpoint_id + '_' + wanted['method'] + '_1000', 'Invalid candidate ID')
        candidates.append(dict(original, **{k: v for k, v in wanted.items()}, checkpoint_id=checkpoint_id))
        for stem in ('generated', 'features'):
            name = f'{checkpoint_id}/{stem}'
            for extension in ('.json', '.npz'):
                relative = name + extension
                digest = _sha(root / PREVIOUS / relative)
                _require(digest == old_summary['artifact_sha256'][relative], f'Baseline cache changed: {relative}')
                consumed[f'{PREVIOUS}/{relative}'] = digest
            meta = _read(root / PREVIOUS / (name + '.json'))
            _require(meta['identity'] == dict(signature=short['parent_signature'], role=name) and
                     meta['sha256'] == consumed[f'{PREVIOUS}/{name}.npz'], 'Baseline cache identity changed')
        relative = f'{checkpoint_id}/report.json'
        digest = _sha(root / PREVIOUS / relative)
        _require(digest == old_summary['artifact_sha256'][relative], 'Baseline report file changed')
        report = _read(root / PREVIOUS / relative)
        _require(report['identity'] == dict(signature=short['parent_signature'], role=f'{checkpoint_id}/report') and
                 report['report_sha256'] == _signature(report['report']) and
                 report['report'] == next(c for c in old_summary['candidates'] if c['id'] == checkpoint_id),
                 'Baseline report/summary mismatch')
        consumed[f'{PREVIOUS}/{relative}'] = digest
    return dict(schema_version=1, config=config, candidates=candidates, parent_contract=parent,
        parent_signature=short['parent_signature'], short_signature=_signature(short), runtime=short['runtime'],
        initial_noise_sha256=short_summary['baseline_replay']['full_initial_noise_sha256'],
        consumed_sha256=consumed, dependency_code_sha256={**parent['code_sha256'], **short['code_sha256']},
        code_sha256={p: _sha(root / p) for p in CODE},
        scientific_scope='Known-person validation development panel; no training or test evaluation',
        ddpm_definition='Velocity clean prediction, fixed posterior variance, all 1000 timesteps, no clipping. '
            'Same transition rule as the old project; RNG organization is adapted for common noise and batch resume.')


def assemble_batches(directory, *, identity, panel_count, batch_size, channels, time_samples,
                     reverse_seed, make_batch, progress=None):
    """Commit complete batches independently; interruption loses at most one batch.

    make_batch(start, end, reverse_seed_for_batch) returns eeg and generation_seconds.
    The same absolute row start determines noise regardless of skipped caches.
    """
    _require(panel_count > 0 and batch_size > 0, 'Positive sample and batch counts required')
    pieces, durations, resumed = [], [], 0
    for start in range(0, panel_count, batch_size):
        end = min(panel_count, start + batch_size)
        name = f'batch_{start:04d}_{end:04d}'
        seed = reverse_seed + start
        batch_identity = dict(identity, start=start, end=end, reverse_seed=seed)
        was_cached = (Path(directory) / (name + '.json')).exists()
        def validate(part):
            _require(part['eeg'].shape == (end-start, channels, time_samples) and
                     part['eeg'].dtype == np.float32 and np.isfinite(part['eeg']).all(), 'Invalid EEG batch')
            seconds = float(part['generation_seconds'])
            _require(np.isfinite(seconds) and seconds >= 0, 'Invalid batch timing')
            return part
        part = _cached_npz(directory, name, batch_identity, lambda: validate(make_batch(start, end, seed)))
        validate(part)
        seconds = float(part['generation_seconds'])
        pieces.append(part['eeg'])
        durations.append(seconds)
        resumed += int(was_cached)
        if progress is not None:
            progress(end, was_cached, seconds)
    return dict(eeg=np.concatenate(pieces, axis=0), generation_seconds=np.array(sum(durations)),
                batch_generation_seconds=np.asarray(durations), resumed_batches=np.array(resumed))


def _load_model(root, candidate, contract):
    import torch
    from .c_generator_models import build_generator
    from .c_generator_pilot import _geometry
    architecture = _read(root / 'configs/c_generator_pilot_v1.json')
    coordinates = None
    if architecture['models'][candidate['model']].get('use_geometry'):
        points, _ = _geometry(root, architecture['geometry'])
        coordinates = torch.as_tensor(points, dtype=torch.float32)
    _require(_sha(root / candidate['path']) == candidate['sha256'], 'Checkpoint changed since preflight')
    saved = torch.load(root / candidate['path'], map_location='cpu', weights_only=True)
    parent = contract['parent_contract']
    _require(saved['signature'] == parent['training_signature'] and saved['epoch'] == candidate['epoch'],
             'Checkpoint signature/epoch differs')
    model = build_generator(candidate['model'], len(parent['panel']['subject_to_index']),
        architecture['models'][candidate['model']], electrode_coordinates=coordinates)
    model.load_state_dict(saved['model'], strict=True)
    return model.to('cuda')


def _generate_bank(root, destination, candidate, contract, panel, initial, signature):
    import torch
    from .c_generator_pilot import cosine_alpha_bar
    from .c_generator_full_sampler import sample_batch
    model, schedule, last_log = None, None, time.monotonic()
    completed_seconds, completed_fresh = 0.0, 0
    def make_batch(start, end, seed):
        nonlocal model, schedule, last_log
        if model is None:
            model = _load_model(root, candidate, contract)
            schedule = cosine_alpha_bar('cuda')
        torch.cuda.synchronize()
        began = time.monotonic()
        step_count = 0
        def tick():
            nonlocal step_count, last_log
            step_count += 1
            if time.monotonic() - last_log >= 30:
                print(f'{candidate["id"]}: rows {start}:{end}, reverse step {step_count}/1000', flush=True)
                last_log = time.monotonic()
        eeg = sample_batch(model, alpha_bar=schedule, initial=initial[start:end], gaze=panel['xy'][start:end],
            subjects=panel['subject_index'][start:end], method=candidate['method'], reverse_seed=seed,
            device='cuda', progress=tick)
        torch.cuda.synchronize()
        return dict(eeg=eeg, generation_seconds=np.array(time.monotonic()-began))
    def progress(done, cached, seconds):
        nonlocal last_log, completed_seconds, completed_fresh
        if not cached:
            completed_seconds += seconds
            completed_fresh += min(contract['config']['batch_size'], done)
        if done == 500 or time.monotonic()-last_log >= 20:
            remaining = ((500-done) * completed_seconds / completed_fresh / 60) if completed_fresh else None
            suffix = f' | remaining~{remaining:.1f} min' if remaining is not None else ' | loading saved batches'
            print(f'{candidate["id"]}: {done}/500 saved{suffix}', flush=True)
            last_log = time.monotonic()
    try:
        return assemble_batches(destination / 'batches', identity=dict(signature=signature, candidate=candidate['id'],
            method=candidate['method'], steps=1000, initial_noise_sha256=contract['initial_noise_sha256']),
            panel_count=500, batch_size=4, channels=128, time_samples=500,
            reverse_seed=contract['config']['reverse_seed'], make_batch=make_batch, progress=progress)
    finally:
        del model
        torch.cuda.empty_cache()


def _check_replay(root, checkpoint, contract, panel):
    parent = copy.deepcopy(contract['parent_contract'])
    parent['config']['panel_count'] = 4
    original = next(c for c in parent['candidates'] if c['id'] == checkpoint)
    repeated = _generate(root, original, parent, dict(xy=panel['xy'][:4], subject_index=panel['subject_index'][:4]))
    saved = _load_npz(root / PREVIOUS / checkpoint / 'generated.npz')['eeg'][:4]
    delta = np.abs(repeated['eeg'] - saved)
    _require(np.allclose(repeated['eeg'], saved, rtol=1e-6, atol=1e-6), f'100-step baseline replay failed: {checkpoint}')
    return dict(checkpoint=checkpoint, count=4, bitwise_equal=bool(np.array_equal(repeated['eeg'], saved)),
                maximum_absolute_difference=float(delta.max()), rtol=1e-6, atol=1e-6,
                generation_seconds=float(repeated['generation_seconds']))


def _paired(real, first, second, panel, components, *, config, baseline, comparison, interpretation):
    result = paired_spectral_change(real, first, second, panel['subject_index'], components,
        bootstrap=config['paired_bootstrap'], seed=config['paired_seed'])
    result.update(baseline_id=baseline, comparison_id=comparison, interpretation=interpretation,
                  direction=f'{comparison} minus {baseline}; negative means lower spectral error')
    return result


def _write_tables(output, reference, baselines, candidates, contrasts):
    rows = [dict(candidate='real_vs_real', historical_generation_time=False, **_flat_numbers(reference))]
    for item, historical in [(x, True) for x in baselines] + [(x, False) for x in candidates]:
        rows.append(dict(candidate=item['id'], historical_generation_time=historical,
            **_flat_numbers(item['metrics']), generation_seconds=item['generation_seconds'],
            **{f'novelty.{k}': v for k, v in _flat_numbers(item['novelty']).items()}))
    text = io.StringIO(newline='')
    columns = ['candidate', 'historical_generation_time'] + sorted(set().union(*(r.keys() for r in rows)) -
        {'candidate', 'historical_generation_time'})
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(output / 'comparison.csv', text.getvalue(), encoding='utf-8-sig')
    tables = [
        [('طیف کلی', 'spectral.mean_psd_log_rmse_db'), ('شکل طیف', 'spectral.normalized_psd_shape_log_rmse_db'),
         ('خطای دامنهٔ کلی', 'amplitude.mean_absolute_relative_channel_std_error'),
         ('خطای روابط کانال‌ها', 'channel_correlation.off_diagonal_mean_absolute_error')],
        [('خطای ویژگی فردی', 'subject_fingerprint.macro_standardized_rmse'),
         ('خطای دامنه در سطح فرد', 'subject_cluster_bootstrap.macro_subject_amplitude_relative_error.estimate'),
         ('پراکندگی درون فرد', 'diversity.within_subject_standardized_log_band_variance_ratio'),
         ('تطبیق فرد', 'subject_fingerprint.same_panel_strict_nearest_subject_fraction'),
         ('خطای ارتباط با نگاه', 'gaze_association.within_subject_feature_correlation_mae')]]
    lines = ['# بررسی کامل هزارگامی سه مولد', '',
        'چهار بانک تازهٔ ۵۰۰نمونه‌ای؛ همان افراد، مختصات واقعی و نویز اولیهٔ پنل قبلی. هیچ آموزش یا استراحت زمان‌بندی‌شده‌ای انجام نمی‌شود.',
        'ردیف‌های صدگامی و ردیف ۲۵۰گامی از نتایج معتبر قبلی بازاستفاده شده‌اند؛ زمان آن‌ها تاریخی است.', '']
    for measures in tables:
        lines += ['| روش | ' + ' | '.join(x[0] for x in measures) + ' |', '|---|' + '---:|'*len(measures)]
        for row in rows:
            lines.append('| ' + row['candidate'] + ' | ' + ' | '.join(
                'نامعین' if row.get(key) is None else f'{row[key]:.6f}' for _, key in measures) + ' |')
        lines.append('')
    lines += ['در شاخص‌های خطا مقدار کمتر بهتر است. پراکندگی باید به مرجع واقعی نزدیک باشد؛ تطبیق فرد دقت پیش‌بینی نگاه نیست.',
        'خطای دامنهٔ کلی با میانگین خطای تک‌تک افراد متفاوت است. نسبت‌ها در جدول اعشاری‌اند، نه درصد.', '',
        '| مقایسه: روش دوم منهای اول | تغییر طیف کلی | بازهٔ ۹۵ درصد | تغییر میانگین خطای طیفی افراد |',
        '|---|---:|---|---:|']
    for item in contrasts:
        p = item['pooled_psd_rmse_db']
        m = item['macro_subject_psd_mae_2_40_db']['difference_bootstrap']
        interval = p['difference_percentile_95']
        lines.append(f'| {item["comparison_id"]} minus {item["baseline_id"]} | {p["difference"]:.6f} | '
                     f'{interval[0]:.6f}, {interval[1]:.6f} | {m["estimate"]:.6f} |')
    lines += ['', 'مقایسهٔ روش تصادفی هزارگامی با روش قطعی صدگامی، هم تعداد گام و هم نوع نمونه‌بردار را تغییر می‌دهد.',
        'برای مولد سوم، روش قطعی هزارگامی امکان بررسی جداگانهٔ تعداد گام‌ها و مقایسهٔ نوع روش در هزار گام را فراهم می‌کند.',
        'روش تصادفی از واریانس پسین ثابت و همهٔ مراحل استفاده می‌کند؛ مدیریت بذرها برای نویز مشترک و ادامهٔ دسته‌ای با پروژهٔ قبلی متفاوت است.',
        'نتایج روی یک پنل توسعه و یک مجموعهٔ نویز هستند. بازنمونه‌گیری جفت‌شده بر ۱۸ مؤلفهٔ محافظه‌کارانه انجام می‌شود.',
        'پراکندگی ویژگی‌ها، تنوع تولیدهای تکراری برای شرط ثابت نیست. کیفیت طیفی به‌تنهایی موفقیت پیش‌بینی نگاه را اثبات نمی‌کند.', '']
    _atomic_text(output / 'report.md', '\n'.join(lines))


def _verify_inputs(root, contract):
    parent = contract['parent_contract']
    bound = {**contract['consumed_sha256'], **contract['dependency_code_sha256'], **contract['code_sha256'],
        **{c['path']: c['sha256'] for c in contract['candidates']},
        'artifacts/c_generator_normalization_v1/normalization.json': parent['normalization_sha256']}
    _require(all(_sha(root / p) == digest for p, digest in bound.items()), 'A bound input changed during execution')


def run(root):
    import torch
    from threadpoolctl import threadpool_limits
    from .c_generator_pilot import _runtime_identity
    from .c_generator_validation_metrics import compare_features, novelty_diagnostics
    root = Path(root).resolve()
    print('Verifying completed references and frozen checkpoints. Four banks; zero training/rests.', flush=True)
    contract = preflight(root)
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe output path')
    with _queue_lock(output):
        signature = _signature(contract)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            saved = _read(manifest_path)
            _require(saved['contract'] == contract and saved['signature'] == signature,
                     'Protocol changed; existing full-sampling results cannot be overwritten')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Output lacks a valid manifest')
            atomic_json(manifest_path, dict(contract=contract, signature=signature, created_at_utc=_utc()))
        for relative in CODE:
            dest = output / 'source_snapshot' / relative
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, dest)
            _require(_sha(dest) == contract['code_sha256'][relative], 'Full-sampling snapshot changed')
        summary_path = output / 'summary.json'
        if summary_path.exists():
            result = _read(summary_path)
            _require(result['status'] == 'completed' and result['signature'] == signature, 'Invalid completed result')
            for relative, digest in result['artifact_sha256'].items():
                _require(_sha(output / relative) == digest, f'Completed artifact changed: {relative}')
            print('All four banks already complete. No inference repeated.', flush=True)
            return result
        _require(torch.cuda.is_available(), 'CUDA required; no automatic CPU fallback')
        _require(_runtime_identity('cuda') == contract['runtime'], 'Runtime differs from frozen baselines')
        config, parent = contract['config'], contract['parent_contract']
        torch.set_num_threads(parent['config']['cpu_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        identity = lambda role: dict(signature=signature, role=role)
        started = time.monotonic()
        try:
            with threadpool_limits(limits=parent['config']['cpu_threads']):
                panel = _load_npz(root / PREVIOUS / 'real_panel.npz')
                _require(panel['source_index'].tolist() == parent['panel']['source_indices'] and
                         panel['subject_index'].tolist() == parent['panel']['subject_indices'], 'Panel order changed')
                initial = torch.randn((500, 128, 500), generator=torch.Generator('cpu').manual_seed(config['initial_seed']),
                                      device='cpu', dtype=torch.float32).numpy()
                _require(hashlib.sha256(initial.tobytes()).hexdigest() == contract['initial_noise_sha256'],
                         'Initial noise does not match the frozen 100/250-step comparison')
                prefix = torch.randn((4, 128, 500), generator=torch.Generator('cpu').manual_seed(config['initial_seed']),
                                     device='cpu', dtype=torch.float32).numpy()
                _require(np.array_equal(initial[:4], prefix), 'Replay RNG prefix differs')
                replays = []
                for checkpoint in dict.fromkeys(c['checkpoint_id'] for c in contract['candidates']):
                    print(f'Checking four cached 100-step samples: {checkpoint}', flush=True)
                    replays.append(_cached_report(output / 'replays', checkpoint, identity('replay/' + checkpoint),
                        lambda: _check_replay(root, checkpoint, contract, panel)))
                normalization = _read(root / 'artifacts/c_generator_normalization_v1/normalization.json')
                real = _load_npz(root / PREVIOUS / 'real_features.npz')
                train = _load_npz(root / PREVIOUS / 'train_features.npz')
                old, short = _read(root / PREVIOUS / 'summary.json'), _read(root / SHORT / 'summary.json')
                baselines = [dict(next(c for c in old['candidates'] if c['id'] == checkpoint), id=checkpoint+'_ddim_100')
                             for checkpoint in dict.fromkeys(c['checkpoint_id'] for c in contract['candidates'])]
                baselines.append(dict(short['comparison'], id='g3_epoch_060_ddim_250', model='g3', epoch=60))
                components = np.asarray(parent['panel']['bootstrap_component_ids'])
                stats = dict(permutations=parent['config']['permutations'], bootstrap=parent['config']['bootstrap'],
                    seed=parent['config']['statistics_seed'], bootstrap_groups=components)
                candidates, contrasts = [], []
                for number, candidate in enumerate(contract['candidates'], 1):
                    print(f'[{number}/4] {candidate["id"]}: 500 samples, full 1000 steps.', flush=True)
                    dest = output / candidate['id']
                    bank = _cached_npz(dest, 'generated', identity(candidate['id']+'/generated'),
                        lambda: _generate_bank(root, dest, candidate, contract, panel, initial, signature))
                    _require(bank['eeg'].shape == (500,128,500) and bank['eeg'].dtype == np.float32 and
                             np.isfinite(bank['eeg']).all(), 'Invalid complete generated bank')
                    features = _cached_npz(dest, 'features', identity(candidate['id']+'/features'),
                        lambda: _extract_batches(bank['eeg'], normalization, parent['config']['feature_batch_size']))
                    def evaluate():
                        metrics = compare_features(real, features, panel['xy'], panel['subject_index'], **stats)
                        novelty = novelty_diagnostics(train, real, features, train_subjects=train['subjects'],
                            subjects=panel['subject_index'], train_stimulus=train['stimulus'],
                            stimulus=np.asarray(parent['panel']['stimulus_indices']), bootstrap=stats['bootstrap'],
                            seed=stats['seed']+3, bootstrap_groups=components)
                        return dict(id=candidate['id'], model=candidate['model'], epoch=candidate['epoch'],
                            method=candidate['method'], steps=1000, checkpoint_sha256=candidate['sha256'],
                            metrics=metrics, novelty=novelty, generation_seconds=float(bank['generation_seconds']))
                    report = _cached_report(dest, 'report', identity(candidate['id']+'/report'), evaluate)
                    candidates.append(report)
                    baseline_id = candidate['checkpoint_id']+'_ddim_100'
                    baseline_features = _load_npz(root / PREVIOUS / candidate['checkpoint_id'] / 'features.npz')
                    interpretation = ('Changes sampler and step count jointly' if candidate['method']=='ddpm'
                                      else 'Changes step count only, holding deterministic DDIM fixed')
                    contrasts.append(_cached_report(dest, 'versus_ddim_100', identity(candidate['id']+'/versus_ddim_100'),
                        lambda: _paired(real, baseline_features, features, panel, components, config=config,
                            baseline=baseline_id, comparison=candidate['id'], interpretation=interpretation)))
                    atomic_json(output / 'progress.json', dict(signature=signature, completed_candidates=number,
                        total_candidates=4, last_candidate=candidate['id'], updated_at_utc=_utc()))
                    print(f'[{number}/4] Saved and evaluated: {dest / "report.json"}', flush=True)
                    del bank, features, baseline_features
                ddim = _load_npz(output / 'g3_epoch_060_ddim_1000/features.npz')
                ddpm = _load_npz(output / 'g3_epoch_060_ddpm_1000/features.npz')
                previous250 = _load_npz(root / SHORT / 'features_250.npz')
                for name, first, second, first_id, second_id, meaning in [
                    ('g3_1000_vs_250', previous250, ddim, 'g3_epoch_060_ddim_250', 'g3_epoch_060_ddim_1000',
                     'Changes step count only, holding deterministic DDIM fixed'),
                    ('g3_ddpm_vs_ddim_1000', ddim, ddpm, 'g3_epoch_060_ddim_1000', 'g3_epoch_060_ddpm_1000',
                     'Changes algorithm/stochasticity at the same 1000 model evaluations')]:
                    contrasts.append(_cached_report(output / 'contrasts', name, identity(name),
                        lambda: _paired(real, first, second, panel, components, config=config,
                            baseline=first_id, comparison=second_id, interpretation=meaning)))
                _write_tables(output, old['real_vs_real'], baselines, candidates, contrasts)
            _verify_inputs(root, contract)
            result = dict(signature=signature, status='completed', candidates=candidates, baselines=baselines,
                contrasts=contrasts, real_vs_real=old['real_vs_real'], baseline_replays=replays,
                initial_noise_sha256=contract['initial_noise_sha256'], panel=parent['panel'],
                sampling=config, synthetic_sample_count=2000, training_steps=0, scheduled_rest_seconds=0,
                raw_source_archive_accessed=False, inner_test_accessed=False, outer_validation_accessed=False,
                outer_test_accessed=False, predictors_trained=False, frozen_inputs_unchanged=True,
                automatic_winner_selection=False, post_preflight_current_invocation_seconds=time.monotonic()-started,
                completed_at_utc=_utc(), limitations=[
                    'One checkpoint per model; one initial-noise panel and one DDPM reverse-noise realization.',
                    '1000-step DDPM versus 100-step DDIM changes both algorithm and step count.',
                    'Same transition rule as prior project, not same EEG dataset, dimensions, RNG stream or batching.',
                    'Paired bootstrap reflects the fixed development panel; it does not establish downstream utility.',
                    'Across-window feature diversity is not repeated-condition diversity.',
                    'Baseline timings are historical; new bank times sum committed batch compute and exclude loading/cache IO.',
                    'A resumed bank reuses complete four-row batches; an incomplete uncommitted batch can repeat.'])
            result['artifact_sha256'] = {p.relative_to(output).as_posix(): _sha(p)
                for p in sorted(output.rglob('*')) if p.is_file() and
                p.name not in ('queue.lock', 'manifest.json', 'summary.json', 'progress.json', 'failure.json') and
                not p.name.endswith('.tmp')}
            atomic_json(summary_path, result)
            print(f'All four full-sampling comparisons complete: {summary_path}', flush=True)
            return result
        except BaseException as exc:
            atomic_json(output / 'failure.json', dict(signature=signature, type=type(exc).__name__,
                message=str(exc), at_utc=_utc(), automatic_retry=False,
                resume='Rerun the same command. Completed four-sample batches, banks and reports are reused.'))
            raise
