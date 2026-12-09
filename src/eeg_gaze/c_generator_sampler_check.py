"""Inference-only 100-versus-250 DDIM comparison, with frozen validation reuse.

No optimizer, new training, raw archive access, predictor, or test data. The
unchanged sampler pre-draws the full 500-row CPU noise tensor for both methods.
Four prefix rows are replayed at 100 steps before the cached bank is reused.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import atomic_json
from .c_generator_training import _queue_lock, _read, _require, _sha, _signature, _utc
from .c_generator_validation import (
    _atomic_text, _cached_npz, _cached_report, _extract_batches, _flat_numbers,
    _generate, preflight as validation_preflight,
)

PREVIOUS = 'artifacts/c_generator_validation_v1'
OUTPUT = 'artifacts/c_generator_sampler_check_v1'
CONFIG = 'configs/c_generator_sampler_check_v1.json'
CODE = (CONFIG, 'scripts/c_05_check_g3_sampler.py', 'src/eeg_gaze/c_generator_sampler_check.py')
STEMS = ('real_panel', 'real_reference_panel', 'real_features', 'real_reference_features',
         'train_features', 'g3_epoch_060/generated', 'g3_epoch_060/features')


def preflight(root):
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    expected = dict(schema_version=1, model='g3', epoch=60, panel_count=500,
                    baseline_steps=100, comparison_steps=250, replay_count=4,
                    paired_bootstrap=1999, paired_seed=20261113, training_steps=0, rest_seconds=0)
    _require(all(config.get(k) == v for k, v in expected.items()), 'Unexpected sampler-check protocol')
    parent = validation_preflight(root)
    manifest = _read(root / PREVIOUS / 'manifest.json')
    summary = _read(root / PREVIOUS / 'summary.json')
    _require(manifest['contract'] == parent and manifest['signature'] == _signature(parent),
             'Frozen validation contract changed')
    _require(summary['status'] == 'completed' and summary['signature'] == manifest['signature'],
             'Completed frozen validation is required')
    _require(summary['panel'] == parent['panel'], 'Validation summary panel changed')
    _require(parent['config']['sampling_steps'] == 100 and parent['config']['panel_count'] == 500,
             'Expected full 500-row 100-step baseline')
    consumed = {}
    for stem in STEMS:
        for extension in ('.json', '.npz'):
            relative = stem + extension
            digest = _sha(root / PREVIOUS / relative)
            _require(digest == summary['artifact_sha256'][relative], f'Frozen cache changed: {relative}')
            consumed[f'{PREVIOUS}/{relative}'] = digest
        cache = _read(root / PREVIOUS / (stem + '.json'))
        _require(cache['identity'] == dict(signature=manifest['signature'], role=stem) and
                 cache['sha256'] == consumed[f'{PREVIOUS}/{stem}.npz'], f'Invalid cache binding: {stem}')
    for relative in ('manifest.json', 'summary.json', 'real_vs_real.json', 'g3_epoch_060/report.json'):
        path = root / PREVIOUS / relative
        digest = _sha(path)
        if relative in summary['artifact_sha256']:
            _require(digest == summary['artifact_sha256'][relative], f'Frozen report changed: {relative}')
        consumed[f'{PREVIOUS}/{relative}'] = digest
    candidate = next(c for c in parent['candidates'] if c['id'] == 'g3_epoch_060')
    recorded = _read(root / PREVIOUS / 'g3_epoch_060/report.json')
    _require(recorded['identity'] == dict(signature=manifest['signature'], role='g3_epoch_060/report') and
             recorded['report_sha256'] == _signature(recorded['report']) and
             recorded['report'] == next(c for c in summary['candidates'] if c['id'] == candidate['id']),
             'Cached baseline report is inconsistent')
    for relative in parent['code_sha256']:
        if relative.startswith(('configs/c_generator_validation', 'scripts/c_04',
                                'src/eeg_gaze/c_generator_validation')):
            _require(_sha(root / PREVIOUS / 'source_snapshot' / relative) == parent['code_sha256'][relative],
                     f'Validation source snapshot changed: {relative}')
    return dict(schema_version=1, config=config, candidate=candidate, parent_contract=parent,
                parent_signature=manifest['signature'], runtime=manifest['runtime'],
                consumed_sha256=consumed, code_sha256={p: _sha(root / p) for p in CODE})


def _load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def paired_spectral_change(real_features, first_features, second_features, subjects, components,
                           *, bootstrap=1999, seed=20261113):
    """Paired component bootstrap; negative changes mean smaller spectral error.

    The pooled RMSE is recomputed after each component resample. The second
    estimand is macro-subject MAE over 2..40 Hz, matching the previous local
    cross-project sensitivity calculation (not harmonizing different datasets).
    """
    from .c_generator_validation_metrics import _bootstrap, _subject_clusters
    r, a, b = (np.asarray(f['psd'], dtype=np.float64)
               for f in (real_features, first_features, second_features))
    _require(r.shape == a.shape == b.shape and r.ndim == 3 and r.shape[-1] == 22 and
             all(np.isfinite(x).all() and (x > 0).all() for x in (r, a, b)),
             'Paired spectra must be matching, finite, positive [N,C,22] arrays')
    labels = np.asarray(subjects)
    _require(labels.shape == (len(r),), 'Subject length differs')
    ids = np.unique(labels)
    clusters = _subject_clusters(labels, ids, components)
    groups = [np.flatnonzero(labels == value) for value in ids]
    _require(len(set(map(len, groups))) == 1, 'Equal panel counts per subject are required')
    r, a, b = (np.stack([x[rows].mean(axis=0) for rows in groups]) for x in (r, a, b))
    def rmse(real, fake):
        return float(np.sqrt(np.mean((10 * np.log10(fake) - 10 * np.log10(real)) ** 2)))
    first_pooled, second_pooled = rmse(r.mean(0), a.mean(0)), rmse(r.mean(0), b.mean(0))
    first_mae = np.abs(10 * np.log10(a[:, :, :20]) - 10 * np.log10(r[:, :, :20])).mean((1, 2))
    second_mae = np.abs(10 * np.log10(b[:, :, :20]) - 10 * np.log10(r[:, :, :20])).mean((1, 2))
    unique = np.unique(clusters)
    members = [np.flatnonzero(clusters == value) for value in unique]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(bootstrap):
        selected = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        reference = r[selected].mean(0)
        deltas.append(rmse(reference, b[selected].mean(0)) - rmse(reference, a[selected].mean(0)))
    return dict(
        pooled_psd_rmse_db=dict(baseline=first_pooled, comparison=second_pooled,
            difference=second_pooled - first_pooled,
            difference_percentile_95=np.quantile(deltas, [.025, .975]).tolist() if deltas else None),
        macro_subject_psd_mae_2_40_db=dict(baseline=float(first_mae.mean()), comparison=float(second_mae.mean()),
            difference_bootstrap=_bootstrap(second_mae - first_mae, replicates=bootstrap,
                rng=np.random.default_rng(seed + 1), groups=clusters)),
        per_subject=[dict(subject_index=int(i), component=str(c), baseline_mae_db=float(x),
                          comparison_mae_db=float(y), difference_db=float(y-x))
                     for i, c, x, y in zip(ids, clusters, first_mae, second_mae)],
        replicates=bootstrap, independent_cluster_count=len(unique), seed=seed,
        direction='250 steps minus 100 steps; negative means lower spectral error',
        limitation='Exploratory paired component bootstrap; one fixed noise panel; not a repeated-seed or test evaluation')


def _report_text(summary):
    rows = [('real_vs_real', summary['real_vs_real']), ('DDIM_100', summary['baseline']['metrics']),
            ('DDIM_250', summary['comparison']['metrics'])]
    measures = [('خطای طیف', 'spectral.mean_psd_log_rmse_db'),
                ('خطای شکل طیف', 'spectral.normalized_psd_shape_log_rmse_db'),
                ('خطای نسبی دامنه', 'amplitude.mean_absolute_relative_channel_std_error'),
                ('خطای روابط کانال‌ها', 'channel_correlation.off_diagonal_mean_absolute_error'),
                ('تنوع درون فرد', 'diversity.within_subject_standardized_log_band_variance_ratio'),
                ('تطبیق فرد', 'subject_fingerprint.same_panel_strict_nearest_subject_fraction')]
    lines = ['# بررسی تعداد گام‌های نمونه‌برداری مولد سوم', '',
             'وزن دورهٔ ۶۰؛ همان ۵۰۰ شرط و همان نویز اولیه؛ بدون آموزش. خروجی صدگامی از اجرای معتبر قبلی بازاستفاده شده است.', '',
             '| روش | ' + ' | '.join(label for label, _ in measures) + ' |',
             '|---|' + '---:|' * len(measures)]
    for label, metrics in rows:
        values = _flat_numbers(metrics)
        lines.append('| ' + label + ' | ' + ' | '.join(f'{values[key]:.6f}' for _, key in measures) + ' |')
    paired = summary['paired_spectral_change']['pooled_psd_rmse_db']
    lines += ['', f'تغییر خطای طیف، ۲۵۰ منهای ۱۰۰ گام: {paired["difference"]:.6f} دسی‌بل.',
              f'بازهٔ بازنمونه‌گیری جفت‌شدهٔ ۹۵ درصد: {paired["difference_percentile_95"]}.',
              f'زمان تولید تازه: {summary["comparison"]["generation_seconds"]:.2f} ثانیه؛ زمان ثبت‌شدهٔ مرجع قبلی: {summary["baseline"]["generation_seconds"]:.2f} ثانیه.',
              'چهار نمونهٔ اول با صد گام بازتولید و با مرجع بررسی شدند. هش نویز کامل و گزارش تطابق در خلاصه ذخیره شده است.',
              'در چهار ستون خطا، کمتر بهتر است؛ نسبت تنوع باید به مرجع واقعی نزدیک باشد. تطبیق فرد، دقت پیش‌بینی نگاه نیست.',
              'تنوع فعلی شامل تفاوت موقعیت‌های نگاه است؛ این آزمایش تنوع تولیدهای تکراری برای یک شرط یکسان را اندازه نمی‌گیرد.',
              'این مقایسه فقط تعداد گام‌های همین نمونه‌بردار قطعی را تغییر می‌دهد و دربارهٔ نمونه‌بردارهای دیگر یا کیفیت نهایی پیش‌بینی حکم نمی‌دهد.', '']
    return '\n'.join(lines)


def run(root):
    import torch
    from threadpoolctl import threadpool_limits
    from .c_generator_pilot import _runtime_identity
    from .c_generator_validation_metrics import compare_features, novelty_diagnostics
    root = Path(root).resolve()
    print('Checking frozen sources, checkpoint, baseline and validation caches; no training.', flush=True)
    contract = preflight(root)
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe output path')
    with _queue_lock(output):
        signature = _signature(contract)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            manifest = _read(manifest_path)
            _require(manifest['contract'] == contract and manifest['signature'] == signature,
                     'Protocol changed; preserve existing sampler-check outputs')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Output lacks a valid manifest')
            atomic_json(manifest_path, dict(contract=contract, signature=signature, created_at_utc=_utc()))
        for relative in CODE:
            dest = output / 'source_snapshot' / relative
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, dest)
            _require(_sha(dest) == contract['code_sha256'][relative], 'Source snapshot changed')
        summary_path = output / 'summary.json'
        if summary_path.exists():
            result = _read(summary_path)
            _require(result['status'] == 'completed' and result['signature'] == signature, 'Invalid completed result')
            for relative, digest in result['artifact_sha256'].items():
                _require(_sha(output / relative) == digest, f'Completed output changed: {relative}')
            print('Already complete; no inference repeated.', flush=True)
            return result
        _require(torch.cuda.is_available(), 'CUDA is required; no CPU fallback')
        _require(_runtime_identity('cuda') == contract['runtime'], 'Runtime differs from cached baseline')
        parent, config = contract['parent_contract'], contract['config']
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
                         panel['subject_index'].tolist() == parent['panel']['subject_indices'], 'Panel order differs')
                baseline_bank = _load_npz(root / PREVIOUS / 'g3_epoch_060/generated.npz')
                def replay():
                    print('Replaying four cached 100-step samples before the 250-step comparison.', flush=True)
                    seed = parent['config']['sampling_seed']
                    full = torch.randn((500, 128, 500), generator=torch.Generator('cpu').manual_seed(seed),
                                       device='cpu', dtype=torch.float32)
                    prefix = torch.randn((4, 128, 500), generator=torch.Generator('cpu').manual_seed(seed),
                                         device='cpu', dtype=torch.float32)
                    _require(torch.equal(full[:4], prefix), 'CPU RNG prefix does not match the full panel')
                    noise_hash = hashlib.sha256(full.numpy().tobytes()).hexdigest()
                    del full, prefix
                    replay_contract = copy.deepcopy(parent)
                    replay_contract['config']['panel_count'] = 4
                    regenerated = _generate(root, contract['candidate'], replay_contract,
                        dict(xy=panel['xy'][:4], subject_index=panel['subject_index'][:4]))
                    a, b = regenerated['eeg'], baseline_bank['eeg'][:4]
                    _require(np.allclose(a, b, rtol=1e-6, atol=1e-6), 'Cached 100-step waveform replay failed')
                    return dict(count=4, bitwise_equal=bool(np.array_equal(a, b)),
                        maximum_absolute_difference=float(np.max(np.abs(a-b))), rtol=1e-6, atol=1e-6,
                        full_initial_noise_sha256=noise_hash, sampling_seed=seed,
                        seconds=float(regenerated['generation_seconds']))
                replay_result = _cached_report(output, 'baseline_replay', identity('baseline_replay'), replay)
                del baseline_bank
                print(f'Baseline replay passed: max difference={replay_result["maximum_absolute_difference"]:.3g}.', flush=True)
                target_contract = copy.deepcopy(parent)
                target_contract['config']['sampling_steps'] = config['comparison_steps']
                bank = _cached_npz(output, 'generated_250', identity('generated_250'),
                    lambda: _generate(root, contract['candidate'], target_contract, panel))
                _require(bank['eeg'].shape == (500, 128, 500) and np.isfinite(bank['eeg']).all(), 'Invalid new bank')
                print('Generation complete; evaluating with the same cached real references.', flush=True)
                normalization = _read(root / 'artifacts/c_generator_normalization_v1/normalization.json')
                features = _cached_npz(output, 'features_250', identity('features_250'),
                    lambda: _extract_batches(bank['eeg'], normalization, parent['config']['feature_batch_size']))
                real = _load_npz(root / PREVIOUS / 'real_features.npz')
                first = _load_npz(root / PREVIOUS / 'g3_epoch_060/features.npz')
                old = _read(root / PREVIOUS / 'summary.json')
                baseline = next(c for c in old['candidates'] if c['id'] == 'g3_epoch_060')
                components = np.asarray(parent['panel']['bootstrap_component_ids'])
                stats = dict(permutations=parent['config']['permutations'], bootstrap=parent['config']['bootstrap'],
                             seed=parent['config']['statistics_seed'], bootstrap_groups=components)
                def evaluate():
                    metrics = compare_features(real, features, panel['xy'], panel['subject_index'], **stats)
                    train = _load_npz(root / PREVIOUS / 'train_features.npz')
                    novelty = novelty_diagnostics(train, real, features, train_subjects=train['subjects'],
                        subjects=panel['subject_index'], train_stimulus=train['stimulus'],
                        stimulus=np.asarray(parent['panel']['stimulus_indices']), bootstrap=stats['bootstrap'],
                        seed=stats['seed'] + 3, bootstrap_groups=components)
                    return dict(metrics=metrics, novelty=novelty, generation_seconds=float(bank['generation_seconds']))
                comparison = _cached_report(output, 'comparison_250', identity('comparison_250'), evaluate)
                paired = paired_spectral_change(real, first, features, panel['subject_index'], components,
                    bootstrap=config['paired_bootstrap'], seed=config['paired_seed'])
                _require(np.isclose(paired['pooled_psd_rmse_db']['baseline'],
                    baseline['metrics']['spectral']['mean_psd_log_rmse_db'], atol=1e-10, rtol=0) and
                    np.isclose(paired['pooled_psd_rmse_db']['comparison'],
                    comparison['metrics']['spectral']['mean_psd_log_rmse_db'], atol=1e-10, rtol=0),
                    'Paired diagnostic does not reproduce the official pooled spectral metric')
            bound = {**contract['consumed_sha256'], **parent['code_sha256'], **contract['code_sha256'],
                     contract['candidate']['path']: contract['candidate']['sha256'],
                     'artifacts/c_generator_normalization_v1/normalization.json': parent['normalization_sha256']}
            _require(all(_sha(root / p) == digest for p, digest in bound.items()), 'A bound input changed during execution')
            result = dict(signature=signature, status='completed', baseline=baseline, comparison=comparison,
                real_vs_real=old['real_vs_real'], paired_spectral_change=paired, baseline_replay=replay_result,
                checkpoint=contract['candidate'], sampling=dict(baseline_steps=100, comparison_steps=250,
                    method=parent['config']['sampler'], batch_size=4, precision='float32',
                    sampling_seed=parent['config']['sampling_seed'], common_initial_noise=True, panel_count=500),
                new_samples=500, replay_samples=4, cached_samples_reused=500, training_steps=0,
                raw_source_archive_accessed=False, inner_test_accessed=False, outer_validation_accessed=False,
                outer_test_accessed=False, predictors_trained=False, scheduled_rest_seconds=0,
                frozen_inputs_unchanged=True, current_invocation_seconds=time.monotonic()-started,
                completed_at_utc=_utc(), limitations=[
                    'Only one checkpoint, one fixed noise panel and deterministic DDIM at two step counts.',
                    'The 100-step wall time is historical; it was not rebenchmarked on all 500 rows.',
                    'Development comparison, not a test result or a downstream gaze-accuracy result.',
                    'Across-window diversity is not repeated-condition diversity.'])
            _atomic_text(output / 'report.md', _report_text(result))
            result['artifact_sha256'] = {p.relative_to(output).as_posix(): _sha(p)
                for p in sorted(output.rglob('*')) if p.is_file() and
                p.name not in ('queue.lock', 'manifest.json', 'summary.json', 'failure.json') and not p.name.endswith('.tmp')}
            atomic_json(summary_path, result)
            print(f'Comparison completed: {summary_path}', flush=True)
            return result
        except BaseException as exc:
            atomic_json(output / 'failure.json', dict(signature=signature, type=type(exc).__name__,
                message=str(exc), at_utc=_utc(), automatic_retry=False))
            raise
