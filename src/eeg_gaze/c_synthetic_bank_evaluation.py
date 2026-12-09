"""Bounded, resumable signal evaluation of completed production banks.

Full-bank fidelity uses same-condition TRAIN references (descriptive in-sample).
A metadata-selected 500-row probe uses existing inner-validation features and
each panel's own gaze. No waveform pairing error or downstream accuracy is
claimed. Correlations are aggregated while streaming, not stored for all rows.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy

from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_data import load_generator_split, iter_train_batches, load_normalization
from .c_generator_validation import _cached_npz, _cached_report, _atomic_text
from .c_generator_validation_metrics import (
    extract_features, compare_features, novelty_diagnostics, _bootstrap,
    _power_floor, _log_band_features, _average_correlations,
)

CONFIG = 'configs/c_synthetic_bank_evaluation_v1.json'
OUTPUT = 'artifacts/c_synthetic_bank_evaluation_v1'
PREVIOUS = 'artifacts/c_generator_validation_v1'
CODE = (CONFIG, 'scripts/c_10_evaluate_synthetic_banks.py', 'src/eeg_gaze/c_synthetic_bank_evaluation.py')
FEATURE_KEYS = ('mean', 'std', 'psd', 'bandpower', 'waveform_sha256', 'xy_pixels')
APPROVED = ['g1_epoch_100_ddim_100', 'g2_epoch_099_ddim_100',
            'g3_epoch_060_ddim_250', 'g4_epoch_037_ddim_250']


def _path(root, relative):
    result = (root / relative).resolve()
    _require(not Path(relative).is_absolute() and result != root and result.is_relative_to(root), 'Unsafe path')
    return result


def preflight(root, count=13793):
    """Validate completed input checksums; no signal/label arrays are decoded."""
    root = Path(root).resolve()
    _require(type(count) is int and count in (9656, 13793), 'Unsupported bank size')
    config = _read(root / CONFIG)
    expected = dict(schema_version=1, default_samples_per_model=13793, feature_batch_size=32,
        cache_chunk_size=256, validation_panel_count=500, panel_seed=20261122, statistics_seed=20261123,
        bootstrap=199, panel_permutations=199, full_bank_permutations=0, cpu_threads=4,
        training_steps=0, generated_samples=0, rest_seconds=0)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k, v in expected.items()),
             'Evaluation settings changed')
    bank_relative = f'artifacts/c_synthetic_banks_v1/n{count}'
    bank_root = root / bank_relative
    manifest, completed = _read(bank_root / 'manifest.json'), _read(bank_root / 'summary.json')
    generation = manifest['contract']
    signature = _signature(generation)
    _require(manifest['signature'] == completed['signature'] == signature
             and completed['status'] == 'completed' and completed['samples_per_model'] == count
             and completed['total_samples'] == 4*count and generation['samples_per_model'] == count,
             'Four production banks must be completed consistently')
    _require([b['candidate'] for b in completed['banks']] == APPROVED, 'Unexpected bank/checkpoint selection')
    consumed = {}

    def bind(relative, expected_digest=None):
        path = _path(root, relative)
        before = path.stat()
        digest = _sha(path)
        after = path.stat()
        _require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Input changed while hashing')
        _require(expected_digest is None or digest == expected_digest, f'Frozen input changed: {relative}')
        consumed[relative] = digest

    for name in ('manifest.json', 'summary.json'):
        bind(f'{bank_relative}/{name}')
    for relative, digest in completed['artifact_sha256'].items():
        _path(bank_root, relative)
        bind(f'{bank_relative}/{relative}', digest)
    for relative, digest in generation['code_sha256'].items():
        bind(relative, digest)
        _require(_sha(bank_root / 'source_snapshot' / relative) == digest, 'Production source snapshot differs')
    spec = load_generator_split(root)
    load_normalization(root, 'artifacts/c_generator_normalization_v1')
    parent = generation['parent_contract']
    _require(spec.input_sha256 == parent['split_input_sha256']
             and spec.archive_sha256 == parent['source_archive_sha256']
             and spec.subject_to_index == parent['panel']['subject_to_index'], 'Reference split differs')
    for relative, digest in spec.input_sha256.items():
        bind(relative, digest)
    for relative, digest in parent['code_sha256'].items():
        bind(relative, digest)
    for name in ('normalization.json', 'manifest.json'):
        relative = 'artifacts/c_generator_normalization_v1/' + name
        bind(relative, generation['consumed_sha256'][relative])
    previous = _read(root / PREVIOUS / 'manifest.json')
    old_summary = _read(root / PREVIOUS / 'summary.json')
    _require(previous['contract'] == parent and previous['signature'] == _signature(parent)
             and old_summary['signature'] == previous['signature'] and old_summary['status'] == 'completed',
             'Existing validation reference is inconsistent')
    bind(f'{PREVIOUS}/manifest.json')
    bind(f'{PREVIOUS}/summary.json', generation['consumed_sha256'][f'{PREVIOUS}/summary.json'])
    for name in ('real_panel', 'real_features'):
        for suffix in ('.json', '.npz'):
            relative = name + suffix
            bind(f'{PREVIOUS}/{relative}', old_summary['artifact_sha256'][relative])
        meta = _read(root / PREVIOUS / f'{name}.json')
        _require(meta['identity'] == dict(signature=previous['signature'], role=name)
                 and meta['sha256'] == old_summary['artifact_sha256'][f'{name}.npz'], 'Reference cache identity differs')
    banks = []
    conditions_sha = completed['artifact_sha256']['conditions.npz']
    for bank, selected in zip(completed['banks'], generation['candidates']):
        name = bank['candidate']
        expected_identity = dict(signature=signature, candidate=name,
            conditions_sha256=conditions_sha, checkpoint_sha256=selected['sha256'])
        saved, schema = _read(bank_root / name / 'result.json'), _read(bank_root / name / 'bank.json')
        _require(bank == dict(candidate=name, **saved) and saved['status'] == 'completed'
                 and saved['identity'] == schema['identity'] == expected_identity
                 and saved['shape'] == schema['shape'] == [count, 128, 500]
                 and saved['dtype'] == schema['dtype'] == 'float32'
                 and saved['units'] == schema['units'] == 'original_archive_eeg_units'
                 and saved['eeg_sha256'] == completed['artifact_sha256'][f'{name}/eeg.npy'],
                 'Completed bank schema/units/identity differs')
        banks.append(dict(candidate=name, eeg_path=f'{bank_relative}/{name}/eeg.npy',
                          checkpoint_sha256=selected['sha256']))
    return dict(schema_version=1, config=config, count=count, bank_root=bank_relative,
        production_signature=signature, production_summary_sha256=consumed[f'{bank_relative}/summary.json'],
        banks=banks, reference_panel=parent['panel'], conditions_sha256=conditions_sha,
        consumed_sha256=consumed, code_sha256={p: _sha(root / p) for p in CODE},
        runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        scope='Full banks vs matched TRAIN; 500-row same-subject/cell validation probe; no held-out test access')


def choose_probe(conditions, panel, seed):
    """Select unique first-occurrence TRAIN conditions using metadata only."""
    rng = np.random.default_rng(seed)
    selected = []
    for subject, stimulus in zip(panel['subject_indices'], panel['stimulus_indices']):
        rows = np.flatnonzero((conditions['subject_index'] == subject)
            & (conditions['stimulus_index'] == stimulus) & (conditions['condition_occurrence'] == 0))
        _require(len(rows) > 0, 'Bank lacks a required subject/cell condition')
        selected.append(int(rng.choice(rows)))
    _require(len(set(selected)) == len(selected), 'Validation probe reused a bank condition')
    return np.array(selected, dtype=np.int64)


def validate_conditions(conditions, spec, role, normalization, count):
    required = {'bank_row', 'train_position', 'source_index', 'subject_index', 'subject_id',
                'stimulus_index', 'condition_occurrence', 'xy_pixels', 'xy_normalized'}
    _require(set(conditions) == required, 'Unexpected condition fields')
    p = conditions['train_position']
    _require(p.shape == (count,) and p.dtype.kind in 'iu' and np.all((p >= 0) & (p < len(spec.train_indices)))
             and set(p.tolist()) == set(range(len(spec.train_indices))), 'Condition TRAIN coverage differs')
    _require(np.array_equal(conditions['bank_row'], np.arange(count))
             and np.array_equal(conditions['source_index'], spec.train_indices[p])
             and np.array_equal(conditions['subject_id'], np.array(spec.train_subject_ids)[p])
             and np.array_equal(conditions['subject_index'], np.array([spec.subject_to_index[s] for s in spec.train_subject_ids])[p])
             and np.array_equal(conditions['stimulus_index'], role.stimulus_indices[p]), 'Condition metadata mapping differs')
    seen = Counter()
    expected_occurrence = []
    for position in p:
        expected_occurrence.append(seen[int(position)])
        seen[int(position)] += 1
    _require(np.array_equal(conditions['condition_occurrence'], expected_occurrence)
             and max(seen.values()) <= 2, 'Unexpected repeated-condition assignment')
    xy = conditions['xy_pixels']
    _require(xy.shape == (count, 2) and np.isfinite(xy).all(), 'Invalid actual gaze')
    expected = ((xy-np.asarray(normalization['xy_mean'])) / np.asarray(normalization['xy_std'])).astype(np.float32)
    _require(np.array_equal(expected, conditions['xy_normalized']), 'Gaze normalization differs')


def waveform_hashes(eeg):
    """Bitwise SHA256 after canonical little-endian float32 conversion, C,T order."""
    return np.array([hashlib.sha256(np.ascontiguousarray(row, dtype='<f4').tobytes()).hexdigest()
                     for row in eeg], dtype='S64')


def extract_chunk(batches, *, start, end, weights, probe_rows, channels=128):
    parts = {key: [] for key in FEATURE_KEYS}
    corr_sum = np.zeros((channels, channels), dtype=np.float64)
    corr_count = np.zeros((channels, channels), dtype=np.int64)
    selected_rows, selected_corr, selected_valid = [], [], []
    cursor, flat_channels, peak = start, 0, 0.0
    began = time.monotonic()
    for eeg, xy in batches:
        n = len(eeg)
        _require(eeg.shape == (n, channels, 500) and n > 0 and cursor+n <= end
                 and xy.shape == (n, 2) and np.isfinite(xy).all(), 'Invalid feature input batch')
        features = extract_features(eeg)  # Already original units; NEVER inverse-normalize again.
        for key in ('mean', 'std', 'psd', 'bandpower'):
            parts[key].append(features[key])
        parts['waveform_sha256'].append(waveform_hashes(eeg))
        parts['xy_pixels'].append(np.asarray(xy, dtype=np.float64))
        valid = features['correlation_valid']
        pair_valid = valid[:, :, None] & valid[:, None, :]
        w = np.asarray(weights[cursor:cursor+n], dtype=np.int64)
        _require(w.shape == (n,) and np.all(w > 0), 'Invalid reference multiplicity')
        corr_sum += np.sum(features['correlation'].astype(np.float64) * pair_valid * w[:, None, None], axis=0)
        corr_count += np.sum(pair_valid * w[:, None, None], axis=0, dtype=np.int64)
        chosen = probe_rows[(probe_rows >= cursor) & (probe_rows < cursor+n)]
        if len(chosen):
            selected_rows.append(chosen)
            selected_corr.append(features['correlation'][chosen-cursor])
            selected_valid.append(valid[chosen-cursor])
        flat_channels += int(np.sum(~valid))
        peak = max(peak, float(np.max(np.abs(eeg))))
        cursor += n
    _require(cursor == end, 'Feature reader returned an incomplete chunk')
    return dict(**{key: np.concatenate(values) for key, values in parts.items()},
        correlation_sum=corr_sum, correlation_count=corr_count,
        probe_rows=np.concatenate(selected_rows) if selected_rows else np.empty(0, dtype=np.int64),
        probe_correlation=np.concatenate(selected_corr) if selected_corr else np.empty((0, channels, channels), dtype=np.float32),
        probe_correlation_valid=np.concatenate(selected_valid) if selected_valid else np.empty((0, channels), dtype=bool),
        flat_channel_windows=np.array(flat_channels), maximum_absolute_signal=np.array(peak),
        feature_seconds=np.array(time.monotonic()-began))


def cached_features(directory, *, signature, role, count, batch_reader, weights, probe_rows,
                    chunk_size=256, channels=128):
    """Only incomplete 256-row chunks are computed; all full-bank arrays stay small."""
    directory = Path(directory)
    parts = {key: [] for key in FEATURE_KEYS}
    corr_sum = np.zeros((channels, channels), dtype=np.float64)
    corr_count = np.zeros((channels, channels), dtype=np.int64)
    panel_corr = np.empty((len(probe_rows), channels, channels), dtype=np.float32)
    panel_valid = np.empty((len(probe_rows), channels), dtype=bool)
    positions = {int(row): i for i, row in enumerate(probe_rows)}
    seen = set()
    flat_channels, peak, total_seconds = 0, 0.0, 0.0
    fresh_rows, fresh_seconds, last_log = 0, 0.0, time.monotonic()
    for start in range(0, count, chunk_size):
        end = min(start+chunk_size, count)
        name = f'chunk_{start:08d}'
        cached = (directory / (name+'.json')).exists()
        piece = _cached_npz(directory, name, dict(signature=signature, role=role, start=start, end=end),
            lambda: extract_chunk(batch_reader(start, end), start=start, end=end,
                weights=weights, probe_rows=probe_rows, channels=channels))
        _require(all(len(piece[key]) == end-start for key in FEATURE_KEYS), 'Cached feature chunk has wrong length')
        for key in FEATURE_KEYS:
            parts[key].append(piece[key])
        corr_sum += piece['correlation_sum']
        corr_count += piece['correlation_count']
        for i, row in enumerate(piece['probe_rows']):
            _require(int(row) in positions and int(row) not in seen, 'Probe correlation mapping differs')
            panel_corr[positions[int(row)]] = piece['probe_correlation'][i]
            panel_valid[positions[int(row)]] = piece['probe_correlation_valid'][i]
            seen.add(int(row))
        flat_channels += int(piece['flat_channel_windows'])
        peak = max(peak, float(piece['maximum_absolute_signal']))
        total_seconds += float(piece['feature_seconds'])
        if not cached:
            fresh_rows += end-start
            fresh_seconds += float(piece['feature_seconds'])
        if end == count or time.monotonic()-last_log >= 20:
            remaining = (count-end)*fresh_seconds/fresh_rows if fresh_rows else None
            atomic_json(directory / 'progress.json', dict(saved_rows=end, total_rows=count,
                estimated_remaining_feature_seconds=remaining, updated_at_utc=_utc()))
            suffix = f', remaining feature work ~{remaining/60:.1f} min' if remaining is not None else ', cached'
            print(f'{role}: features {end}/{count}{suffix}', flush=True)
            last_log = time.monotonic()
    _require(seen == set(positions), 'Probe correlation coverage incomplete')
    return dict(**{key: np.concatenate(values) for key, values in parts.items()},
        correlation_sum=corr_sum, correlation_count=corr_count,
        probe_correlation=panel_corr, probe_correlation_valid=panel_valid,
        flat_channel_windows=flat_channels, maximum_absolute_signal=peak, feature_seconds=total_seconds)


def _feature_view(features, rows):
    return {key: features[key][rows] for key in ('mean', 'std', 'psd', 'bandpower')}


def correlation_error(real_sum, real_count, fake_sum, fake_count):
    real = np.divide(real_sum, real_count, out=np.zeros_like(real_sum), where=real_count > 0)
    fake = np.divide(fake_sum, fake_count, out=np.zeros_like(fake_sum), where=fake_count > 0)
    valid = (real_count > 0) & (fake_count > 0) & ~np.eye(len(real_sum), dtype=bool)
    return dict(available=True, valid_directed_pairs=int(valid.sum()),
        total_directed_pairs=int(len(real_sum)*(len(real_sum)-1)),
        off_diagonal_mean_absolute_error=float(np.mean(np.abs(fake[valid]-real[valid]))) if valid.any() else None,
        aggregation='Average within-window correlations; real rows weighted by bank condition multiplicity')


def spectral_by_subject(real, fake, subjects, component_by_subject, *, bootstrap, seed):
    floor = _power_floor(real['psd'])
    rows = []
    for subject in np.unique(subjects):
        selected = subjects == subject
        r, f = real['psd'][selected].mean(axis=0, dtype=np.float64), fake['psd'][selected].mean(axis=0, dtype=np.float64)
        delta = 10*np.log10(np.maximum(f, floor)) - 10*np.log10(np.maximum(r, floor))
        rows.append(dict(subject_index=int(subject), component=str(component_by_subject[int(subject)]),
                         samples=int(selected.sum()), psd_rmse_2_44_db=float(np.sqrt(np.mean(delta**2))),
                         psd_mae_2_40_db=float(np.mean(np.abs(delta[:, :20])))))
    values = [row['psd_mae_2_40_db'] for row in rows]
    return dict(per_subject=rows, macro_psd_mae_2_40_db=_bootstrap(values, replicates=bootstrap,
        rng=np.random.default_rng(seed), groups=np.array([row['component'] for row in rows])))


def duplicate_and_repeat_diagnostics(training, fake, conditions):
    hashes = fake['waveform_sha256']
    unique, counts = np.unique(hashes, return_counts=True)
    matches = np.isin(hashes, training['waveform_sha256'])
    positions = conditions['train_position']
    pairs, first = [], {}
    for row, position in enumerate(positions):
        if int(position) in first:
            pairs.append((first[int(position)], row))
        else:
            first[int(position)] = row
    distances, exact = np.empty(0), 0
    if pairs:
        pair_array = np.array(pairs, dtype=np.int64)
        floor = _power_floor(training['bandpower'])
        t = _log_band_features(training['bandpower'], floor)
        scale = t.std(axis=0)
        scale = np.maximum(scale, max(float(np.median(scale))*.01, 1e-6))
        f = _log_band_features(fake['bandpower'], floor)
        distances = np.sqrt(np.mean(((f[pair_array[:, 0]]-f[pair_array[:, 1]])/scale)**2, axis=1))
        exact = int(np.sum(hashes[pair_array[:, 0]] == hashes[pair_array[:, 1]]))
    return dict(samples=len(hashes), unique_waveform_hashes=len(unique),
        repeated_rows_beyond_first=int(np.sum(counts-1)), rows_in_duplicate_groups=int(counts[counts > 1].sum()),
        exact_train_hash_matches=int(matches.sum()), exact_train_hash_match_fraction=float(matches.mean()),
        identical_condition_pairs=len(pairs), identical_waveform_pairs=exact,
        same_condition_log_band_rms_distance_mean=float(distances.mean()) if len(distances) else None,
        same_condition_log_band_rms_distance_quantiles=np.quantile(distances, [.05, .5, .95]).tolist() if len(distances) else None,
        hash_definition='SHA256 of C-contiguous little-endian float32 [128,500] signal',
        limitations=['No exact hash match does not rule out near-copying or memorization.',
                    'Same-condition feature distances measure variation, not whether that variation is realistic.',
                    'Only two draws are available for repeated conditions; no within-condition real replicate baseline.'])


def evaluate_bank(training, generated, conditions, probe_rows, real_probe, real_gaze,
                  panel, component_by_subject, config):
    p, subjects = conditions['train_position'], conditions['subject_index']
    _require(np.array_equal(training['xy_pixels'][p], conditions['xy_pixels'])
             and np.array_equal(generated['xy_pixels'], conditions['xy_pixels']), 'Actual TRAIN gaze/condition alignment differs')
    real = _feature_view(training, p)
    fake = _feature_view(generated, slice(None))
    groups = np.array([component_by_subject[int(s)] for s in subjects])
    full = compare_features(real, fake, conditions['xy_pixels'], subjects,
        permutations=0, bootstrap=config['bootstrap'], seed=config['statistics_seed'], bootstrap_groups=groups)
    full['comparison_kind'] = 'full_bank_vs_same_condition_training_reference'
    full['diversity']['interpretation'] = (
        'Across-window variation includes different gaze conditions and repeated conditions; '
        'same-condition two-draw variation is reported separately, without a real replicate baseline.')
    full['channel_correlation'] = correlation_error(training['correlation_sum'], training['correlation_count'],
                                                   generated['correlation_sum'], generated['correlation_count'])
    full['spectral_by_subject'] = spectral_by_subject(real, fake, subjects, component_by_subject,
        bootstrap=config['bootstrap'], seed=config['statistics_seed']+4)
    full['limitations'] += ['TRAIN reference was seen by the generator; this is in-sample descriptive fidelity.',
        'Real references for repeated conditions are repeated observations, not new independent real trials.',
        'No full-bank permutation tests: window and repeated-condition independence is not assumed.']
    del real
    selected = _feature_view(generated, probe_rows)
    selected.update(correlation=generated['probe_correlation'], correlation_valid=generated['probe_correlation_valid'])
    probe_subjects = np.array(panel['subject_indices'])
    components = np.array(panel['bootstrap_component_ids'])
    probe = compare_features(real_probe, selected, real_gaze, probe_subjects,
        reference_gaze=conditions['xy_normalized'][probe_rows], permutations=config['panel_permutations'],
        bootstrap=config['bootstrap'], seed=config['statistics_seed'], bootstrap_groups=components)
    # reference_gaze permits a second panel's own gaze; correct the legacy function's real-vs-real label.
    probe['comparison_kind'] = 'train_conditioned_generated_vs_existing_inner_validation'
    probe['spectral_by_subject'] = spectral_by_subject(real_probe, selected, probe_subjects, component_by_subject,
        bootstrap=config['bootstrap'], seed=config['statistics_seed']+4)
    probe['limitations'] += ['Only subject and nominal cell are matched; measured continuous gaze differs.',
        'Validation reference was previously used for model selection; it is not an untouched confirmatory test.']
    novelty = novelty_diagnostics(training, real_probe, selected,
        train_subjects=conditions['_train_subjects'], train_stimulus=conditions['_train_stimulus'],
        subjects=probe_subjects, stimulus=np.array(panel['stimulus_indices']),
        bootstrap=config['bootstrap'], seed=config['statistics_seed']+5, bootstrap_groups=components)
    duplicates = duplicate_and_repeat_diagnostics(training, generated, conditions)
    return dict(full_bank=full, validation_probe=probe, validation_probe_novelty=novelty,
        exact_duplicates_and_repeated_conditions=duplicates,
        signal_integrity=dict(all_windows_finite=True, flat_channel_windows=generated['flat_channel_windows'],
                              maximum_absolute_signal=generated['maximum_absolute_signal']),
        feature_extraction_seconds=generated['feature_seconds'], training_steps=0, generated_samples=0)


def _metric_row(name, scope, metrics):
    macro = metrics.get('spectral_by_subject', {}).get('macro_psd_mae_2_40_db', {}).get('estimate')
    return dict(model=name, reference_scope=scope, samples=metrics['sample_count'],
        pooled_psd_rmse_db=metrics['spectral']['mean_psd_log_rmse_db'],
        macro_subject_psd_mae_2_40_db=macro, spectral_shape_rmse_db=metrics['spectral']['normalized_psd_shape_log_rmse_db'],
        amplitude_error_percent=100*metrics['amplitude']['mean_absolute_relative_channel_std_error']
            if metrics['amplitude']['mean_absolute_relative_channel_std_error'] is not None else None,
        channel_correlation_mae=metrics['channel_correlation']['off_diagonal_mean_absolute_error'],
        subject_profile_rmse=metrics['subject_fingerprint']['macro_standardized_rmse'],
        within_subject_variance_ratio=metrics['diversity']['within_subject_standardized_log_band_variance_ratio'],
        gaze_association_mae=metrics['gaze_association']['within_subject_feature_correlation_mae'])


def _write_reports(output, candidates, real_vs_real, subject_to_index):
    rows, per_subject = [], []
    names = {v: k for k, v in subject_to_index.items()}
    for candidate in candidates:
        for scope in ('full_bank', 'validation_probe'):
            metrics = candidate[scope]
            rows.append(_metric_row(candidate['candidate'], scope, metrics))
            per_subject.extend(dict(model=candidate['candidate'], reference_scope=scope,
                subject_id=names[row['subject_index']], **row) for row in metrics['spectral_by_subject']['per_subject'])
    for filename, records in [('comparison.csv', rows), ('per_subject.csv', per_subject)]:
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        _atomic_text(output / filename, buffer.getvalue(), encoding='utf-8-sig')
    labels = {name: f'مولد {i}' for i, name in enumerate(APPROVED, 1)}
    lines = ['# ارزیابی بانک‌های دادهٔ مصنوعی', '',
        'این گزارش کیفیت سیگنال را بررسی می‌کند؛ دقت پیش‌بینی نگاه هنوز ارزیابی نشده است.', '',
        'بخش نخست تمام نمونه‌های بانک را با مرجع واقعی همان شرط‌های آموزش مقایسه می‌کند. مرجع برای مولد دیده‌شده است.',
        'بخش دوم یک زیرمجموعهٔ ثابت ۵۰۰تایی را با مرجع اعتبارسنجی قبلی می‌سنجد؛ فرد و موقعیت اسمی یکسان، اما مختصات واقعی نگاه ممکن است متفاوت باشد.', '']
    measures = [('خطای طیف کلی، دسی‌بل', 'pooled_psd_rmse_db'),
                ('میانگین خطای طیف افراد، دسی‌بل', 'macro_subject_psd_mae_2_40_db'),
                ('خطای شکل طیف، دسی‌بل', 'spectral_shape_rmse_db'), ('خطای دامنه، درصد', 'amplitude_error_percent')]
    secondary = [('خطای ارتباط کانال‌ها', 'channel_correlation_mae'), ('خطای ویژگی فردی', 'subject_profile_rmse'),
                 ('نسبت پراکندگی درون فرد', 'within_subject_variance_ratio'), ('خطای ارتباط با نگاه', 'gaze_association_mae')]
    for scope, title in [('full_bank', 'تمام بانک؛ مرجع آموزش هم‌شرط'),
                         ('validation_probe', 'زیرمجموعهٔ ۵۰۰تایی؛ مرجع اعتبارسنجی')]:
        lines += ['## '+title, '']
        current = [row for row in rows if row['reference_scope'] == scope]
        if scope == 'validation_probe':
            current += [_metric_row('real_vs_real', scope, real_vs_real)]
        for columns in (measures, secondary):
            lines += ['| روش | '+' | '.join(label for label, _ in columns)+' |', '|:---|'+'---:|'*len(columns)]
            for row in current:
                lines.append('| '+labels.get(row['model'], 'مرجع واقعی با واقعی')+' | '+' | '.join(
                    '—' if row[key] is None else f'{row[key]:.5f}' for _, key in columns)+' |')
            lines.append('')
    lines += ['خطاهای کمتر بهترند؛ نسبت پراکندگی نزدیک یک مطلوب است، اما به‌تنهایی کیفیت را ثابت نمی‌کند.',
        'مرجع واقعی‌باواقعی از گزارش قبلی بازاستفاده شده است. میانگین فردی طیف آن در این گزارش قدیمی موجود نیست.',
        'به‌دلیل تفاوت شرط‌های پیوسته و نویز، اختلاف با ارزیابی‌های تولید قبلی را به تغییر خود مدل نسبت ندهید.', '',
        '| مولد | ردیف تکراری اضافه | تطابق بیتی با آموزش | جفت‌های شرط یکسان | جفت‌های سیگنال یکسان |',
        '|:---|---:|---:|---:|---:|']
    for row in candidates:
        d = row['exact_duplicates_and_repeated_conditions']
        lines.append(f'| {labels[row["candidate"]]} | {d["repeated_rows_beyond_first"]} | '
            f'{d["exact_train_hash_matches"]} | {d["identical_condition_pairs"]} | {d["identical_waveform_pairs"]} |')
    lines += ['', 'تطابق بیتی پس از تبدیل به اعداد ۳۲بیتی سنجیده می‌شود؛ نبود تطابق، حفظ‌نکردن نمونه‌های نزدیک را ثابت نمی‌کند.',
        'فاصلهٔ نزدیک‌ترین همسایه و تنوع شرط تکراری در گزارش جداگانهٔ هر مولد ثبت شده‌اند.',
        'آزمون‌های جایگشتی و بازه‌ها اکتشافی‌اند؛ افرادِ دارای منشأ محتمل مشترک در یک گروه بازنمونه‌گیری قرار دارند.',
        'هیچ آستانهٔ قبولی، انتخاب خودکار مولد یا آموزش پیش‌بین انجام نشده است.']
    _atomic_text(output / 'report.md', '\n'.join(lines)+'\n')


def run(root, count=13793):
    from threadpoolctl import threadpool_limits
    from .c_generator_training_data import _load_role_metadata
    root = Path(root).resolve()
    print('Verifying four completed banks and cached references. CPU only; zero training/generation.', flush=True)
    contract = preflight(root, count)
    signature, config = _signature(contract), contract['config']
    output = _path(root, f'{OUTPUT}/n{count}')
    with _queue_lock(output):
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            _require(_read(manifest_path) == dict(signature=signature, contract=contract), 'Evaluation contract changed')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Evaluation output lacks a manifest')
            atomic_json(manifest_path, dict(signature=signature, contract=contract))
        for relative in CODE:
            target = output / 'source_snapshot' / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, target)
            _require(_sha(target) == contract['code_sha256'][relative], 'Evaluation snapshot changed')
        if (output / 'summary.json').exists():
            saved = _read(output / 'summary.json')
            _require(saved['signature'] == signature and saved['status'] == 'completed', 'Invalid completed evaluation')
            for relative, digest in saved['artifact_sha256'].items():
                _require(_sha(_path(output, relative)) == digest, f'Evaluation output changed: {relative}')
            print('Evaluation already complete and verified; no features or metrics repeated.', flush=True)
            return saved
        _require(shutil.disk_usage(output).free >= 2*1024**3, 'Need about 2 GiB free for feature caches')
        # Freeze file stats across the read-only analysis, after checksum verification.
        stamps = {p: ((s := (root / p).stat()).st_size, s.st_mtime_ns) for p in contract['consumed_sha256']}
        began = time.monotonic()
        try:
            with threadpool_limits(limits=config['cpu_threads']):
                spec = load_generator_split(root)
                roles, _ = _load_role_metadata(spec)
                normalization = load_normalization(root, 'artifacts/c_generator_normalization_v1')
                with np.load(root / contract['bank_root'] / 'conditions.npz', allow_pickle=False) as src:
                    conditions = {key: src[key].copy() for key in src.files}
                validate_conditions(conditions, spec, roles['train'], normalization, count)
                panel = contract['reference_panel']
                probe_rows = choose_probe(conditions, panel, config['panel_seed'])
                atomic_json(output / 'probe_selection.json', dict(signature=signature, seed=config['panel_seed'],
                    bank_rows=probe_rows.tolist(), source_indices=conditions['source_index'][probe_rows].tolist(),
                    reference_source_indices=panel['source_indices'], selection_uses_signals=False))
                component_by_subject = {}
                for subject, component in zip(panel['subject_indices'], panel['bootstrap_component_ids']):
                    _require(subject not in component_by_subject or component_by_subject[subject] == component,
                             'Identity component mapping differs')
                    component_by_subject[subject] = component
                with np.load(root / PREVIOUS / 'real_features.npz', allow_pickle=False) as src:
                    real_probe = {key: src[key].copy() for key in src.files}
                with np.load(root / PREVIOUS / 'real_panel.npz', allow_pickle=False) as src:
                    real_gaze = src['xy'].copy()  # Do not decode the cached EEG member.
                    _require(src['source_index'].tolist() == panel['source_indices']
                             and src['subject_index'].tolist() == panel['subject_indices'], 'Validation panel rows differ')
                weights = np.bincount(conditions['train_position'], minlength=len(spec.train_indices))
                def real_batches(start, end):
                    iterator = iter_train_batches(spec, batch_size=config['feature_batch_size'],
                        positions=range(start, end), normalization=None, dtype=np.float64)
                    try:
                        for batch in iterator:
                            yield batch['eeg'], batch['xy']
                    finally:
                        iterator.close()
                print('[1/5] Extracting TRAIN reference once; only authorized inner-TRAIN rows.', flush=True)
                training = cached_features(output / 'features/train', signature=signature, role='train',
                    count=len(spec.train_indices), batch_reader=real_batches, weights=weights,
                    probe_rows=np.empty(0, dtype=np.int64), chunk_size=config['cache_chunk_size'])
                _require(np.array_equal(training['xy_pixels'][conditions['train_position']], conditions['xy_pixels']),
                         'Bank actual gaze does not equal its claimed training source')
                conditions['_train_subjects'] = np.array([spec.subject_to_index[s] for s in spec.train_subject_ids])
                conditions['_train_stimulus'] = roles['train'].stimulus_indices
                reports = []
                for index, bank in enumerate(contract['banks'], 2):
                    name = bank['candidate']
                    print(f'[{index}/5] {name}: {count} windows, plus cached-validation probe.', flush=True)
                    directory = output / name
                    def compute_report():
                        eeg = np.load(root / bank['eeg_path'], mmap_mode='r', allow_pickle=False)
                        try:
                            _require(eeg.shape == (count, 128, 500) and eeg.dtype == np.float32, 'Bank NPY schema differs')
                            def batches(start, end):
                                for a in range(start, end, config['feature_batch_size']):
                                    b = min(a+config['feature_batch_size'], end)
                                    yield eeg[a:b], conditions['xy_pixels'][a:b]
                            generated = cached_features(output / 'features' / name, signature=signature, role=name,
                                count=count, batch_reader=batches, weights=np.ones(count, dtype=np.int64),
                                probe_rows=probe_rows, chunk_size=config['cache_chunk_size'])
                        finally:
                            eeg._mmap.close()
                        result = evaluate_bank(training, generated, conditions, probe_rows, real_probe, real_gaze,
                                               panel, component_by_subject, config)
                        return dict(candidate=name, **result)
                    report = _cached_report(directory, 'report', dict(signature=signature, candidate=name), compute_report)
                    reports.append(report)
                    atomic_json(output / 'progress.json', dict(completed_models=len(reports), total_models=4,
                        last_candidate=name, updated_at_utc=_utc()))
                old = _read(root / PREVIOUS / 'summary.json')
                _write_reports(output, reports, old['real_vs_real'], spec.subject_to_index)
            for relative, stamp in stamps.items():
                stat = (root / relative).stat()
                _require((stat.st_size, stat.st_mtime_ns) == stamp, f'Input changed during evaluation: {relative}')
            for relative, digest in contract['code_sha256'].items():
                _require(_sha(root / relative) == digest, 'Evaluation source changed during execution')
            artifacts = ['probe_selection.json', 'comparison.csv', 'per_subject.csv', 'report.md']
            artifacts += [f'{name}/report.json' for name in APPROVED]
            summary = dict(status='completed', signature=signature, production_signature=contract['production_signature'],
                candidates=reports, reused_real_vs_real=old['real_vs_real'], total_synthetic_samples=4*count,
                real_training_reference_samples=9656, validation_probe_per_model=500,
                training_steps=0, generated_samples=0, predictors_trained=0, inner_test_accessed=False,
                outer_validation_accessed=False, outer_test_accessed=False, scheduled_rest_seconds=0,
                current_invocation_seconds=time.monotonic()-began, completed_at_utc=_utc(),
                artifact_sha256={p: _sha(output / p) for p in artifacts})
            atomic_json(output / 'summary.json', summary)
            print(f'All four banks evaluated: {output / "report.md"}', flush=True)
            return summary
        except BaseException as exc:
            atomic_json(output / 'interruption.json', dict(signature=signature, type=type(exc).__name__, message=str(exc),
                at_utc=_utc(), resume='Repeat the identical command; complete feature chunks and model reports are reused.'))
            raise
