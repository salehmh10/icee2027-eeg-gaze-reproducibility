"""Resumable, bounded comparison of ten already-trained C checkpoints.

No optimization, cooling schedule, automatic winner, or test-data access.
Imports have no data/model side effects. Frozen training sources stay unchanged.
"""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock


OUTPUT = 'artifacts/c_generator_validation_v1'
TRAINING = 'artifacts/c_generator_training_v1'
CONFIG = 'configs/c_generator_validation_v1.json'
CODE = (CONFIG, 'scripts/c_04_validate_generators.py',
        'src/eeg_gaze/c_generator_validation.py',
        'src/eeg_gaze/c_generator_validation_metrics.py')
APPROVED = [('g1', 80), ('g1', 90), ('g1', 100), ('g2', 60), ('g2', 99),
            ('g2', 100), ('g3', 40), ('g3', 50), ('g3', 53), ('g3', 60)]


def _choose_panels(subjects, stimulus, groups, seed, reference_seed, *,
                   expected_subjects=20, expected_cells=25):
    """Select without EEG/actual gaze; two distinct rows per subject/nominal cell.

    Prefer a different split-block for the real reference where available.
    Disjoint rows alone do not make recordings or people independent.
    """
    subjects, stimulus, groups = map(np.asarray, (subjects, stimulus, groups))
    _require(subjects.ndim == 1 and subjects.shape == stimulus.shape == groups.shape,
             'Panel metadata shapes disagree')
    _require(subjects.dtype.kind in 'iu' and stimulus.dtype.kind in 'iu', 'Integer cell IDs required')
    _require(np.array_equal(np.unique(subjects), np.arange(expected_subjects)),
             'Unexpected subject coverage')
    _require(np.all((stimulus >= -1) & (stimulus < expected_cells)), 'Unexpected stimulus cell')
    rng, reference_rng = np.random.default_rng(seed), np.random.default_rng(reference_seed)
    first, second, different_groups = [], [], 0
    for subject in range(expected_subjects):
        for cell in range(expected_cells):
            rows = np.flatnonzero((subjects == subject) & (stimulus == cell))
            _require(len(rows) >= 2, 'Each subject/cell needs two distinct validation rows')
            a = int(rng.choice(rows))
            others = rows[rows != a]
            independent_blocks = others[groups[others] != groups[a]]
            pool = independent_blocks if len(independent_blocks) else others
            b = int(reference_rng.choice(pool))
            different_groups += int(groups[a] != groups[b])
            first.append(a)
            second.append(b)
    first, second = np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)
    _require(not np.intersect1d(first, second).size, 'Reference panels overlap')
    return first, second, dict(sample_count=len(first), different_block_pair_count=different_groups,
        same_block_pair_count=len(first) - different_groups,
        interpretation='Disjoint validation rows, matched by identity/nominal cell; not independent recordings. '
                       'Each real panel uses its own measured gaze. No exact waveform target is implied.')


def _panel_metadata(root, spec):
    from .c_generator_training_data import _load_role_metadata
    roles, coordinates = _load_role_metadata(spec)
    records = list(csv.DictReader(io.StringIO(
        (root / 'artifacts/c_generator_split_v1/assignments.csv').read_text(encoding='utf-8'))))
    by_index = {int(row['sample_index']): row for row in records if row['inner_split'] == 'validation'}
    validation = roles['validation']
    subjects = np.array([spec.subject_to_index[s] for s in validation.subject_ids], dtype=np.int64)
    groups = np.array([by_index[int(i)]['group_id'] for i in validation.source_indices])
    components = np.array([by_index[int(i)]['component_id'] for i in validation.source_indices])
    return validation, subjects, groups, coordinates, components


def preflight(root):
    """Verify opaque checkpoint bytes and metadata; never load weights/source EEG."""
    from .c_generator_data import load_generator_split, load_normalization
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    _require(config['schema_version'] == 1 and config['panel_count'] == 500 and
             [(x['model'], x['epoch']) for x in config['candidates']] == APPROVED,
             'Expected approved 3+3+4 checkpoint queue and 500 samples per candidate')
    _require(config['sampling_steps'] == 100 and config['batch_size'] == 4 and
             config['precision'] == 'float32' and config['sampler'] == 'ddim_velocity_eta0_no_clipping' and
             config['rest_seconds'] == config['training_steps'] == 0,
             'Expected 100-step FP32 DDIM, no training, and no scheduled rests')
    for key in ('cpu_threads', 'feature_batch_size', 'permutations', 'bootstrap'):
        _require(type(config[key]) is int and config[key] > 0, f'Invalid {key}')
    manifest = _read(root / TRAINING / 'manifest.json')
    training_contract, signature = manifest['contract'], manifest['signature']
    _require(_signature(training_contract) == signature, 'Training manifest signature differs')
    for relative, digest in training_contract['code_sha256'].items():
        _require(_sha(root / relative) == digest and
                 _sha(root / TRAINING / 'source_snapshot' / relative) == digest,
                 f'Frozen training source/config changed: {relative}')
    summary = _read(root / TRAINING / 'summary.json')
    _require(summary['status'] == 'completed' and summary['signature'] == signature,
             'All training must be completed before validation generation')
    results = {name: _read(root / TRAINING / name / 'result.json') for name in ('g1', 'g2', 'g3')}
    _require(summary['models'] == [results[name] for name in ('g1', 'g2', 'g3')],
             'Training summary/results disagree')
    spec = load_generator_split(root)
    load_normalization(root, root / 'artifacts/c_generator_normalization_v1')
    _require(training_contract['split_input_sha256'] == spec.input_sha256 and
             training_contract['source_archive_sha256'] == spec.archive_sha256,
             'Training split/source binding differs')
    for filename, key in (('normalization.json', 'normalization_sha256'),
                          ('manifest.json', 'normalization_manifest_sha256')):
        _require(_sha(root / 'artifacts/c_generator_normalization_v1' / filename) == training_contract[key],
                 'Frozen training normalization changed')
    candidates = []
    for candidate in config['candidates']:
        model, epoch, filename = candidate['model'], candidate['epoch'], candidate['file']
        result = results[model]
        _require(result['status'] == 'completed' and result['signature'] == signature and result['model'] == model,
                 'Invalid trained model result')
        expected_name = ('best_denoising.pt' if epoch == result['best_denoising_epoch'] and
                         (model, epoch) in [('g2', 99), ('g3', 53)] else f'milestone_epoch_{epoch:03d}.pt')
        _require(filename == expected_name and epoch <= result['completed_epochs'], 'Unexpected checkpoint path/epoch')
        recorded = {**result['artifact_sha256'], **result['checkpoint_sha256']}
        path = root / TRAINING / model / filename
        digest = _sha(path)
        _require(recorded.get(filename) == digest, f'Checkpoint hash mismatch: {path}')
        candidates.append(dict(candidate, path=path.relative_to(root).as_posix(), sha256=digest,
                               id=f'{model}_epoch_{epoch:03d}'))
    role, subjects, groups, coordinates, components = _panel_metadata(root, spec)
    panel, reference, coverage = _choose_panels(subjects, role.stimulus_indices, groups,
                                                config['panel_seed'], config['reference_seed'])
    panel_info = dict(validation_positions=panel.tolist(), reference_validation_positions=reference.tolist(),
                      source_indices=role.source_indices[panel].tolist(),
                      reference_source_indices=role.source_indices[reference].tolist(),
                      subject_indices=subjects[panel].tolist(),
                      bootstrap_component_ids=components[panel].tolist(),
                      stimulus_indices=role.stimulus_indices[panel].tolist(),
                      nominal_coordinates=[list(point) for point in coordinates],
                      subject_to_index=spec.subject_to_index, coverage=coverage,
                      conditioning='actual measured continuous xy and known subject ID; nominal cell for balancing only')
    return dict(schema_version=1, config=config, candidates=candidates, panel=panel_info,
                training_signature=signature, training_manifest_sha256=_sha(root / TRAINING / 'manifest.json'),
                normalization_sha256=training_contract['normalization_sha256'],
                normalization_manifest_sha256=training_contract['normalization_manifest_sha256'],
                split_input_sha256=spec.input_sha256, source_archive_sha256=spec.archive_sha256,
                code_sha256={**training_contract['code_sha256'], **{p: _sha(root / p) for p in CODE}},
                source_archive_checked_during_preflight=False)


def _atomic_npz(path, arrays):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez(stream, **arrays)  # Uncompressed: no repeated expensive compression.
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _cached_npz(directory, name, identity, builder):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload, manifest = directory / f'{name}.npz', directory / f'{name}.json'
    if manifest.exists():
        saved = _read(manifest)
        _require(saved['identity'] == identity, f'Cached {name} belongs to another protocol')
        _require(payload.exists() and _sha(payload) == saved['sha256'], f'Cached {name} changed or is incomplete')
        with np.load(payload, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    arrays = {key: np.asarray(value) for key, value in builder().items()}
    _require(arrays and all(value.dtype.kind != 'O' for value in arrays.values()), 'Object caches are forbidden')
    _atomic_npz(payload, arrays)
    atomic_json(manifest, dict(identity=identity, sha256=_sha(payload), created_at_utc=_utc()))
    return arrays


def _cached_report(directory, name, identity, builder):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{name}.json'
    if path.exists():
        saved = _read(path)
        _require(saved['identity'] == identity and _signature(saved['report']) == saved['report_sha256'],
                 f'Cached {name} identity/content changed')
        return saved['report']
    report = builder()
    atomic_json(path, dict(identity=identity, report=report, report_sha256=_signature(report), created_at_utc=_utc()))
    return report


def _original(eeg, normalization):
    return (eeg.astype(np.float64) * np.asarray(normalization['eeg_std'])[None, :, None]
            + np.asarray(normalization['eeg_mean'])[None, :, None])


def _extract_batches(eeg, normalization, batch_size):
    from .c_generator_validation_metrics import extract_features
    pieces = []
    for start in range(0, len(eeg), batch_size):
        pieces.append(extract_features(_original(eeg[start:start + batch_size], normalization)))
    return {key: np.concatenate([piece[key] for piece in pieces], axis=0) for key in pieces[0]}


def _training_features(data, config):
    from .c_generator_validation_metrics import extract_novelty_features
    parts = []
    last_log = time.monotonic()
    for start in range(0, len(data.train), config['feature_batch_size']):
        batch = data.train.get_batch(range(start, min(len(data.train), start + config['feature_batch_size'])))
        parts.append(extract_novelty_features(_original(batch['eeg'], data.normalization)))
        if time.monotonic() - last_log > 30:
            print(f'TRAIN feature reference (no fitting): {start + len(batch["eeg"])}/{len(data.train)}', flush=True)
            last_log = time.monotonic()
    features = {key: np.concatenate([part[key] for part in parts], axis=0) for key in parts[0]}
    return dict(features, subjects=data.train.subject_indices.copy(),
                stimulus=data.train.stimulus_indices.copy(), source_indices=data.train.source_indices.copy())


def _generate(root, candidate, contract, panel):
    import torch
    from .c_generator_models import build_generator
    from .c_generator_pilot import _geometry, cosine_alpha_bar
    from .c_generator_quality import sample_ddim
    config = contract['config']
    architecture = _read(root / 'configs/c_generator_pilot_v1.json')
    coordinates = None
    if architecture['models'][candidate['model']].get('use_geometry'):
        points, _ = _geometry(root, architecture['geometry'])
        coordinates = torch.as_tensor(points, dtype=torch.float32)
    path = root / candidate['path']
    _require(_sha(path) == candidate['sha256'], 'Checkpoint changed after preflight')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    _require(saved['signature'] == contract['training_signature'] and saved['epoch'] == candidate['epoch'],
             'Checkpoint payload signature/epoch mismatch')
    model = build_generator(candidate['model'], len(contract['panel']['subject_to_index']),
                            architecture['models'][candidate['model']],
                            electrode_coordinates=coordinates)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model = model.to('cuda')
    started, last_log, steps = time.monotonic(), time.monotonic(), 0
    def progress():
        nonlocal last_log, steps
        steps += 1
        if steps % config['sampling_steps'] == 0 and time.monotonic() - last_log >= 20:
            done = min(steps // config['sampling_steps'] * config['batch_size'], config['panel_count'])
            elapsed = time.monotonic() - started
            print(f'{candidate["id"]}: {done}/500 generated | elapsed={elapsed / 60:.1f} min '
                  f'| remaining~{elapsed / max(done, 1) * (500 - done) / 60:.1f} min', flush=True)
            last_log = time.monotonic()
    try:
        generated = sample_ddim(model, alpha_bar=cosine_alpha_bar('cuda'), gaze=panel['xy'],
                                subjects=panel['subject_index'], device='cuda',
                                batch_size=config['batch_size'], seed=config['sampling_seed'],
                                sampling_steps=config['sampling_steps'], cooling=progress)
        torch.cuda.synchronize()
        return dict(eeg=generated, generation_seconds=np.array(time.monotonic() - started))
    finally:
        del model
        torch.cuda.empty_cache()


def _flat_numbers(value, prefix=''):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            result.update(_flat_numbers(child, f'{prefix}.{key}' if prefix else key))
    elif value is None or isinstance(value, (int, float)) and not isinstance(value, bool):
        result[prefix] = value
    return result


def _write_comparison(output, reference, candidates):
    rows = [dict(candidate='real_vs_real', **_flat_numbers(reference))]
    rows += [dict(candidate=item['id'], **_flat_numbers(item['metrics']),
                  **{f'novelty.{k}': v for k, v in _flat_numbers(item['novelty']).items()},
                  generation_seconds=item['generation_seconds']) for item in candidates]
    columns = ['candidate'] + sorted(set().union(*(row.keys() for row in rows)) - {'candidate'})
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(output / 'comparison.csv', text.getvalue(), encoding='utf-8-sig')
    measures = (
        ('طیف', 'spectral.mean_psd_log_rmse_db'),
        ('شکل طیف', 'spectral.normalized_psd_shape_log_rmse_db'),
        ('خطای نسبی دامنه', 'amplitude.mean_absolute_relative_channel_std_error'),
        ('روابط کانال‌ها', 'channel_correlation.off_diagonal_mean_absolute_error'),
        ('ویژگی فردی', 'subject_fingerprint.macro_standardized_rmse'),
        ('ارتباط با نگاه', 'gaze_association.within_subject_feature_correlation_mae'),
    )
    lines = ['# مقایسهٔ ۱۰ نقطهٔ ذخیرهٔ مولدها', '',
             'در شش ستون جدول، مقدار کمتر به معنی فاصلهٔ کمتر از پنل واقعی است. این معیارها هم‌مقیاس نیستند و امتیاز ترکیبی یا برندهٔ خودکار ندارند.', '',
             '| نقطهٔ ذخیره | ' + ' | '.join(label for label, _ in measures) + ' |',
             '|---|' + '---:|' * len(measures)]
    for row in rows:
        values = [row.get(key) for _, key in measures]
        lines.append('| ' + row['candidate'] + ' | ' + ' | '.join(
            'نامعین' if value is None else f'{value:.5f}' for value in values) + ' |')
    lines += ['', 'هر نقطه ۵۰۰ نمونه با شرط و نویز مشترک دارد. مرجع واقعی با واقعی از بلوک‌های متفاوت و با مختصات واقعیِ خود هر پنل محاسبه شده است.',
              'توزیع توان باندها، تنوع، تحلیل‌های جایگشتی، بازنمونه‌گیری و فاصله از آموزش در گزارش هر نقطه و جدول کامل آمده‌اند.',
              'فاصلهٔ نزدیک در فضای ویژگی اثبات کپی شکل موج نیست. ارتباط ویژگی با نگاه، دقت پیش‌بینی نگاه نیست. مقادیر احتمال جایگشتی اکتشافی و بدون اصلاح چندمقایسه‌ای هستند.',
              'بازنمونه‌گیری براساس مؤلفه‌های محافظه‌کارانهٔ هویت انجام می‌شود. این مرحله انتخاب بر اعتبارسنجی است و آزمون نهایی را باز نمی‌کند.',
              'کیفیت گزارش‌شده مربوط به همین وزن و نمونه‌گیر صدمرحله‌ای است. هیچ آموزش تازه یا استراحت زمان‌بندی‌شده‌ای اجرا نشده است.', '']
    _atomic_text(output / 'report.md', '\n'.join(lines))


def _atomic_text(path, value, encoding='utf-8'):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('w', encoding=encoding, newline='') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_validation_queue(root):
    import torch
    from threadpoolctl import threadpool_limits
    from .c_generator_pilot import _runtime_identity
    from .c_generator_training_data import open_training_data
    from .c_generator_validation_metrics import compare_features, novelty_diagnostics
    root = Path(root).resolve()
    print('Preflight: verifying frozen inputs and all ten checkpoint files. No training.', flush=True)
    contract = preflight(root)
    config = contract['config']
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe validation output')
    with _queue_lock(output):
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            manifest = _read(manifest_path)
            _require(manifest['contract'] == contract and manifest['signature'] == _signature(contract),
                     'Validation code/config/data changed. Preserve previous outputs; no silent overwrite.')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Output exists without a validation manifest')
            manifest = dict(contract=contract, signature=_signature(contract), created_at_utc=_utc(),
                            runtime=None)
            atomic_json(manifest_path, manifest)
        signature = manifest['signature']
        summary_path = output / 'summary.json'
        if summary_path.exists():
            summary = _read(summary_path)
            _require(summary['signature'] == signature and summary['status'] == 'completed', 'Invalid completed summary')
            for relative, digest in summary['artifact_sha256'].items():
                _require(_sha(output / relative) == digest, f'Completed artifact changed: {relative}')
            print(f'All ten candidates already complete. No generation repeated: {summary_path}', flush=True)
            return summary
        _require(torch.cuda.is_available(), 'CUDA is required; no automatic CPU inference fallback')
        runtime = _runtime_identity('cuda')
        if manifest['runtime'] is not None:
            _require(manifest['runtime'] == runtime, 'Runtime/hardware changed during validation resume')
        else:
            manifest['runtime'] = runtime
            atomic_json(manifest_path, manifest)
        for relative in CODE:
            destination = output / 'source_snapshot' / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, destination)
            _require(_sha(destination) == contract['code_sha256'][relative],
                     f'Validation source snapshot changed: {relative}')
        torch.set_num_threads(config['cpu_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        identity = lambda role: dict(signature=signature, role=role)
        started = time.monotonic()
        try:
            with threadpool_limits(limits=config['cpu_threads']), open_training_data(root) as data:
                print('Preparing two balanced real validation panels and a cached TRAIN feature reference.', flush=True)
                panel = _cached_npz(output, 'real_panel', identity('real_panel'),
                    lambda: data.validation.get_batch(contract['panel']['validation_positions']))
                reference_panel = _cached_npz(output, 'real_reference_panel', identity('real_reference_panel'),
                    lambda: data.validation.get_batch(contract['panel']['reference_validation_positions']))
                for batch, key in ((panel, 'source_indices'), (reference_panel, 'reference_source_indices')):
                    _require(batch['source_index'].tolist() == contract['panel'][key] and
                             batch['subject_index'].tolist() == contract['panel']['subject_indices'],
                             'Cached panel identity changed')
                real_features = _cached_npz(output, 'real_features', identity('real_features'),
                    lambda: _extract_batches(panel['eeg'], data.normalization, config['feature_batch_size']))
                reference_features = _cached_npz(output, 'real_reference_features', identity('real_reference_features'),
                    lambda: _extract_batches(reference_panel['eeg'], data.normalization, config['feature_batch_size']))
                stats = dict(permutations=config['permutations'], bootstrap=config['bootstrap'],
                             seed=config['statistics_seed'],
                             bootstrap_groups=np.asarray(contract['panel']['bootstrap_component_ids']))
                reference = _cached_report(output, 'real_vs_real', identity('real_vs_real'),
                    lambda: compare_features(real_features, reference_features, panel['xy'], panel['subject_index'],
                                             reference_gaze=reference_panel['xy'], **stats))
                del reference_features, reference_panel
                train_features = _cached_npz(output, 'train_features', identity('train_features'),
                    lambda: _training_features(data, config))
                candidates = []
                for index, candidate in enumerate(contract['candidates'], 1):
                    print(f'[{index}/10] {candidate["id"]}: generating/loading 500 samples and evaluating.', flush=True)
                    destination = output / candidate['id']
                    bank = _cached_npz(destination, 'generated', identity(candidate['id'] + '/generated'),
                        lambda: _generate(root, candidate, contract, panel))
                    _require(bank['eeg'].shape == (500, 128, 500) and np.isfinite(bank['eeg']).all(),
                             'Invalid generated EEG bank')
                    features = _cached_npz(destination, 'features', identity(candidate['id'] + '/features'),
                        lambda: _extract_batches(bank['eeg'], data.normalization, config['feature_batch_size']))
                    def evaluate():
                        metrics = compare_features(real_features, features, panel['xy'], panel['subject_index'], **stats)
                        novelty = novelty_diagnostics(train_features, real_features, features,
                            train_subjects=train_features['subjects'], subjects=panel['subject_index'],
                            train_stimulus=train_features['stimulus'], stimulus=np.asarray(contract['panel']['stimulus_indices']),
                            bootstrap=config['bootstrap'], seed=config['statistics_seed'] + 3,
                            bootstrap_groups=np.asarray(contract['panel']['bootstrap_component_ids']))
                        return dict(id=candidate['id'], model=candidate['model'], epoch=candidate['epoch'],
                                    checkpoint_sha256=candidate['sha256'], metrics=metrics, novelty=novelty,
                                    generation_seconds=float(bank['generation_seconds']))
                    result = _cached_report(destination, 'report', identity(candidate['id'] + '/report'), evaluate)
                    candidates.append(result)
                    atomic_json(output / 'progress.json', dict(signature=signature, completed_candidates=index,
                                total_candidates=10, last_candidate=candidate['id'], updated_at_utc=_utc()))
                    print(f'[{index}/10] Complete: {destination / "report.json"}', flush=True)
                    del bank, features
                _write_comparison(output, reference, candidates)
            _require(all(_sha(root / p) == digest for p, digest in contract['code_sha256'].items()),
                     'Source changed during validation execution')
            summary = dict(signature=signature, status='completed', candidates=candidates,
                real_vs_real=reference, panel=contract['panel'], synthetic_sample_count=5000,
                training_steps=0, scheduled_rest_seconds=0, automatic_checkpoint_selection=False,
                inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
                predictors_trained=False, sample_units='TRAIN-normalized EEG float32, N x 128 x 500; metrics in original units',
                sampling=dict(method=config['sampler'], steps=100, seed=config['sampling_seed'], common_initial_noise=True),
                current_invocation_seconds=time.monotonic() - started, completed_at_utc=_utc(),
                limitations=['Validation selection is exploratory and uses one noise draw per exact condition.',
                             '500 samples cover 20 known identities x 25 nominal cells; stimulus-off rows excluded.',
                             'Real-vs-real reference is a contextual yardstick, not an acceptance threshold.',
                             'No causal condition-intervention test or downstream gaze-prediction claim.',
                             'Results characterize the supplied checkpoint with the fixed 100-step sampler.',
                             'Reruns resume cached banks; an interrupted unsaved bank restarts at most 500 samples.'])
            summary['artifact_sha256'] = {p.relative_to(output).as_posix(): _sha(p)
                for p in sorted(output.rglob('*')) if p.is_file() and
                p.name not in ('queue.lock', 'manifest.json', 'summary.json', 'progress.json', 'failure.json') and
                not p.name.endswith('.tmp')}
            atomic_json(summary_path, summary)
            print(f'All 10 checkpoints / 5000 synthetic samples completed: {summary_path}', flush=True)
            print(f'Comparison table: {output / "comparison.csv"}', flush=True)
            return summary
        except BaseException as exc:
            atomic_json(output / 'failure.json', dict(signature=signature, type=type(exc).__name__,
                message=str(exc), at_utc=_utc(), resume='Rerun the same command; completed banks/features/reports are reused.',
                automatic_retry=False))
            raise
