"""Fixed-checkpoint, common-noise development sampler study; explicit launch only.

Adds outputs, never modifies a historical artifact. No optimizer, production
bank, final test, predictor, stochastic sampler, or automatic winner selection.
"""
from pathlib import Path
import csv
import io
import math
import shutil
import time

import numpy as np

from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_validation import _atomic_text, _cached_npz, _cached_report
from .c_synthetic_banks import _array_sha, original_units, write_bank
from .c_g8_sampler_solver import sample_flow, function_evaluations
from .c_g8_sampler_diagnostics import distribution_report

CONFIG = 'configs/c_g8_sampler_study_v1.json'
OUTPUT = 'artifacts/c_g8_sampler_study_v1'
BASE = 'artifacts/c_generator_g8_sampling_v1/validation/g8_memory/best_flow'
REAL = 'artifacts/c_generator_validation_v1'
EVAL = 'artifacts/c_generator_g8_validation_v1'
WEIGHTS_SHA = '6c9575cb9f93db53d1f802841d589be65e95aff5eaa4902154fb6e1fc4efd768'
ANCHORS = {
    BASE+'/manifest.json': 'e503216c306c7c0d48c64ee93c2a0b7f84a2a7fe35ffd72d6306827e4e64c10f',
    REAL+'/manifest.json': 'c05c58709c5ff42ba92734d41d3bdcf3aa4fc8bc884fbc137c88d87edec835be',
    EVAL+'/manifest.json': 'e50c674603313e2d8657d42c3f1cf224af4acdbdd3aec12cf21a9372ec6a1f79',
    EVAL+'/g8_memory/features.npz': '9280d82ee3373924615e95c7e4f7c410a56a9aa75463ecad2d6f4a219965a9c7',
}
CODE = (CONFIG, 'scripts/c_42_check_g8_sampler.py',
        'src/eeg_gaze/c_g8_sampler_study.py', 'src/eeg_gaze/c_g8_sampler_solver.py',
        'src/eeg_gaze/c_g8_sampler_diagnostics.py', 'src/eeg_gaze/c_generator_control.py')


def _safe(root, relative):
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()), f'Path escapes workspace: {relative}')
    return path


def _config(root):
    config = _read(root/CONFIG)
    expected = [("euler_100", "euler", 100, True), ("euler_200", "euler", 200, False),
                ("heun_100", "heun", 100, False), ("heun_200", "heun", 200, False)]
    _require(config['schema_version'] == 1 and config['variant'] == 'g8_memory'
             and config['epoch'] == 32 and config['panel_count'] == 500
             and config['batch_size'] == 4 and config['precision'] == 'float32'
             and config['noise_seed'] == 20261111, 'Fixed study protocol changed')
    _require([(a['id'], a['method'], a['steps'], a['reuse_historical']) for a in config['arms']]
             == expected, 'Study arms changed; define a separately versioned experiment')
    _require((config['work_seconds'], config['rest_seconds']) == (3600, 600)
             and config['cpu_threads'] == 4 and config['feature_batch_size'] == 32,
             'Study resource policy changed')
    return config


def _verify(root, files):
    for relative, digest in files.items():
        _require(_sha(_safe(root, relative)) == digest, f'Frozen input changed: {relative}')


def _read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key].copy() for key in (stored.files if keys is None else keys)}


def preflight(root):
    """Read-only: hash certificates/caches, validate metadata and query GPU identity."""
    from .c_generator_g7_sampling import _load_conditions
    from .c_generator_g8_sampling import _verify_completed
    from .c_generator_pilot import _runtime_identity
    root = Path(root).resolve()
    config = _config(root)
    consumed = {}

    def bind(relative, expected=None):
        digest = _sha(_safe(root, relative))
        _require(expected is None or digest == expected, f'Historical input changed: {relative}')
        _require(relative not in consumed or consumed[relative] == digest, 'Conflicting input binding')
        consumed[relative] = digest

    for relative, digest in ANCHORS.items():
        bind(relative, digest)
    parent = _read(root/BASE/'manifest.json')
    original = _read(root/REAL/'manifest.json')
    evaluation = _read(root/EVAL/'manifest.json')
    for manifest in (parent, original, evaluation):
        _require(_signature(manifest['contract']) == manifest['signature'], 'Historical signature differs')
    source = parent['contract']
    trained = source['training_contract']
    _require(source['variant'] == 'g8_memory' and source['epoch'] == 32
             and source['checkpoint_sha256'] == WEIGHTS_SHA
             and source['count'] == 500 and source['batch_size'] == 4
             and source['sampling_steps'] == 100 and source['precision'] == 'float32'
             and source['initial_seed'] == config['noise_seed'] and source['mode'] == 'validation'
             and not source['signal_clipping'] and not source['real_statistics_used_as_condition'],
             'Historical sampler is not the fixed baseline')
    historical_real = {p: digest for p, digest in evaluation['contract']['consumed_sha256'].items()
                       if p.startswith(REAL+'/')}
    maps = [source['consumed_sha256'], source['code_sha256'], trained['code_sha256'],
            trained['data_binding_sha256'], evaluation['contract']['code_sha256'], historical_real]
    for mapping in maps:
        for relative, digest in mapping.items():
            bind(relative, digest)
    bind(source['checkpoint'], WEIGHTS_SHA)
    baseline = _verify_completed(root/BASE, parent['signature'])
    _require(baseline is not None and baseline['bank']['samples'] == 500
             and baseline['bank']['units'] == 'original_archive_eeg_units', 'Baseline incomplete')
    bind(BASE+'/summary.json')
    for relative, digest in baseline['artifact_sha256'].items():
        bind(BASE+'/'+relative, digest)
    for name in ('real_features', 'real_reference_features', 'real_panel', 'real_reference_panel'):
        meta = _read(root/REAL/f'{name}.json')
        _require(meta['identity'] == dict(signature=original['signature'], role=name), 'Real cache identity differs')
        bind(REAL+f'/{name}.json')
        bind(REAL+f'/{name}.npz', meta['sha256'])
    summary = _read(root/EVAL/'summary.json')
    _require(summary['status'] == 'completed' and summary['signature'] == evaluation['signature'],
             'Baseline metrics certificate incomplete')
    bind(EVAL+'/summary.json')
    for name in ('features.json', 'features.npz', 'report.json'):
        relative = 'g8_memory/'+name
        bind(EVAL+'/'+relative, summary['artifact_sha256'][relative])
    meta = _read(root/EVAL/'g8_memory/features.json')
    _require(meta['identity'] == dict(signature=evaluation['signature'], role='g8_memory/features',
                                     bank_sha256=baseline['bank']['eeg_sha256'])
             and meta['sha256'] == consumed[EVAL+'/g8_memory/features.npz'], 'Fake feature cache differs')
    report = _read(root/EVAL/'g8_memory/report.json')
    _require(report['identity'] == dict(signature=evaluation['signature'], role='g8_memory/report',
                                       bank_sha256=baseline['bank']['eeg_sha256'])
             and _signature(report['report']) == report['report_sha256'], 'Baseline metric cache differs')
    conditions, normalization = _load_conditions(root, source)
    cached = _read_npz(root/BASE/'conditions.npz')
    _require(all(np.array_equal(cached[k], v) for k, v in conditions.items()), 'Baseline conditions differ')
    panel = original['contract']['panel']
    reference_panel = _read_npz(root/REAL/'real_reference_panel.npz', ('subject_index', 'source_index'))
    _require(conditions['source_index'].tolist() == panel['source_indices']
             and conditions['subject_index'].tolist() == panel['subject_indices']
             and reference_panel['source_index'].tolist() == panel['reference_source_indices']
             and np.array_equal(reference_panel['subject_index'], conditions['subject_index'])
             and not np.intersect1d(reference_panel['source_index'], conditions['source_index']).size,
             'Panel/reference ordering or independence differs')
    for key in ('normalization_sha256', 'split_input_sha256'):
        _require(trained[key] == original['contract'][key], 'Real/estimated preprocessing differs')
    runtime = _runtime_identity('cuda')
    _require(runtime == trained['runtime'], 'Runtime differs from fixed historical baseline')
    output = _safe(root, OUTPUT)
    _require(not output.is_symlink(), 'Unsafe output directory')
    required_bytes = 1024**3 + sum(500*128*500*4 for arm in config['arms']
        if not arm['reuse_historical'] and not (output/arm['id']/'bank/eeg.npy').exists())
    _require(shutil.disk_usage(root).free >= required_bytes, 'Insufficient disk space')
    contract = dict(schema_version=1, config=config, source_sampling_contract=source,
        source_sampling_signature=parent['signature'], panel=panel,
        metric_config=original['contract']['config'], normalization_sha256=trained['normalization_sha256'],
        consumed_sha256=consumed, code_sha256={p: _sha(root/p) for p in CODE}, runtime=runtime,
        baseline_seconds=baseline['bank']['generation_seconds'], training_steps=0, test_accessed=False,
        predictor_evaluation=False, automatic_winner_selection=False, scope='inner_validation_development_500')
    return contract


def estimate(contract):
    config = contract['config']
    multiplier = sum(function_evaluations(a['method'], a['steps']) / 100
                     for a in config['arms'] if not a['reuse_historical'])
    nominal = contract['baseline_seconds'] * multiplier
    active = [nominal*1.08+180, nominal*1.30+480]
    elapsed = [seconds + 600*max(0, math.ceil(seconds/3600)-1) for seconds in active]
    return dict(baseline_500_seconds=contract['baseline_seconds'], new_samples=1500,
                nominal_generation_minutes=nominal/60, elapsed_minutes_range=[x/60 for x in elapsed],
                assumption='Same GPU/runtime; NFE scaling; 8-30% margin, 3-8 min diagnostics, hourly 10 min rest')


def audit_noise_commits(directory, initial, *, batch_size, identity, require_complete=False):
    """Verify each reusable chunk's EEG AND original common-noise slice."""
    directory = Path(directory)
    starts = range(0, len(initial), batch_size)
    expected = {f'{s:08d}.json' for s in starts}
    existing = {p.name for p in (directory/'commits').glob('*.json')}
    _require(existing <= expected and (not require_complete or existing == expected), 'Unexpected/missing commits')
    if not existing:
        return
    eeg = np.load(directory/'eeg.npy', mmap_mode='r', allow_pickle=False)
    try:
        _require(eeg.shape == initial.shape and eeg.dtype == np.float32, 'Commit bank layout differs')
        for start in starts:
            path = directory/'commits'/f'{start:08d}.json'
            if not path.exists():
                continue
            end = min(start+batch_size, len(initial))
            record = _read(path)
            _require(record['identity'] == identity and record['start'] == start and record['end'] == end
                     and record['initial_noise_sha256'] == _array_sha(initial[start:end])
                     and record['eeg_sha256'] == _array_sha(eeg[start:end]), 'Committed EEG/noise identity changed')
    finally:
        eeg._mmap.close()


def paired_bank_difference(first, second, normalization):
    """Numerical trajectory difference in training-normalized EEG units, not mm."""
    left = np.load(first, mmap_mode='r', allow_pickle=False)
    right = np.load(second, mmap_mode='r', allow_pickle=False)
    scale = np.asarray(normalization['eeg_std'], dtype=np.float64)[None, :, None]
    try:
        _require(left.shape == right.shape == (500, 128, 500), 'Paired bank shapes differ')
        errors = []
        for start in range(0, 500, 16):
            difference = (left[start:start+16].astype(np.float64)-right[start:start+16])/scale
            errors.extend(np.mean(difference**2, axis=(1, 2)).tolist())
        return dict(normalized_waveform_rmse=float(np.sqrt(np.mean(errors))),
                    per_window_normalized_rmse=np.sqrt(errors).tolist(),
                    interpretation='Numerical paired trajectory difference only; neither gaze error nor reference truth')
    finally:
        left._mmap.close()
        right._mmap.close()


def _write_csv(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(path, stream.getvalue(), encoding='utf-8-sig')


def _tables(output, reports):
    from .c_generator_g5_validation import _metric_values
    rows, subjects, bands, subject_bands = [], [], [], []
    for report in reports:
        name, d = report['id'], report['dispersion']
        rows.append(dict(id=name, method=report['method'], steps=report['steps'],
            nfe=report['nfe'], reused=report['reused'], generation_seconds=report['generation_seconds'],
            **_metric_values(report['metrics'], report['gaze_moments']),
            macro_median_subject_variance_ratio=d['macro_subject']['median_variance_ratio'],
            macro_mean_subject_variance_ratio=d['macro_subject']['mean_variance_ratio'],
            real_reference_variance_ratio=d['real_real_reference']['pooled']['ratio']))
        for sid, row in d['per_subject'].items():
            subjects.append(dict(arm=name, subject_id=sid, **row['variance']))
            for band, cell in row['per_band'].items():
                subject_bands.append(dict(arm=name, subject_id=sid, band=band, **cell['variance']))
        for band, cell in d['per_band'].items():
            bands.append(dict(arm=name, band=band, **cell['variance']))
    for filename, values in [('comparison', rows), ('per_subject', subjects), ('per_band', bands),
                              ('per_subject_band', subject_bands)]:
        _write_csv(output/f'{filename}.csv', values)
    atomic_json(output/'comparison.json', dict(rows=rows, automatic_winner_selection=False,
        panel='500 inner-validation windows; same conditions and initial noise across four solvers',
        coordinate_error_evaluated=False, predictor_utility_evaluated=False))


def _completed(output, signature):
    if not (output/'summary.json').exists():
        return None
    saved = _read(output/'summary.json')
    _require(saved['status'] == 'completed' and saved['signature'] == signature, 'Completed study differs')
    for relative, digest in saved['artifact_sha256'].items():
        _require(_sha(_safe(output, relative)) == digest, f'Completed artifact changed: {relative}')
    return saved


def run(root):
    import torch
    from threadpoolctl import threadpool_limits
    from .c_generator_g7_sampling import _load_conditions
    from .c_generator_g8_sampling import _load_models
    from .c_generator_g6_training import _runtime_settings
    from .c_generator_g6_validation import extract_bank_features
    from .c_generator_g5_validation import gaze_moment_diagnostics
    from .c_generator_validation_metrics import compare_features
    root = Path(root).resolve()
    print('Verifying fixed G8 memory checkpoint and existing validation caches.', flush=True)
    contract = preflight(root)
    signature, config = _signature(contract), contract['config']
    output, source = _safe(root, OUTPUT), contract['source_sampling_contract']
    print('Estimated full queue:', estimate(contract), flush=True)
    with _queue_lock(output):
        expected = dict(signature=signature, contract=contract)
        manifest = output/'manifest.json'
        if manifest.exists():
            _require(_read(manifest) == expected, 'Study code/protocol changed; preserve prior output')
        else:
            _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound existing study output')
            atomic_json(manifest, expected)
        for relative, digest in contract['code_sha256'].items():
            snapshot = output/'source_snapshot'/relative
            if snapshot.exists():
                _require(_sha(snapshot) == digest, 'Study source snapshot changed')
            else:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root/relative, snapshot)
        initial = torch.randn((500, 128, 500), dtype=torch.float32,
                              generator=torch.Generator('cpu').manual_seed(config['noise_seed'])).numpy()
        _require(_array_sha(initial) == source['expected_noise_sha256'], 'Historical initial noise differs')
        historical_identity = _read(root/BASE/'bank/result.json')['identity']
        audit_noise_commits(root/BASE/'bank', initial, batch_size=4, identity=historical_identity, require_complete=True)
        for arm in config['arms'][1:]:
            audit_noise_commits(output/arm['id']/'bank', initial, batch_size=4,
                               identity=dict(signature=signature, arm=arm['id']))
        done = _completed(output, signature)
        if done is not None:
            print('Study already complete and verified; no generation.', flush=True)
            return done
        conditions, normalization = _load_conditions(root, source)
        _runtime_settings(source['training_contract']['config'])
        cooling = CoolingBudget(output/'cooling.json', config['work_seconds'], config['rest_seconds'])
        real = _read_npz(root/REAL/'real_features.npz')
        reference = _read_npz(root/REAL/'real_reference_features.npz')
        model, reports, paths = None, [], {}
        current_arm = None
        try:
            with threadpool_limits(limits=config['cpu_threads']):
                for arm in config['arms']:
                    current_arm = name = arm['id']
                    destination = output/name
                    identity = dict(signature=signature, arm=name)
                    if arm['reuse_historical']:
                        bank = _read(root/BASE/'bank/result.json')
                        path = root/BASE/'bank/eeg.npy'
                    else:
                        if model is None and not (destination/'bank/result.json').exists():
                            model, prior = _load_models(root, source, len(contract['panel']['subject_to_index']))
                            _require(prior is None, 'Unexpected statistics conditioning')

                        def make_batch(start, end):
                            _require(model is not None, 'Incomplete bank needs model; restart after inspecting output')
                            noise = torch.from_numpy(initial[start:end].copy()).to('cuda')
                            gaze = torch.as_tensor(conditions['xy_normalized'][start:end], device='cuda', dtype=torch.float32)
                            subjects = torch.as_tensor(conditions['subject_index'][start:end], device='cuda', dtype=torch.long)
                            torch.cuda.synchronize()
                            began = time.perf_counter()
                            normalized = sample_flow(model, noise, gaze, subjects, method=arm['method'], steps=arm['steps'])
                            torch.cuda.synchronize()
                            duration = time.perf_counter()-began
                            values = original_units(normalized.cpu().numpy(), normalization)
                            return values, duration, _array_sha(initial[start:end])

                        def progress(end, cached, new_rows, new_seconds):
                            atomic_json(output/'progress.json', dict(status='running', arm=name, samples=end,
                                completed_arms=[r['id'] for r in reports], updated_at_utc=_utc(), signature=signature))
                            if end % 20 == 0 or end == 500:
                                eta = (500-end)*new_seconds/new_rows/60 if new_rows else None
                                print(f'{name}: {end}/500; cached={cached}; generation ETA min={eta}', flush=True)

                        print(f'{name}: fixed-weight FP32 generation, {function_evaluations(arm["method"],arm["steps"])} NFE/sample.', flush=True)
                        bank = write_bank(destination/'bank', identity=identity, count=500, batch_size=4,
                                          make_batch=make_batch, progress=progress, before_batch=cooling.check)
                        path = destination/'bank/eeg.npy'
                    paths[name] = path
                    cache_identity = dict(**identity, bank_sha256=bank['eeg_sha256'])
                    print(f'{name}: cached-feature signal and dispersion diagnostics.', flush=True)
                    cooling.check()
                    features = (_read_npz(root/EVAL/'g8_memory/features.npz') if arm['reuse_historical'] else
                        _cached_npz(destination, 'features', cache_identity,
                            lambda: extract_bank_features(path, batch_size=config['feature_batch_size'])))

                    def calculate():
                        xy, subjects = conditions['xy_normalized'], conditions['subject_index']
                        if arm['reuse_historical']:
                            old = _read(root/EVAL/'g8_memory/report.json')['report']
                            metrics, moments = old['metrics'], old['gaze_moments']
                        else:
                            metric_config = contract['metric_config']
                            metrics = compare_features(real, features, xy, subjects,
                                permutations=metric_config['permutations'], bootstrap=metric_config['bootstrap'],
                                seed=metric_config['statistics_seed'],
                                bootstrap_groups=np.asarray(contract['panel']['bootstrap_component_ids']))
                            moments = gaze_moment_diagnostics(real, features, xy, subjects)
                        dispersion = distribution_report(real, features, subjects, contract['panel']['subject_to_index'],
                                                         reference_features=reference)
                        _require(np.isclose(dispersion['pooled']['ratio'],
                            metrics['diversity']['within_subject_standardized_log_band_variance_ratio'], rtol=1e-6),
                            'Dispersion diagnostic differs from frozen metric')
                        return dict(id=name, method=arm['method'], steps=arm['steps'],
                            nfe=function_evaluations(arm['method'],arm['steps']), reused=arm['reuse_historical'],
                            generation_seconds=bank['generation_seconds'], bank_sha256=bank['eeg_sha256'],
                            metrics=metrics, gaze_moments=moments, dispersion=dispersion)

                    reports.append(_cached_report(destination, 'report', cache_identity, calculate))
                    _tables(output, reports)
                    del features
            del model
            paired = {}
            for a, b in (('euler_100', 'euler_200'), ('euler_200', 'heun_100'),
                         ('heun_100', 'heun_200'), ('euler_200', 'heun_200')):
                paired[a+'__'+b] = paired_bank_difference(paths[a], paths[b], normalization)
            atomic_json(output/'paired_numerical_differences.json', paired)
            _verify(root, {**contract['consumed_sha256'], **contract['code_sha256']})
            for arm in config['arms'][1:]:
                audit_noise_commits(output/arm['id']/'bank', initial, batch_size=4,
                    identity=dict(signature=signature, arm=arm['id']), require_complete=True)
            cooling.finish()
            files = [p for p in output.rglob('*') if p.is_file()
                     and p.name not in ('summary.json', 'queue.lock', 'progress.json', 'cooling.json', 'manifest.json')]
            result = dict(status='completed', signature=signature, generated_samples=1500,
                reused_samples=500, panel_count=500, subject_count=20, optimizer_updates=0, test_accessed=False,
                predictor_evaluation=False, automatic_winner_selection=False, completed_at_utc=_utc(),
                report_paths=[a['id']+'/report.json' for a in config['arms']],
                artifact_sha256={p.relative_to(output).as_posix(): _sha(p) for p in files})
            atomic_json(output/'progress.json', dict(status='completed', signature=signature, updated_at_utc=_utc()))
            atomic_json(output/'summary.json', result)
            print(f'Completed. Read {output / "comparison.csv"}', flush=True)
            return result
        except BaseException as exc:
            cooling.flush()
            atomic_json(output/'progress.json', dict(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                signature=signature, arm=current_arm, error_type=type(exc).__name__, error=str(exc),
                updated_at_utc=_utc(), resume='Rerun the identical command; committed batches will be verified and reused.'))
            raise
