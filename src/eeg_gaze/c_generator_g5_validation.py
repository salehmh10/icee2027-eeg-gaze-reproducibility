"""Inference-only G5 checkpoint selection panels, reusing frozen C references.

Six fixed checkpoints use the same500 known-person validation conditions and
initial noise. Each is sampled with100 explicit Euler evaluations in FP32.
No optimizer, raw archive access, test access or fitted evaluator is needed.
Partial generation resumes at four-row boundaries. Former artifacts/sources
are read-only. Checkpoint/solver selection remains development, not final test.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import atomic_json
from .c_generator_training import _queue_lock, _read, _require, _sha, _signature, _utc
from .c_generator_validation import _cached_npz, _cached_report, _extract_batches
from .c_generator_sampler_check import _load_npz, paired_spectral_change
from .c_generator_full_sampling import assemble_batches

CONFIG = 'configs/c_generator_g5_validation_v1.json'
OUTPUT = 'artifacts/c_generator_g5_validation_v1'
TRAINING = 'artifacts/c_generator_g5_training_v1'
PREVIOUS = 'artifacts/c_generator_validation_v1'
G4 = 'artifacts/c_generator_g4_validation_v1'
SHORT = 'artifacts/c_generator_sampler_check_v1'
CODE = (CONFIG, 'scripts/c_16_validate_g5.py', 'src/eeg_gaze/c_generator_g5_validation.py')
APPROVED = [('g5_base', 40, 'milestone_epoch_040.pt'), ('g5_base', 82, 'best_flow.pt'),
            ('g5_base', 92, 'terminal.pt'), ('g5_response', 40, 'milestone_epoch_040.pt'),
            ('g5_response', 60, 'milestone_epoch_060.pt'), ('g5_response', 74, 'best_flow.pt')]
BASELINE_ID = 'g4_epoch_037_ddim_250'


def _config(root):
    config = _read(root / CONFIG)
    expected = dict(schema_version=1, panel_count=500, sampling_steps=100, batch_size=4,
        precision='float32', sampler='flow_explicit_euler_noise_to_data_no_clipping',
        initial_seed=20261111, paired_bootstrap=1999, paired_seed=20261117, training_steps=0, rest_seconds=0)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k, v in expected.items()),
             'Expected six500-case FP32 Euler100 panels, no training/rests')
    _require(config['candidates'] == [dict(model=m, epoch=e, file=f) for m, e, f in APPROVED],
             'G5 candidates differ from the fixed monitoring-based shortlist')
    _require(set(config) == set(expected) | {'candidates', 'candidate_rationale', 'sampling_rationale', 'purpose'},
             'Unknown G5 validation configuration')
    return config


def _bind(root, consumed, relative, expected=None):
    path = root / relative
    _require(path.resolve().is_relative_to(root), 'Bound path escaped project')
    digest = _sha(path)
    _require(expected is None or digest == expected, f'Frozen input changed: {relative}')
    consumed[relative] = digest
    return digest


def _reference_descriptors(root):
    previous = _read(root / PREVIOUS / 'summary.json')
    short = _read(root / SHORT / 'summary.json')
    fourth = _read(root / G4 / 'summary.json')
    rows = []
    for model, epoch in [('g1', 100), ('g2', 99)]:
        old_id = f'{model}_epoch_{epoch:03d}'
        report = next(c for c in previous['candidates'] if c['id'] == old_id)
        rows.append(dict(id=old_id + '_ddim_100', model=model, epoch=epoch, sampler='DDIM', steps=100,
            features_path=f'{PREVIOUS}/{old_id}/features.npz', report=report))
    rows.append(dict(id='g3_epoch_060_ddim_250', model='g3', epoch=60, sampler='DDIM', steps=250,
        features_path=f'{SHORT}/features_250.npz', report=short['comparison']))
    rows.append(dict(id=BASELINE_ID, model='g4', epoch=37, sampler='DDIM', steps=250,
        features_path=f'{G4}/{BASELINE_ID}/features.npz',
        report=next(c for c in fourth['candidates'] if c['id'] == BASELINE_ID)))
    return rows


def preflight(root):
    """Verify frozen metadata/checkpoint/cache bytes, without EEG decoding/CUDA."""
    from .c_generator_g4_validation import preflight as prior_preflight
    root = Path(root).resolve()
    config = _config(root)
    prior = prior_preflight(root)
    prior_signature = _signature(prior)
    prior_manifest = _read(root / G4 / 'manifest.json')
    prior_summary = _read(root / G4 / 'summary.json')
    _require(prior_manifest['contract'] == prior and prior_manifest['signature'] == prior_signature and
             prior_summary['signature'] == prior_signature and prior_summary['status'] == 'completed',
             'Completed G4 validation does not match its frozen protocol')
    consumed = dict(prior['consumed_sha256'])
    for path, digest in prior_summary['artifact_sha256'].items():
        _bind(root, consumed, f'{G4}/{path}', digest)
    for name in ('manifest.json', 'summary.json'):
        _bind(root, consumed, f'{G4}/{name}')
    for relative, digest in prior['code_sha256'].items():
        _require(_sha(root / G4 / 'source_snapshot' / relative) == digest, 'G4 validation snapshot changed')
    parent = prior['parent_contract']
    manifest = _read(root / TRAINING / 'manifest.json')
    training, signature = manifest['contract'], manifest['signature']
    summary = _read(root / TRAINING / 'summary.json')
    _require(_signature(training) == signature and summary['signature'] == signature and
             summary['status'] == 'completed', 'Both G5 training runs must be complete')
    _require(training['parent_training_signature'] == prior['training_signature'] and
             training['split_input_sha256'] == parent['split_input_sha256'] and
             training['source_archive_sha256'] == parent['source_archive_sha256'] and
             training['normalization_sha256'] == parent['normalization_sha256'],
             'G5 and previous generators use different data/normalization')
    _require(training['runtime'] == prior['runtime'], 'Runtime differs from earlier references')
    for relative, digest in training['code_sha256'].items():
        _require(_sha(root / relative) == digest and
                 _sha(root / TRAINING / 'source_snapshot' / relative) == digest,
                 f'Frozen G5 training source changed: {relative}')
    for relative, digest in training['data_binding_sha256'].items():
        _bind(root, consumed, relative, digest)
    results = {name: _read(root / TRAINING / name / 'result.json') for name in ('g5_base', 'g5_response')}
    _require(summary['models'] == list(results.values()), 'G5 summary/results disagree')
    for name, result in results.items():
        _require(result['status'] == 'completed' and result['signature'] == signature and result['variant'] == name,
                 'Incomplete or mismatched G5 result')
        for path, digest in result['artifact_sha256'].items():
            _bind(root, consumed, f'{TRAINING}/{name}/{path}', digest)
        _bind(root, consumed, f'{TRAINING}/{name}/result.json')
    _require(results['g5_base']['initial_weights_sha256'] == results['g5_response']['initial_weights_sha256'],
             'G5 paired initializations differ')
    _require((results['g5_base']['completed_epochs'], results['g5_base']['best_flow_epoch'],
              results['g5_response']['completed_epochs'], results['g5_response']['best_flow_epoch']) == (92, 82, 84, 74),
             'Shortlist no longer matches the completed training')
    reference = _read(root / TRAINING / 'response_reference.json')
    _require(reference['signature'] == signature and all(r['reference_sha256'] == reference['sha256'] for r in results.values()),
             'Response-reference provenance differs')
    _bind(root, consumed, f'{TRAINING}/response_reference.npz', reference['sha256'])
    for name in ('manifest.json', 'summary.json', 'response_reference.json'):
        _bind(root, consumed, f'{TRAINING}/{name}')
    candidates = []
    for item in config['candidates']:
        result = results[item['model']]
        digest = result['artifact_sha256'][item['file']]
        candidates.append(dict(item, path=f'{TRAINING}/{item["model"]}/{item["file"]}', sha256=digest,
                              id=f'{item["model"]}_epoch_{item["epoch"]:03d}_euler_100',
                              reference_sha256=result['reference_sha256']))
    references = _reference_descriptors(root)
    previous_summary = _read(root / PREVIOUS / 'summary.json')
    previous_signature = prior['parent_signature']
    for row in references[:2]:
        old_id = row['report']['id']
        for name in ('features.npz', 'features.json', 'report.json'):
            relative = f'{old_id}/{name}'
            _bind(root, consumed, f'{PREVIOUS}/{relative}', previous_summary['artifact_sha256'][relative])
        meta = _read(root / PREVIOUS / old_id / 'features.json')
        rep = _read(root / PREVIOUS / old_id / 'report.json')
        _require(meta['identity'] == dict(signature=previous_signature, role=old_id + '/features') and
                 meta['sha256'] == consumed[row['features_path']] and
                 rep['identity'] == dict(signature=previous_signature, role=old_id + '/report') and
                 rep['report_sha256'] == _signature(rep['report']) and rep['report'] == row['report'],
                 'Historical reference cache/report mismatch')
    dependencies = {**prior['dependency_code_sha256'], **prior['code_sha256'], **training['code_sha256']}
    return dict(schema_version=1, config=config, candidates=candidates, references=references,
        training_signature=signature, training_contract=training, parent_contract=parent,
        runtime=prior['runtime'], prior_validation_signature=prior_signature,
        initial_noise_sha256=prior['initial_noise_sha256'],
        consumed_sha256=consumed, dependency_code_sha256=dependencies, code_sha256={p: _sha(root / p) for p in CODE},
        scientific_scope='Known-person inner-validation development; shared conditions, no test or downstream training',
        automatic_winner_selection=False)


def sample_flow_batch(model, *, initial, gaze, subjects, device, sampling_steps=100, progress=None):
    import torch
    from .c_generator_g5_model import flow_sample
    initial, gaze, subjects = np.asarray(initial), np.asarray(gaze), np.asarray(subjects)
    _require(initial.ndim == 3 and initial.dtype == np.float32 and min(initial.shape) > 0 and
             np.isfinite(initial).all(), 'Expected finite FP32 initial noise')
    _require(gaze.shape == (len(initial), 2) and gaze.dtype.kind == 'f' and np.isfinite(gaze).all() and
             subjects.shape == (len(initial),) and subjects.dtype.kind in 'iu' and np.all(subjects >= 0) and
             np.all(subjects <= np.iinfo(np.int64).max), 'Invalid conditions')
    if hasattr(model, 'num_subjects'):
        _require(np.all(subjects < model.num_subjects), 'Subject outside trained mapping')
    _require(type(sampling_steps) is int and sampling_steps > 0, 'Positive integer Euler evaluation count required')
    return flow_sample(model, torch.as_tensor(initial, device=device, dtype=torch.float32),
        torch.as_tensor(gaze, device=device, dtype=torch.float32),
        torch.as_tensor(subjects.astype(np.int64, copy=False), device=device),
        steps=sampling_steps, boundary=progress).cpu().numpy().copy()


def _load_model(root, candidate, contract):
    import torch
    from .c_generator_g5_model import build_g5
    from .c_generator_pilot import _geometry
    _require(_sha(root / candidate['path']) == candidate['sha256'], 'G5 checkpoint changed')
    saved = torch.load(root / candidate['path'], map_location='cpu', weights_only=True)
    trained = contract['training_contract']
    _require(saved['signature'] == contract['training_signature'] and saved['epoch'] == candidate['epoch'] and
             saved['variant'] == candidate['model'] and saved['reference_sha256'] == candidate['reference_sha256'] and
             saved['architecture'] == trained['architecture'] and
             saved['objective'] == 'conditional_linear_path_flow_matching', 'G5 checkpoint binding differs')
    points, _ = _geometry(root, trained['geometry'])
    model = build_g5(len(contract['parent_contract']['panel']['subject_to_index']), trained['architecture'],
                     electrode_coordinates=torch.as_tensor(points))
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device='cuda', dtype=torch.float32)


def _generate_bank(root, destination, candidate, contract, panel, initial, signature):
    import torch
    model = None
    config = contract['config']
    total, size = config['panel_count'], config['batch_size']
    last_log, fresh_seconds, fresh_rows = time.monotonic(), 0., 0

    def make_batch(start, end, unused_seed):
        nonlocal model, last_log
        if model is None:
            model = _load_model(root, candidate, contract)
        torch.cuda.synchronize()
        began = time.monotonic()
        step = 0
        def tick():
            nonlocal step, last_log
            step += 1
            if time.monotonic() - last_log >= 30:
                print(f'{candidate["id"]}: rows{start}:{end}, Euler{step}/{config["sampling_steps"]}', flush=True)
                last_log = time.monotonic()
        eeg = sample_flow_batch(model, initial=initial[start:end], gaze=panel['xy'][start:end],
            subjects=panel['subject_index'][start:end], device='cuda', sampling_steps=config['sampling_steps'], progress=tick)
        torch.cuda.synchronize()
        return dict(eeg=eeg, generation_seconds=np.array(time.monotonic() - began))

    def progress(done, cached, seconds):
        nonlocal last_log, fresh_seconds, fresh_rows
        if not cached:
            fresh_seconds += seconds
            fresh_rows += min(size, total - ((done - 1) // size * size))
        remaining = (total - done) * fresh_seconds / fresh_rows / 60 if fresh_rows else None
        atomic_json(destination / 'progress.json', dict(signature=signature, candidate=candidate['id'],
            saved_samples=done, total_samples=total, estimated_remaining_minutes=remaining, updated_at_utc=_utc()))
        if done == total or time.monotonic() - last_log >= 20:
            text = f', remaining~{remaining:.1f}min' if remaining is not None else ', cached'
            print(f'{candidate["id"]}: {done}/{total} saved{text}', flush=True)
            last_log = time.monotonic()
    try:
        bank = assemble_batches(destination / 'batches', identity=dict(signature=signature, candidate=candidate['id'],
            method='flow_explicit_euler', steps=config['sampling_steps'], initial_noise_sha256=contract['initial_noise_sha256']),
            panel_count=total, batch_size=size, channels=128, time_samples=500, reverse_seed=0,
            make_batch=make_batch, progress=progress)
        bank.update(xy=panel['xy'].copy(), subject_index=panel['subject_index'].copy(), source_index=panel['source_index'].copy())
        return bank
    finally:
        del model
        torch.cuda.empty_cache()


def gaze_moment_diagnostics(real, compared, gaze, subjects, *, reference_gaze=None):
    """Supplement existing spectral association with signed means/amplitudes.

    Center within person, then correlate with continuous gaze. No predictor is
    fitted. Reference-real panels retain their own measured coordinates. This
    is an association diagnostic (including possible ocular signal), not gaze
    accuracy or an identified biological response to a gaze intervention.
    """
    from .c_generator_validation_metrics import _center_groups, _correlations
    gaze, subjects = np.asarray(gaze), np.asarray(subjects)
    other_gaze = gaze if reference_gaze is None else np.asarray(reference_gaze)
    _require(gaze.shape == other_gaze.shape == (len(subjects), 2) and
             np.isfinite(gaze).all() and np.isfinite(other_gaze).all(), 'Invalid gaze arrays')
    result = {}
    for feature in ('mean', 'std'):
        first, second = np.asarray(real[feature], dtype=np.float64), np.asarray(compared[feature], dtype=np.float64)
        _require(first.shape == second.shape and first.ndim == 2 and len(first) == len(subjects) and
                 np.isfinite(first).all() and np.isfinite(second).all(), 'Moment features do not align')
        r, valid = _correlations(_center_groups(first, subjects), _center_groups(gaze, subjects))
        f, _ = _correlations(_center_groups(second, subjects), _center_groups(other_gaze, subjects))
        result[feature] = dict(correlation_mae=float(np.abs(r[valid] - f[valid]).mean()) if valid.any() else None,
            real_mean_absolute_correlation=float(np.abs(r[valid]).mean()) if valid.any() else None,
            compared_mean_absolute_correlation=float(np.abs(f[valid]).mean()) if valid.any() else None,
            valid_feature_axis_pairs=int(valid.sum()))
    result['uses_compared_panels_own_measured_gaze'] = reference_gaze is not None
    result['interpretation'] = 'Within-person centered correlation, descriptive only; no predictor accuracy, causal claim or repeated-condition diversity.'
    return result


def _comparison_rows(real_reference, references, candidates):
    rows = [dict(id='real_vs_real', model='real', epoch=None, sampler=None, steps=None,
                 **_metric_values(real_reference['metrics'], real_reference['gaze_moments']))]
    for item in references + candidates:
        rows.append(dict(id=item['id'], model=item['model'], epoch=item['epoch'], sampler=item['sampler'], steps=item['steps'],
                         **_metric_values(item['metrics'], item['gaze_moments'])))
    return rows


def _metric_values(metrics, moments):
    amplitude = metrics['amplitude']['mean_absolute_relative_channel_std_error']
    identity = metrics['subject_fingerprint']['same_panel_strict_nearest_subject_fraction']
    return dict(psd_rmse_db=metrics['spectral']['mean_psd_log_rmse_db'],
        amplitude_error_percent=None if amplitude is None else amplitude * 100,
        channel_correlation_mae=metrics['channel_correlation']['off_diagonal_mean_absolute_error'],
        subject_feature_rmse=metrics['subject_fingerprint']['macro_standardized_rmse'],
        identity_nearest_percent=None if identity is None else identity * 100,
        bandpower_gaze_correlation_mae=metrics['gaze_association']['within_subject_feature_correlation_mae'],
        signed_mean_gaze_correlation_mae=moments['mean']['correlation_mae'],
        amplitude_gaze_correlation_mae=moments['std']['correlation_mae'],
        within_subject_variance_ratio=metrics['diversity']['within_subject_standardized_log_band_variance_ratio'])


def _verify_inputs(root, contract):
    for relative, digest in {**contract['consumed_sha256'], **contract['dependency_code_sha256'], **contract['code_sha256']}.items():
        _require(_sha(root / relative) == digest, f'Input changed during generation: {relative}')


def run(root):
    import torch
    from threadpoolctl import threadpool_limits
    from .c_generator_pilot import _runtime_identity
    from .c_generator_validation_metrics import compare_features, novelty_diagnostics
    root = Path(root).resolve()
    print('G5: verifying six checkpoints and previous validation references; no training.', flush=True)
    contract = preflight(root)
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe G5 validation output')
    with _queue_lock(output):
        signature = _signature(contract)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            saved = _read(manifest_path)
            _require(saved['signature'] == signature and saved['contract'] == contract, 'G5 validation protocol changed')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Output exists without manifest')
            atomic_json(manifest_path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        for relative in CODE:
            path = output / 'source_snapshot' / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, path)
            _require(_sha(path) == contract['code_sha256'][relative], 'G5 validation snapshot changed')
        summary_path = output / 'summary.json'
        if summary_path.exists():
            saved = _read(summary_path)
            _require(saved['status'] == 'completed' and saved['signature'] == signature, 'Completed summary differs')
            for name, digest in saved['artifact_sha256'].items():
                _require(_sha(output / name) == digest, f'Completed artifact changed: {name}')
            print('All six G5 panels are complete; no inference repeated.', flush=True)
            return saved
        _require(torch.cuda.is_available() and _runtime_identity('cuda') == contract['runtime'], 'CUDA/runtime differs')
        parent, config = contract['parent_contract'], contract['config']
        torch.set_num_threads(parent['config']['cpu_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        identity = lambda role: dict(signature=signature, role=role)
        began = time.monotonic()
        try:
            with threadpool_limits(limits=parent['config']['cpu_threads']):
                panel = _load_npz(root / PREVIOUS / 'real_panel.npz')
                _require(panel['source_index'].tolist() == parent['panel']['source_indices'] and
                         panel['subject_index'].tolist() == parent['panel']['subject_indices'] and
                         panel['xy'].shape == (500, 2) and np.isfinite(panel['xy']).all(), 'Frozen500-condition panel changed')
                initial = torch.randn((500, 128, 500), generator=torch.Generator('cpu').manual_seed(config['initial_seed'])).numpy()
                _require(hashlib.sha256(initial.tobytes()).hexdigest() == contract['initial_noise_sha256'], 'Common noise differs')
                normalization = _read(root / 'artifacts/c_generator_normalization_v1/normalization.json')
                real = _load_npz(root / PREVIOUS / 'real_features.npz')
                train = _load_npz(root / PREVIOUS / 'train_features.npz')
                other_real = _load_npz(root / PREVIOUS / 'real_reference_features.npz')
                other_panel = _load_npz(root / PREVIOUS / 'real_reference_panel.npz')
                components = np.asarray(parent['panel']['bootstrap_component_ids'])
                stats = dict(permutations=parent['config']['permutations'], bootstrap=parent['config']['bootstrap'],
                             seed=parent['config']['statistics_seed'], bootstrap_groups=components)
                real_reference = dict(metrics=_read(root / SHORT / 'summary.json')['real_vs_real'],
                    gaze_moments=gaze_moment_diagnostics(real, other_real, panel['xy'], panel['subject_index'],
                                                       reference_gaze=other_panel['xy']))
                del other_real, other_panel
                references, baseline_features = [], None
                for row in contract['references']:
                    features = _load_npz(root / row['features_path'])
                    references.append(dict(id=row['id'], model=row['model'], epoch=row['epoch'], sampler=row['sampler'],
                        steps=row['steps'], metrics=row['report']['metrics'], historical_result_reused=True,
                        gaze_moments=gaze_moment_diagnostics(real, features, panel['xy'], panel['subject_index'])))
                    if row['id'] == BASELINE_ID:
                        baseline_features = features
                _require(baseline_features is not None, 'G4 reference missing')
                candidates, contrasts = [], []
                base40 = None
                for number, candidate in enumerate(contract['candidates'], 1):
                    print(f'[{number}/6] {candidate["id"]}:500 samples,100 Euler evaluations, FP32.', flush=True)
                    destination = output / candidate['id']
                    bank = _cached_npz(destination, 'generated', identity(candidate['id'] + '/generated'),
                        lambda: _generate_bank(root, destination, candidate, contract, panel, initial, signature))
                    _require(bank['eeg'].shape == (500, 128, 500) and bank['eeg'].dtype == np.float32 and np.isfinite(bank['eeg']).all() and
                             all(np.array_equal(bank[k], panel[k]) for k in ('xy', 'subject_index', 'source_index')), 'Invalid generated panel')
                    features = _cached_npz(destination, 'features', identity(candidate['id'] + '/features'),
                        lambda: _extract_batches(bank['eeg'], normalization, parent['config']['feature_batch_size']))
                    def evaluate():
                        metrics = compare_features(real, features, panel['xy'], panel['subject_index'], **stats)
                        novelty = novelty_diagnostics(train, real, features, train_subjects=train['subjects'], subjects=panel['subject_index'],
                            train_stimulus=train['stimulus'], stimulus=np.asarray(parent['panel']['stimulus_indices']),
                            bootstrap=stats['bootstrap'], seed=stats['seed'] + 3, bootstrap_groups=components)
                        return dict(id=candidate['id'], model=candidate['model'], epoch=candidate['epoch'], sampler='Euler', steps=100,
                            checkpoint_sha256=candidate['sha256'], metrics=metrics, novelty=novelty,
                            gaze_moments=gaze_moment_diagnostics(real, features, panel['xy'], panel['subject_index']),
                            generation_seconds=float(bank['generation_seconds']))
                    report = _cached_report(destination, 'report', identity(candidate['id'] + '/report'), evaluate)
                    candidates.append(report)
                    def compare_to_baseline():
                        change = paired_spectral_change(real, baseline_features, features, panel['subject_index'], components,
                            bootstrap=config['paired_bootstrap'], seed=config['paired_seed'])
                        return dict(baseline_id=BASELINE_ID, comparison_id=candidate['id'], metrics=change,
                            direction='G5 minus G4; negative spectral change is better',
                            interpretation='Same conditions/noise, different architectures/objectives/solvers and evaluation counts; descriptive comparison')
                    contrasts.append(_cached_report(destination, 'versus_g4', identity(candidate['id'] + '/versus_g4'), compare_to_baseline))
                    if candidate['model'] == 'g5_base' and candidate['epoch'] == 40:
                        base40 = features
                    if candidate['model'] == 'g5_response' and candidate['epoch'] == 40:
                        def compare_common_epoch():
                            change = paired_spectral_change(real, base40, features, panel['subject_index'], components,
                                bootstrap=config['paired_bootstrap'], seed=config['paired_seed'])
                            return dict(base_id='g5_base_epoch_040_euler_100', response_id=candidate['id'], metrics=change,
                                controlled=['initial_weights', 'architecture', 'epoch40', 'training_rows_and_order', 'noise_stream', 'validation_conditions', 'solver'],
                                varied='relative response plus absolute/variance auxiliary package',
                                limitation='Single training seed; exploratory development comparison, not replicated superiority')
                        _cached_report(output, 'common_epoch40', identity('common_epoch40'), compare_common_epoch)
                    atomic_json(output / 'progress.json', dict(signature=signature, completed_candidates=number,
                        total_candidates=6, last_candidate=candidate['id'], updated_at_utc=_utc()))
                    print(f'[{number}/6] Evaluated: PSD={report["metrics"]["spectral"]["mean_psd_log_rmse_db"]:.4f}dB, '
                          f'amplitude error={100*report["metrics"]["amplitude"]["mean_absolute_relative_channel_std_error"]:.2f}%.', flush=True)
                    del bank, features
                rows = _comparison_rows(real_reference, references, candidates)
                atomic_json(output / 'comparison.json', dict(rows=rows, amplitude_and_identity_units='percent',
                    lower_is_better=['psd_rmse_db', 'amplitude_error_percent', 'channel_correlation_mae', 'subject_feature_rmse',
                                     'bandpower_gaze_correlation_mae', 'signed_mean_gaze_correlation_mae', 'amplitude_gaze_correlation_mae'],
                    identity_nearest_percent_is_not_gaze_accuracy=True, automatic_selection=False))
            _verify_inputs(root, contract)
            summary = dict(signature=signature, status='completed', candidates=candidates, references=references,
                real_vs_real=real_reference, contrasts=contrasts, panel=parent['panel'],
                common_epoch40=_read(output / 'common_epoch40.json')['report'],
                synthetic_sample_count=3000, training_steps=0, scheduled_rest_seconds=0,
                raw_source_archive_accessed=False, inner_test_accessed=False, outer_validation_accessed=False,
                outer_test_accessed=False, predictors_trained=False, automatic_winner_selection=False,
                current_invocation_after_preflight_seconds=time.monotonic() - began, completed_at_utc=_utc(),
                limitations=['Six checkpoints shortlisted using100-case monitoring; this500-case panel remains development.',
                    'G5 Euler100 differs from previous DDIM100/250;100 is a fixed resolution, not a validated optimum.',
                    'Same seed/conditions, one generated waveform per condition; no repeated-condition diversity certification.',
                    'Permutation/bootstrap diagnostics are exploratory without multiplicity correction; no downstream accuracy.',
                    'Generated EEG/XY caches are normalized. Feature caches use inverse EEG normalization exactly once.',
                    'source_index identifies the real condition/reference, not a waveform to reconstruct.',
                    'Epoch40 isolates the auxiliary package for this seed; selected best checkpoints also differ in training duration.'])
            summary['artifact_sha256'] = {p.relative_to(output).as_posix(): _sha(p) for p in sorted(output.rglob('*'))
                if p.is_file() and p.name not in ('queue.lock', 'manifest.json', 'summary.json', 'progress.json', 'failure.json')
                and not p.name.endswith('.tmp')}
            atomic_json(summary_path, summary)
            print(f'All six G5 validation panels completed: {summary_path}', flush=True)
            return summary
        except BaseException as exc:
            atomic_json(output / 'failure.json', dict(signature=signature, type=type(exc).__name__, message=str(exc),
                at_utc=_utc(), resume='Rerun the same command. Completed four-row batches and reports are reused.', automatic_retry=False))
            raise
