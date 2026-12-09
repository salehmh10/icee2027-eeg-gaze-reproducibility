"""Three G4 checkpoints, 500 shared conditions each, deterministic DDIM250.

Inference is only started by run(). All former experiment sources/results are
read-only. Existing real and G3 feature caches avoid any raw archive access.
New output is resumable at four-sample boundaries. No optimizer is constructed.
"""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_validation import _cached_npz, _cached_report, _extract_batches, _flat_numbers, _atomic_text
from .c_generator_sampler_check import preflight as short_preflight, _load_npz, paired_spectral_change
from .c_generator_full_sampling import assemble_batches

TRAINING = 'artifacts/c_generator_g4_training_v1'
PREVIOUS = 'artifacts/c_generator_validation_v1'
SHORT = 'artifacts/c_generator_sampler_check_v1'
OUTPUT = 'artifacts/c_generator_g4_validation_v1'
CONFIG = 'configs/c_generator_g4_validation_v1.json'
CODE = (CONFIG, 'scripts/c_08_validate_g4.py', 'src/eeg_gaze/c_generator_g4_validation.py')
APPROVED = [('g4', 30, 'milestone_epoch_030.pt'), ('g4', 37, 'best_denoising.pt'),
            ('g4', 40, 'milestone_epoch_040.pt')]
BASELINE_ID = 'g3_epoch_060_ddim_250'


def _config(root):
    config = _read(root / CONFIG)
    expected = dict(schema_version=1, panel_count=500, sampling_steps=250, batch_size=4,
                    precision='float32', sampler='ddim_velocity_eta0_no_clipping',
                    initial_seed=20261111, paired_bootstrap=1999, paired_seed=20261116,
                    training_steps=0, rest_seconds=0)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k, v in expected.items()),
             'Expected 500-case DDIM250 FP32, same noise, zero training and rests')
    expected_candidates = [dict(model=m, epoch=e, file=f) for m, e, f in APPROVED]
    _require(_signature(config['candidates']) == _signature(expected_candidates),
             'Expected exactly G4 epochs 30, 37 and 40')
    _require(set(config) == set(expected) | {'candidates', 'candidate_rationale', 'purpose'},
             'Unexpected or missing G4 validation fields')
    return config


def _bind_file(root, consumed, relative, expected=None):
    path = root / relative
    _require(path.resolve().is_relative_to(root), 'Bound file must remain in this project')
    digest = _sha(path)
    _require(expected is None or digest == expected, f'Frozen input changed: {relative}')
    consumed[relative] = digest
    return digest


def preflight(root):
    """Verify metadata/opaque checksums; no torch.load, EEG decoding or CUDA."""
    root = Path(root).resolve()
    config = _config(root)
    short = short_preflight(root)
    parent = short['parent_contract']
    short_manifest = _read(root / SHORT / 'manifest.json')
    summary = _read(root / SHORT / 'summary.json')
    short_signature = _signature(short)
    _require(short_manifest['contract'] == short and short_manifest['signature'] == short_signature
             and summary['status'] == 'completed' and summary['signature'] == short_signature,
             'Completed G3 DDIM250 reference is inconsistent')
    consumed = dict(short['consumed_sha256'])
    for relative, digest in summary['artifact_sha256'].items():
        _require((root / SHORT / relative).resolve().is_relative_to(root / SHORT), 'Unsafe reference path')
        _bind_file(root, consumed, f'{SHORT}/{relative}', digest)
    for name in ('manifest.json', 'summary.json'):
        _bind_file(root, consumed, f'{SHORT}/{name}')
    for relative, digest in short['code_sha256'].items():
        _require(_sha(root / SHORT / 'source_snapshot' / relative) == digest, 'G3 reference snapshot changed')
    features_meta = _read(root / SHORT / 'features_250.json')
    _require(features_meta['identity'] == dict(signature=short_signature, role='features_250')
             and features_meta['sha256'] == consumed[f'{SHORT}/features_250.npz'],
             'G3 reference feature cache identity changed')
    comparison = _read(root / SHORT / 'comparison_250.json')
    _require(comparison['identity'] == dict(signature=short_signature, role='comparison_250')
             and comparison['report_sha256'] == _signature(comparison['report'])
             and comparison['report'] == summary['comparison'], 'G3 reference report differs')
    _require(summary['sampling'] == dict(baseline_steps=100, comparison_steps=250, batch_size=4,
             common_initial_noise=True, method='ddim_velocity_eta0_no_clipping', panel_count=500,
             precision='float32', sampling_seed=20261111), 'Expected matching G3 DDIM250 reference')

    manifest = _read(root / TRAINING / 'manifest.json')
    training = manifest['contract']
    training_signature = _signature(training)
    completed = _read(root / TRAINING / 'summary.json')
    result = _read(root / TRAINING / 'g4/result.json')
    _require(manifest['signature'] == training_signature and completed['status'] == 'completed'
             and completed['signature'] == training_signature and completed['models'] == [result]
             and result['signature'] == training_signature and result['model'] == 'g4'
             and result['status'] == 'completed', 'G4 training is incomplete or inconsistent')
    _require(training['parent_training_signature'] == parent['training_signature']
             and training['split_input_sha256'] == parent['split_input_sha256']
             and training['source_archive_sha256'] == parent['source_archive_sha256']
             and training['normalization_sha256'] == parent['normalization_sha256'],
             'G4 and the reference use different data or normalization')
    _require(training['runtime'] == short['runtime'], 'G4 training and reference runtimes differ')
    pilot = _read(root / 'configs/c_generator_pilot_v1.json')
    _require(training['diffusion'] == pilot['diffusion'], 'Diffusion objectives differ')
    for relative, digest in training['code_sha256'].items():
        _require(_sha(root / relative) == digest
                 and _sha(root / TRAINING / 'source_snapshot' / relative) == digest,
                 f'Frozen G4 source changed: {relative}')
    for relative, digest in training['data_binding_sha256'].items():
        _bind_file(root, consumed, relative, digest)
    for relative in ('manifest.json', 'summary.json', 'g4/result.json'):
        _bind_file(root, consumed, f'{TRAINING}/{relative}')
    recorded = {**result['artifact_sha256'], **result['checkpoint_sha256']}
    for relative, digest in recorded.items():
        _require((root / TRAINING / 'g4' / relative).resolve().is_relative_to(root / TRAINING / 'g4'),
                 'Unsafe G4 training artifact path')
        _bind_file(root, consumed, f'{TRAINING}/g4/{relative}', digest)
    _require(result['best_denoising_epoch'] == 37 and result['completed_epochs'] >= 40,
             'G4 checkpoint selection no longer matches training')
    candidates = []
    for item in config['candidates']:
        relative = f'{TRAINING}/g4/{item["file"]}'
        _require(item['file'] in recorded, 'Candidate was not recorded by completed training')
        candidates.append(dict(item, path=relative, sha256=recorded[item['file']],
                               id=f'g4_epoch_{item["epoch"]:03d}_ddim_250'))
    dependencies = {**parent['code_sha256'], **short['code_sha256'], **training['code_sha256'],
                    'src/eeg_gaze/c_generator_full_sampling.py': _sha(root / 'src/eeg_gaze/c_generator_full_sampling.py')}
    return dict(schema_version=1, config=config, candidates=candidates, parent_contract=parent,
                parent_signature=short['parent_signature'], short_signature=short_signature,
                training_signature=training_signature, training_contract=training,
                runtime=short['runtime'], initial_noise_sha256=summary['baseline_replay']['full_initial_noise_sha256'],
                consumed_sha256=consumed, dependency_code_sha256=dependencies,
                code_sha256={p: _sha(root / p) for p in CODE},
                scientific_scope='Fixed known-person development panel; no test data or training',
                sample_units='Normalized EEG and normalized actual gaze; frozen normalization retained',
                batch_helper_reverse_seed_is_unused=True)


def sample_ddim_batch(model, *, alpha_bar, initial, gaze, subjects, device, sampling_steps=250, progress=None):
    """Same grid/transition as frozen sample_ddim, with caller-supplied noise."""
    import torch
    from .c_generator_quality import ddim_velocity_step
    initial, gaze, subjects = np.asarray(initial), np.asarray(gaze, dtype=np.float32), np.asarray(subjects)
    _require(initial.ndim == 3 and initial.dtype == np.float32 and min(initial.shape) > 0
             and np.isfinite(initial).all(), 'Invalid initial noise')
    _require(gaze.shape == (len(initial), 2) and np.isfinite(gaze).all()
             and subjects.shape == (len(initial),) and subjects.dtype.kind in 'iu'
             and np.all(subjects >= 0) and np.all(subjects <= np.iinfo(np.int64).max),
             'Invalid gaze or subjects')
    if hasattr(model, 'num_subjects'):
        _require(np.all(subjects < model.num_subjects), 'Subject outside trained identity mapping')
    schedule = torch.as_tensor(alpha_bar).detach().to(device='cpu', dtype=torch.float64)
    _require(schedule.ndim == 1 and type(sampling_steps) is int and 2 <= sampling_steps <= len(schedule)
             and torch.isfinite(schedule).all()
             and torch.all((schedule > 0) & (schedule < 1))
             and torch.all(schedule[1:] < schedule[:-1]), 'Invalid DDIM schedule')
    device = torch.device(device)
    schedule = schedule.to(device=device, dtype=torch.float32)
    _require(torch.all((schedule > 0) & (schedule < 1)) and torch.all(schedule[1:] < schedule[:-1]),
             'DDIM schedule is not representable in float32')
    steps = np.rint(np.linspace(len(schedule) - 1, 0, sampling_steps)).astype(np.int64)
    x = torch.as_tensor(initial, device=device, dtype=torch.float32).clone()
    g = torch.as_tensor(gaze, device=device, dtype=torch.float32)
    s = torch.as_tensor(subjects.astype(np.int64, copy=False), device=device, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            for index, timestep in enumerate(steps):
                t = torch.full((len(initial),), int(timestep), device=device, dtype=torch.long)
                velocity = model(x, t, g, s)
                _require(isinstance(velocity, torch.Tensor) and velocity.shape == x.shape
                         and velocity.device == x.device and velocity.is_floating_point()
                         and torch.isfinite(velocity).all(), 'Invalid velocity output')
                previous = schedule[int(steps[index+1])] if index+1 < len(steps) else schedule.new_tensor(1.0)
                x = ddim_velocity_step(x, velocity.float(), schedule[int(timestep)], previous)
                if progress is not None:
                    progress()
            _require(torch.isfinite(x).all(), 'Generated EEG is nonfinite')
            return x.cpu().numpy().copy()
    finally:
        model.train(was_training)


def _load_model(root, candidate, contract):
    import torch
    from .c_generator_g4_model import build_g4
    from .c_generator_pilot import _geometry
    trained = contract['training_contract']
    points, _ = _geometry(root, trained['geometry'])
    _require(_sha(root / candidate['path']) == candidate['sha256'], 'G4 checkpoint changed')
    saved = torch.load(root / candidate['path'], map_location='cpu', weights_only=True)
    _require(saved['signature'] == contract['training_signature'] and saved['epoch'] == candidate['epoch'],
             'G4 checkpoint signature/epoch mismatch')
    model = build_g4(len(contract['parent_contract']['panel']['subject_to_index']),
                     trained['architectures']['g4'], electrode_coordinates=torch.as_tensor(points))
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device='cuda', dtype=torch.float32)


def _generate_bank(root, destination, candidate, contract, panel, initial, signature):
    import torch
    from .c_generator_pilot import cosine_alpha_bar
    model = schedule = None
    last_log, fresh_seconds, fresh_rows = time.monotonic(), 0.0, 0

    def make_batch(start, end, unused_seed):
        nonlocal model, schedule, last_log
        if model is None:
            model = _load_model(root, candidate, contract)
            schedule = cosine_alpha_bar('cuda')
        torch.cuda.synchronize()
        began = time.monotonic()
        step = 0
        def tick():
            nonlocal step, last_log
            step += 1
            if time.monotonic() - last_log >= 30:
                print(f'{candidate["id"]}: rows {start}:{end}, DDIM step {step}/250', flush=True)
                last_log = time.monotonic()
        eeg = sample_ddim_batch(model, alpha_bar=schedule, initial=initial[start:end],
                               gaze=panel['xy'][start:end], subjects=panel['subject_index'][start:end],
                               device='cuda', sampling_steps=250, progress=tick)
        torch.cuda.synchronize()
        return dict(eeg=eeg, generation_seconds=np.array(time.monotonic()-began))

    def progress(done, cached, seconds):
        nonlocal last_log, fresh_seconds, fresh_rows
        if not cached:
            fresh_seconds += seconds
            fresh_rows += 4
        remaining = (500-done) * fresh_seconds / fresh_rows / 60 if fresh_rows else None
        atomic_json(destination / 'progress.json', dict(signature=signature, candidate=candidate['id'],
                    saved_samples=done, total_samples=500, estimated_remaining_minutes=remaining,
                    updated_at_utc=_utc()))
        if done == 500 or time.monotonic()-last_log >= 20:
            suffix = f', remaining ~{remaining:.1f} min' if remaining is not None else ', cached'
            print(f'{candidate["id"]}: {done}/500 samples saved{suffix}', flush=True)
            last_log = time.monotonic()

    try:
        result = assemble_batches(destination / 'batches',
            identity=dict(signature=signature, candidate=candidate['id'], method='ddim', steps=250,
                          initial_noise_sha256=contract['initial_noise_sha256']),
            panel_count=500, batch_size=4, channels=128, time_samples=500,
            reverse_seed=0, make_batch=make_batch, progress=progress)
        result.update(xy=panel['xy'].copy(), subject_index=panel['subject_index'].copy(),
                      source_index=panel['source_index'].copy())
        return result
    finally:
        del model
        torch.cuda.empty_cache()


def _paired(real, baseline, generated, panel, components, config, candidate_id):
    result = paired_spectral_change(real, baseline, generated, panel['subject_index'], components,
                                    bootstrap=config['paired_bootstrap'], seed=config['paired_seed'])
    result.update(baseline_id=BASELINE_ID, comparison_id=candidate_id,
                  direction=f'{candidate_id} minus {BASELINE_ID}; negative means lower spectral error',
                  interpretation='Different generators/checkpoints; same DDIM250, conditions and initial noise')
    return result


def _write_tables(output, reference, baseline, candidates, contrasts):
    rows = [dict(candidate='real_vs_real', **_flat_numbers(reference))]
    for item in [baseline] + candidates:
        rows.append(dict(candidate=item['id'], **_flat_numbers(item['metrics']),
                         generation_seconds=item['generation_seconds'],
                         historical_generation_time=item['id'] == BASELINE_ID))
    columns = ['candidate'] + sorted(set().union(*(row.keys() for row in rows)) - {'candidate'})
    csv_text = io.StringIO(newline='')
    writer = csv.DictWriter(csv_text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(output / 'comparison.csv', csv_text.getvalue(), encoding='utf-8-sig')
    tables = [[('طیف کلی', 'spectral.mean_psd_log_rmse_db'),
                ('شکل طیف', 'spectral.normalized_psd_shape_log_rmse_db'),
                ('دامنهٔ کلی', 'amplitude.mean_absolute_relative_channel_std_error'),
                ('روابط کانال‌ها', 'channel_correlation.off_diagonal_mean_absolute_error')],
                [('ویژگی فردی', 'subject_fingerprint.macro_standardized_rmse'),
                ('خطای دامنه در سطح فرد', 'subject_cluster_bootstrap.macro_subject_amplitude_relative_error.estimate'),
                ('پراکندگی درون فرد', 'diversity.within_subject_standardized_log_band_variance_ratio'),
                ('تطبیق فرد', 'subject_fingerprint.same_panel_strict_nearest_subject_fraction'),
                ('ارتباط با نگاه', 'gaze_association.within_subject_feature_correlation_mae')]]
    lines = ['# ارزیابی سه وزن مولد چهارم با روش قطعی ۲۵۰گامی', '',
             'دوره‌های ۳۰، ۳۷ و ۴۰؛ هرکدام ۵۰۰ نمونه روی همان پنل توسعه و نویز اولیهٔ مشترک.',
             'ردیف مولد سوم از ارزیابی قبلی ۲۵۰گامی بازاستفاده شده و زمان آن تاریخی است.', '']
    for measures in tables:
        lines += ['| روش | ' + ' | '.join(label for label, _ in measures) + ' |',
                  '|---|' + '---:|' * len(measures)]
        for row in rows:
            lines.append('| ' + row['candidate'] + ' | ' + ' | '.join(
                'نامعین' if row.get(key) is None else f'{row[key]:.6f}' for _, key in measures) + ' |')
        lines.append('')
    lines += ['', 'خطا کمتر بهتر است؛ پراکندگی باید به مرجع واقعی نزدیک باشد. نسبت‌ها اعشاری‌اند.',
              'تطبیق فرد دقت پیش‌بینی نگاه نیست. پراکندگی این پنل، تنوع تکرار یک شرط ثابت نیست.', '',
              '| مقایسه با مولد سوم ۲۵۰گامی | تغییر خطای طیف کلی | بازهٔ ۹۵ درصد | زمان تولید تازه، دقیقه |',
              '|---|---:|---|---:|']
    for candidate, contrast in zip(candidates, contrasts):
        value = contrast['pooled_psd_rmse_db']
        bounds = value['difference_percentile_95']
        lines.append(f'| {candidate["id"]} | {value["difference"]:.6f} | '
                     f'{bounds[0]:.6f}, {bounds[1]:.6f} | {candidate["generation_seconds"]/60:.2f} |')
    lines += ['', 'مقایسهٔ جفتی اکتشافی است: سه وزن از یک مدل، یک پنل و یک مجموعه نویز؛ برندهٔ نهایی خودکار انتخاب نشده است.',
              'هیچ آموزش، پیش‌بینی‌کننده، دادهٔ آزمون یا آرشیو خام در این مرحله استفاده نشده است.', '']
    _atomic_text(output / 'report.md', '\n'.join(lines))


def _verify_inputs(root, contract):
    bound = {**contract['consumed_sha256'], **contract['dependency_code_sha256'], **contract['code_sha256']}
    for relative, digest in bound.items():
        _require(_sha(root / relative) == digest, f'Input changed during generation: {relative}')


def run(root):
    import torch
    from threadpoolctl import threadpool_limits
    from .c_generator_pilot import _runtime_identity
    from .c_generator_validation_metrics import compare_features, novelty_diagnostics
    root = Path(root).resolve()
    print('Verifying frozen G4 checkpoints and the existing G3 DDIM250 reference. No training/rests.', flush=True)
    contract = preflight(root)
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe output directory')
    with _queue_lock(output):
        signature = _signature(contract)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            saved = _read(manifest_path)
            _require(saved['signature'] == signature and saved['contract'] == contract,
                     'G4 validation protocol changed; preserve existing output')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Output lacks a manifest')
            atomic_json(manifest_path, dict(contract=contract, signature=signature, created_at_utc=_utc()))
        for relative in CODE:
            destination = output / 'source_snapshot' / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, destination)
            _require(_sha(destination) == contract['code_sha256'][relative], 'Source snapshot changed')
        summary_path = output / 'summary.json'
        if summary_path.exists():
            saved = _read(summary_path)
            _require(saved['signature'] == signature and saved['status'] == 'completed', 'Invalid completed summary')
            for relative, digest in saved['artifact_sha256'].items():
                _require(_sha(output / relative) == digest, f'Completed artifact changed: {relative}')
            print('All three G4 banks are already complete; no inference repeated.', flush=True)
            return saved
        _require(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
        _require(_runtime_identity('cuda') == contract['runtime'], 'Runtime differs from the frozen reference')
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
                _require(panel['source_index'].tolist() == parent['panel']['source_indices']
                         and panel['subject_index'].tolist() == parent['panel']['subject_indices']
                         and panel['xy'].shape == (500, 2) and np.isfinite(panel['xy']).all(), 'Panel changed')
                initial = torch.randn((500, 128, 500), device='cpu', dtype=torch.float32,
                                      generator=torch.Generator('cpu').manual_seed(config['initial_seed'])).numpy()
                _require(hashlib.sha256(initial.tobytes()).hexdigest() == contract['initial_noise_sha256'],
                         'Initial noise differs from the existing comparisons')
                normalization = _read(root / 'artifacts/c_generator_normalization_v1/normalization.json')
                real = _load_npz(root / PREVIOUS / 'real_features.npz')
                train = _load_npz(root / PREVIOUS / 'train_features.npz')
                baseline_features = _load_npz(root / SHORT / 'features_250.npz')
                previous_summary = _read(root / SHORT / 'summary.json')
                baseline = dict(previous_summary['comparison'], id=BASELINE_ID, model='g3', epoch=60)
                components = np.asarray(parent['panel']['bootstrap_component_ids'])
                stats = dict(permutations=parent['config']['permutations'], bootstrap=parent['config']['bootstrap'],
                             seed=parent['config']['statistics_seed'], bootstrap_groups=components)
                candidates, contrasts = [], []
                for number, candidate in enumerate(contract['candidates'], 1):
                    print(f'[{number}/3] {candidate["id"]}: 500 samples, DDIM250.', flush=True)
                    destination = output / candidate['id']
                    bank = _cached_npz(destination, 'generated', identity(candidate['id']+'/generated'),
                        lambda: _generate_bank(root, destination, candidate, contract, panel, initial, signature))
                    _require(bank['eeg'].shape == (500, 128, 500) and bank['eeg'].dtype == np.float32
                             and np.isfinite(bank['eeg']).all()
                             and np.array_equal(bank['subject_index'], panel['subject_index'])
                             and np.array_equal(bank['source_index'], panel['source_index'])
                             and np.array_equal(bank['xy'], panel['xy']), 'Invalid generated bank or conditions')
                    features = _cached_npz(destination, 'features', identity(candidate['id']+'/features'),
                        lambda: _extract_batches(bank['eeg'], normalization, parent['config']['feature_batch_size']))
                    def evaluate():
                        metrics = compare_features(real, features, panel['xy'], panel['subject_index'], **stats)
                        novelty = novelty_diagnostics(train, real, features, train_subjects=train['subjects'],
                            subjects=panel['subject_index'], train_stimulus=train['stimulus'],
                            stimulus=np.asarray(parent['panel']['stimulus_indices']), bootstrap=stats['bootstrap'],
                            seed=stats['seed']+3, bootstrap_groups=components)
                        return dict(id=candidate['id'], model='g4', epoch=candidate['epoch'], method='ddim', steps=250,
                            checkpoint_sha256=candidate['sha256'], metrics=metrics, novelty=novelty,
                            generation_seconds=float(bank['generation_seconds']))
                    candidates.append(_cached_report(destination, 'report', identity(candidate['id']+'/report'), evaluate))
                    contrasts.append(_cached_report(destination, 'versus_g3_ddim250',
                        identity(candidate['id']+'/versus_g3_ddim250'),
                        lambda: _paired(real, baseline_features, features, panel, components, config, candidate['id'])))
                    atomic_json(output / 'progress.json', dict(signature=signature, completed_candidates=number,
                                total_candidates=3, last_candidate=candidate['id'], updated_at_utc=_utc()))
                    print(f'[{number}/3] Generated and evaluated: {destination / "report.json"}', flush=True)
                    del bank, features
                _write_tables(output, previous_summary['real_vs_real'], baseline, candidates, contrasts)
            _verify_inputs(root, contract)
            result = dict(signature=signature, status='completed', candidates=candidates, baseline=baseline,
                contrasts=contrasts, real_vs_real=previous_summary['real_vs_real'], panel=parent['panel'],
                initial_noise_sha256=contract['initial_noise_sha256'], sampling=config,
                synthetic_sample_count=1500, training_steps=0, scheduled_rest_seconds=0,
                raw_source_archive_accessed=False, inner_test_accessed=False, outer_validation_accessed=False,
                outer_test_accessed=False, predictors_trained=False, frozen_inputs_unchanged=True,
                automatic_winner_selection=False, post_preflight_current_invocation_seconds=time.monotonic()-began,
                completed_at_utc=_utc(), limitations=[
                    'Three checkpoints selected using the earlier 100-case development monitor; not a test evaluation.',
                    'One initial-noise panel, known identities, 25 nominal cells each; actual xy conditions remain continuous.',
                    'Paired bootstrap is exploratory, without multiplicity correction or repeated seeds.',
                    'Feature variation across gaze conditions is not repeated-condition sample diversity.',
                    'Identity matching and gaze-feature associations are not downstream gaze-prediction accuracy.',
                    'Banks contain normalized EEG and normalized gaze; source_index labels the condition/reference, not a waveform target.',
                    'Committed generation times exclude loading/cache IO; the G3 reference timing is historical.'])
            result['artifact_sha256'] = {p.relative_to(output).as_posix(): _sha(p)
                for p in sorted(output.rglob('*')) if p.is_file() and
                p.name not in ('queue.lock', 'manifest.json', 'summary.json', 'progress.json', 'failure.json')
                and not p.name.endswith('.tmp')}
            atomic_json(summary_path, result)
            print(f'All three G4 validation banks completed: {summary_path}', flush=True)
            return result
        except BaseException as exc:
            atomic_json(output / 'failure.json', dict(signature=signature, type=type(exc).__name__,
                        message=str(exc), at_utc=_utc(), automatic_retry=False,
                        resume='Rerun the same command; complete four-sample batches and reports are reused.'))
            raise
