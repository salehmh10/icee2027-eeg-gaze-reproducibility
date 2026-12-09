"""Explicit matched G8-memory fine-tune plus fixed terminal development panels.

Frozen historical artifacts remain untouched. Inner TRAIN supplies all fitted
references. Two arms are compared at fixed epoch ten, never selected by a test
set or automatically promoted to a production synthetic bank.
"""
from pathlib import Path
import gc
import math
import random
import shutil
import signal
import statistics
import time

import numpy as np

from . import c_g8_sampler_study as study
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_g6_training import _runtime_settings
from .c_generator_validation import _cached_npz, _cached_report
from .c_synthetic_banks import _array_sha, original_units, write_bank
from .c_g8_distribution_finetune_reference import prepare_reference
from .c_g8_distribution_finetune_loss import TargetedFeatureLoss, differentiable_rollout
from .c_g8_distribution_finetune_training import train_arm, _validate_config, _completed as arm_completed

CONFIG = 'configs/c_g8_distribution_finetune_v1.json'
OUTPUT = 'artifacts/c_g8_distribution_finetune_v1'
ARMS = ('control', 'targeted')
CODE = (CONFIG, 'scripts/c_43_finetune_g8_distribution.py',
    'src/eeg_gaze/c_g8_distribution_finetune.py',
    'src/eeg_gaze/c_g8_distribution_finetune_loss.py',
    'src/eeg_gaze/c_g8_distribution_finetune_reference.py',
    'src/eeg_gaze/c_g8_distribution_finetune_training.py',
    'src/eeg_gaze/c_generator_g8_recovery_step.py')


def _config(root):
    c = _read(root/CONFIG)
    _validate_config(c)
    _require(c['schema_version'] == 1 and c['arms_in_order'] == list(ARMS) and c['base_epoch'] == 32,
             'Only two independent matched arms from G8 memory epoch32 are supported')
    _require((c['work_seconds'], c['rest_seconds'], c['cpu_threads']) == (3600, 600, 4), 'Resource policy differs')
    _require(c['reference']['role'] == 'inner_train_only' and c['reference']['batch_size'] == 32,
             'TRAIN-only reference policy differs')
    _require(c['distribution']['precision'] == 'float32'
             and c['distribution']['condition_sampling'] == 'uniform_subject_then_uniform_inner_train_row'
             and c['distribution']['independent_draws_per_condition'] == 2
             and c['distribution']['control'] == 'original_g6_feature_energy_score'
             and c['distribution']['targeted'] == 'train_subject_scaled_joint_log_std_welch_band_energy_score',
             'Auxiliary feature/condition definitions differ')
    _require(c['evaluation'] == dict(checkpoint='terminal.pt', count=500, sampler='euler', steps=100,
        precision='float32', initial_seed=20261111, batch_size=4, automatic_scientific_selection=False),
        'Fixed terminal development evaluation changed')
    return c


def estimate(config, history, seconds_per_500):
    """Planning range; a measured full new epoch supersedes the assumed factors."""
    recent = history[-10:]
    train = statistics.median(row['training_active_seconds'] for row in recent)
    validation = statistics.median(row['validation_active_seconds'] for row in recent)
    epochs = len(ARMS)*config['max_epochs']
    active = [epochs*(train*factor+validation*2) + 2*seconds_per_500 + preparation
              for factor, preparation in ((1.4, 300), (2.4, 900))]
    elapsed = [seconds + 600*max(0, math.ceil(seconds/3600)-1) for seconds in active]
    return dict(historical_training_seconds_per_epoch=train,
        historical_validation_seconds_per_epoch=validation, additional_epochs_per_arm=10,
        arms=2, terminal_validation_panels=2, new_validation_samples=1000,
        active_hours_range=[x/3600 for x in active], elapsed_hours_range=[x/3600 for x in elapsed],
        assumptions=['16-step FP32 auxiliary cost is not benchmarked: 1.4-2.4 times old whole-training epoch assumed',
            'FP32 validation allowance twice historical AMP validation',
            '5-15 minutes reference preparation and I/O allowance; same hardware',
            '10 minute rest per active hour; first measured epoch updates each arm estimate'],
        not_a_guaranteed_runtime_bound=True)


def _prepare(root):
    from .c_generator_data import load_generator_split, load_normalization
    from .c_generator_training_data import _load_role_metadata
    from .c_generator_g8_training import _load_reference
    root = Path(root).resolve()
    config = _config(root)
    historical = study.preflight(root)
    source = historical['source_sampling_contract']
    trained = source['training_contract']
    spec = load_generator_split(root)
    normalization = load_normalization(root, root/'artifacts/c_generator_normalization_v1')
    roles, _ = _load_role_metadata(spec)
    _require(spec.archive_path.is_file(), 'Source archive must be available for authorized TRAIN/VALIDATION rows')
    _require(len(roles['train'].source_indices) == 9656 and len(roles['validation'].source_indices) == 2051,
             'Frozen development counts differ')
    old_reference, old_reference_sha = _load_reference(root)
    _require(np.array_equal(old_reference['source_indices'], spec.train_indices), 'Control reference TRAIN rows differ')
    data_binding = dict(historical['consumed_sha256'])
    history_path = 'artifacts/c_generator_g8_training_v1/g8_memory/history.json'
    old_result = _read(root/'artifacts/c_generator_g8_training_v1/g8_memory/result.json')
    _require(_sha(root/history_path) == old_result['artifact_sha256']['history.json'], 'Historical timing history changed')
    data_binding[history_path] = _sha(root/history_path)
    code = {**trained['code_sha256'], **source['code_sha256'], **historical['code_sha256'],
            **{p: _sha(root/p) for p in CODE}}
    binding = dict(schema_version=1, config=config, architecture=trained['architecture'],
        extension=trained['config']['variants']['g8_memory']['extension'], geometry=trained['geometry'],
        base_epoch=32, base_checkpoint=source['checkpoint'], base_checkpoint_sha256=study.WEIGHTS_SHA,
        parent_training_signature=source['training_signature'], source_sampling_contract=source,
        normalization_sha256=trained['normalization_sha256'], split_input_sha256=trained['split_input_sha256'],
        source_archive_sha256=trained['source_archive_sha256'], runtime=historical['runtime'],
        code_sha256=code, data_binding_sha256=data_binding, old_reference_sha256=old_reference_sha,
        panel=historical['panel'], metric_config=historical['metric_config'],
        train_count=9656, validation_count=2051, subject_to_index=spec.subject_to_index,
        estimate=estimate(config, _read(root/history_path), historical['baseline_seconds']),
        comparison_scope='Package comparison: targeted feature definition/scaling versus old features; shared training protocol',
        shared_changes_from_historical=['fresh optimizer at learning rate 1e-5', 'ten additional epochs',
            'subject-uniform auxiliary condition selection', '16-step FP32 auxiliary trajectories',
            'two-epoch auxiliary ramp', 'FP32 fixed-noise validation'],
        primary_checkpoint='terminal epoch10 for both arms', automatic_scientific_selection=False,
        inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
        predictors_trained=False, production_bank_generated=False)
    return config, binding


def preflight(root):
    root = Path(root).resolve()
    config, binding = _prepare(root)
    free = shutil.disk_usage(root).free
    _require(free >= 4*1024**3, 'At least four GiB free required for checkpoints, caches and development banks')
    return dict(status='ready', base_epoch=32, arms=list(ARMS), additional_epochs_per_arm=10,
        learning_rate=config['learning_rate'], estimate=binding['estimate'], free_bytes=free,
        required_free_bytes=4*1024**3, metadata_signature=_signature(binding), output=str(root/OUTPUT),
        eeg_rows_read=0, models_constructed=0, training_steps=0, creates_training_directory=False,
        source_archive_verified_before_training_access=True, test_accessed=False)


def _verify(root, binding):
    study._verify(root, {**binding['data_binding_sha256'], **binding['code_sha256']})


def _manifest(root, output, binding):
    expected = dict(signature=_signature(binding), contract=binding)
    path = output/'manifest.json'
    if path.exists():
        _require(_read(path) == expected, 'Fine-tuning source/config/data/runtime changed; preserve prior output')
    else:
        _require({p.name for p in output.iterdir()} <= {'queue.lock', 'source_snapshot'}, 'Unbound fine-tuning output')
        atomic_json(path, expected)
    for relative, digest in binding['code_sha256'].items():
        snapshot = study._safe(output/'source_snapshot', relative)
        if snapshot.exists():
            _require(_sha(snapshot) == digest, 'Source snapshot changed')
        else:
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/relative, snapshot)
    return expected['signature']


def _build(root, config, binding):
    import torch
    from .c_generator_g8_model import build_g8
    from .c_generator_g8_sampling import _validate_checkpoint
    from .c_generator_pilot import _geometry
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    points, _ = _geometry(root, binding['geometry'])
    geometry = torch.as_tensor(points, dtype=torch.float32)
    source = binding['source_sampling_contract']
    _require(_sha(root/binding['base_checkpoint']) == binding['base_checkpoint_sha256'], 'Fixed warm-start weights changed')
    base = torch.load(root/binding['base_checkpoint'], map_location='cpu', weights_only=True)
    _validate_checkpoint(base, 'g8_memory', source['training_contract'], source['training_signature'],
                         source['reference_sha256'], 32)
    model = build_g8(len(binding['subject_to_index']), 'g8_memory', binding['architecture'],
                     electrode_coordinates=geometry, extension=binding['extension'])
    model.load_state_dict(base['model'], strict=True)
    return model.to(device='cuda', dtype=torch.float32).train().requires_grad_(True), geometry


def make_auxiliary(name, reference, normalization, control_scale, cancelled, *, device='cuda'):
    import torch
    from .c_generator_g6_distribution import signal_features, balanced_features, feature_energy_score
    _require(name in ARMS, 'Unknown auxiliary arm')
    targeted = TargetedFeatureLoss(reference, normalization).to(device) if name == 'targeted' else None
    old_scale = torch.as_tensor(control_scale, dtype=torch.float32, device=device) if name == 'control' else None

    def boundary():
        if cancelled():
            raise KeyboardInterrupt

    def auxiliary(model, batch, geometry, generator, steps):
        real = batch['eeg']
        _require(len(real) == 1, 'Expected one independently chosen TRAIN condition')
        noise = torch.randn((2, *real.shape[1:]), generator=generator, device=real.device, dtype=torch.float32)
        fake = differentiable_rollout(model, noise, batch['xy'].repeat(2, 1),
                                      batch['subject_index'].repeat(2), steps=steps, boundary=boundary)
        if targeted is None:
            target = balanced_features(signal_features(real.detach(), geometry), old_scale, real.shape[1]).detach()
            predicted = balanced_features(signal_features(fake, geometry), old_scale, real.shape[1])
            return feature_energy_score(target, predicted[:1], predicted[1:])
        target = targeted.features(real.detach()).detach()
        predicted = targeted.features(fake)
        return targeted.score(target, predicted[:1], predicted[1:], batch['subject_index'])
    return auxiliary


def _candidate(root, output, name, result, config, binding, signature, reference_sha):
    import torch
    path = output/name/'terminal.pt'
    _require(_sha(path) == result['artifact_sha256']['terminal.pt'], 'Terminal checkpoint changed')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(signature=signature, reference_sha256=reference_sha, variant=name, epoch=10,
        base_epoch=32, base_checkpoint_sha256=binding['base_checkpoint_sha256'], architecture=binding['architecture'],
        extension=binding['extension'], normalization_sha256=binding['normalization_sha256'],
        split_input_sha256=binding['split_input_sha256'], parent_training_signature=binding['parent_training_signature'],
        checkpoint_role='prespecified_primary_epoch_10',
        objective='conditional_linear_path_flow_matching', initial_weights_sha256=result['initial_weights_sha256'])
    _require(all(saved[k] == v for k, v in expected.items()), 'Terminal checkpoint identity differs')
    model, _ = _build(root, config, binding)
    model.load_state_dict(saved['model'], strict=True)
    return model.eval().requires_grad_(False)


def _evaluate(root, output, name, result, config, binding, signature, reference_sha, cooling, cancelled):
    import torch
    from .c_generator_g7_sampling import _load_conditions
    from .c_generator_g6_validation import extract_bank_features
    from .c_generator_g5_validation import gaze_moment_diagnostics
    from .c_generator_validation_metrics import compare_features
    from .c_g8_sampler_solver import sample_flow
    from .c_g8_sampler_diagnostics import distribution_report
    source = binding['source_sampling_contract']
    conditions, normalization = _load_conditions(root, source)
    initial = torch.randn((500,128,500), dtype=torch.float32,
                          generator=torch.Generator('cpu').manual_seed(20261111)).numpy()
    _require(_array_sha(initial) == source['expected_noise_sha256'], 'Historical evaluation noise differs')
    destination = output/'evaluation'/name
    identity = dict(signature=signature, arm=name, reference_sha256=reference_sha,
                    checkpoint_sha256=result['artifact_sha256']['terminal.pt'])
    study.audit_noise_commits(destination/'bank', initial, batch_size=4, identity=identity)
    model = None

    def boundary():
        if cancelled():
            raise KeyboardInterrupt
        cooling.check()

    def make_batch(start, end):
        nonlocal model
        if model is None:
            model = _candidate(root, output, name, result, config, binding, signature, reference_sha)
        noise = torch.from_numpy(initial[start:end].copy()).to('cuda')
        gaze = torch.as_tensor(conditions['xy_normalized'][start:end], device='cuda', dtype=torch.float32)
        subjects = torch.as_tensor(conditions['subject_index'][start:end], device='cuda', dtype=torch.long)
        torch.cuda.synchronize()
        began = time.perf_counter()
        generated = sample_flow(model, noise, gaze, subjects, method='euler', steps=100)
        torch.cuda.synchronize()
        duration = time.perf_counter()-began
        return original_units(generated.cpu().numpy(), normalization), duration, _array_sha(initial[start:end])

    def progress(end, cached, new_rows, seconds):
        if end % 20 == 0 or end == 500:
            print(f'{name} fixed terminal validation: {end}/500; cached={cached}', flush=True)
        atomic_json(output/'progress.json', dict(signature=signature, status='evaluation', arm=name,
                                               generated_or_reused=end, updated_at_utc=_utc()))
    try:
        bank = write_bank(destination/'bank', identity=identity, count=500, batch_size=4,
                          make_batch=make_batch, before_batch=boundary, progress=progress)
        study.audit_noise_commits(destination/'bank', initial, batch_size=4, identity=identity, require_complete=True)
        model = None
        gc.collect(); torch.cuda.empty_cache()
        cache_identity = dict(**identity, bank_sha256=bank['eeg_sha256'])
        boundary()
        features = _cached_npz(destination, 'features', cache_identity,
            lambda: extract_bank_features(destination/'bank/eeg.npy', batch_size=32))

        def calculate():
            real = study._read_npz(root/study.REAL/'real_features.npz')
            reference = study._read_npz(root/study.REAL/'real_reference_features.npz')
            xy, subjects = conditions['xy_normalized'], conditions['subject_index']
            c = binding['metric_config']
            metrics = compare_features(real, features, xy, subjects, permutations=c['permutations'],
                bootstrap=c['bootstrap'], seed=c['statistics_seed'],
                bootstrap_groups=np.asarray(binding['panel']['bootstrap_component_ids']))
            dispersion = distribution_report(real, features, subjects, binding['subject_to_index'], reference_features=reference)
            _require(np.isclose(dispersion['pooled']['ratio'],
                metrics['diversity']['within_subject_standardized_log_band_variance_ratio'], rtol=1e-6),
                'New diagnostics differ from frozen variance metric')
            return dict(id=name+'_epoch_010', arm=name, epoch=10, method='euler', steps=100, nfe=100,
                reused=False, generation_seconds=bank['generation_seconds'], metrics=metrics,
                gaze_moments=gaze_moment_diagnostics(real, features, xy, subjects), dispersion=dispersion,
                checkpoint_sha256=identity['checkpoint_sha256'], bank_sha256=bank['eeg_sha256'],
                test_accessed=False, predictor_evaluation=False, automatic_scientific_selection=False)
        return _cached_report(destination, 'report', cache_identity, calculate)
    finally:
        model = None


def _baseline(root, output, binding, signature):
    from .c_g8_sampler_diagnostics import distribution_report
    identity = dict(signature=signature, source='historical_g8_memory_epoch32_euler100')

    def calculate():
        old = _read(root/study.EVAL/'g8_memory/report.json')['report']
        real = study._read_npz(root/study.REAL/'real_features.npz')
        fake = study._read_npz(root/study.EVAL/'g8_memory/features.npz')
        reference = study._read_npz(root/study.REAL/'real_reference_features.npz')
        return dict(id='base_epoch_032', method='euler', steps=100, nfe=100, reused=True,
            generation_seconds=old['generation_seconds'], metrics=old['metrics'], gaze_moments=old['gaze_moments'],
            dispersion=distribution_report(real, fake, np.asarray(binding['panel']['subject_indices']),
                binding['subject_to_index'], reference_features=reference))
    return _cached_report(output/'evaluation', 'baseline', identity, calculate)


def write_comparison(output, reports):
    # Reuse numerical columns, but do not inherit the sampler study's wording.
    study._tables(output, reports)
    comparison = _read(output/'comparison.json')
    comparison.update(panel='500 inner-validation windows; same conditions/noise and Euler100 across base and completed fine-tunes',
        experiment='matched_fixed_epoch10_feature_objective_finetuning',
        planned_candidates=['base_epoch_032', 'control_epoch_010', 'targeted_epoch_010'],
        automatic_scientific_selection=False)
    atomic_json(output/'comparison.json', comparison)


def run(root):
    import torch
    from threadpoolctl import threadpool_limits
    from .c_generator_training_data import open_training_data
    from .c_generator_g8_training import _load_reference
    root = Path(root).resolve()
    print('Verifying fixed G8-memory epoch32, immutable dependencies and development panel.', flush=True)
    config, binding = _prepare(root)
    _require(shutil.disk_usage(root).free >= 4*1024**3, 'At least four GiB free required')
    _runtime_settings(config)
    output = study._safe(root, OUTPUT)
    _require(not output.is_symlink(), 'Unsafe fine-tuning output')
    stopped = [False]

    def stop(signum, frame):
        stopped[0] = True
        print('Stop requested; saving at the next safe boundary.', flush=True)

    def cancelled():
        return stopped[0]
    previous = signal.signal(signal.SIGINT, stop)
    try:
        with _queue_lock(output):
            signature = _manifest(root, output, binding)
            done = study._completed(output, signature)
            if done is not None:
                print('Both fine-tunes and terminal evaluations already complete and verified.', flush=True)
                return done
            print('Planning estimate:', binding['estimate'], flush=True)
            cooling = CoolingBudget(output/'cooling.json', 3600, 600, cancelled=cancelled)
            try:
                with threadpool_limits(limits=4), open_training_data(root) as data:
                    def boundary():
                        if cancelled():
                            raise KeyboardInterrupt
                        cooling.check()
                    reference, reference_sha = prepare_reference(root, output, data, config, signature, boundary)
                    old_reference, old_sha = _load_reference(root, data)
                    _require(old_sha == binding['old_reference_sha256'], 'Control reference identity differs')
                    reports = [_baseline(root, output, binding, signature)]
                    results = []
                    for name in ARMS:
                        boundary()
                        atomic_json(output/'progress.json', dict(signature=signature, status='training', arm=name,
                                                               updated_at_utc=_utc()))
                        auxiliary = make_auxiliary(name, reference, data.normalization,
                                                   old_reference['feature_scale'], cancelled)
                        result = train_arm(root, output, name, data, reference, reference_sha, config,
                            binding, signature, cooling, cancelled, model_builder=lambda: _build(root, config, binding),
                            aux_loss=auxiliary)
                        del auxiliary
                        gc.collect(); torch.cuda.empty_cache()
                        results.append(result)
                        reports.append(_evaluate(root, output, name, result, config, binding, signature,
                                                 reference_sha, cooling, cancelled))
                        write_comparison(output, reports)
                    _require(results[0]['initial_weights_sha256'] == results[1]['initial_weights_sha256'],
                             'Paired arms did not start from identical weights')
                    for name in ARMS:
                        _require(arm_completed(output/name, signature, reference_sha) is not None,
                                 'A completed training certificate is missing')
                    _verify(root, binding)
                    cooling.finish()
                    files = [p for p in output.rglob('*') if p.is_file()
                        and p.name not in ('summary.json', 'queue.lock', 'progress.json', 'cooling.json', 'manifest.json')]
                    summary = dict(status='completed', signature=signature, reference_sha256=reference_sha,
                        base_epoch=32, arms=list(ARMS), additional_epochs_per_arm=10,
                        primary_checkpoints=['control/terminal.pt','targeted/terminal.pt'],
                        scientific_selection_performed=False, training_completed=True, evaluation_completed=True,
                        generated_validation_samples=1000, reused_validation_samples=500,
                        train_count=9656, validation_count=2051, inner_test_accessed=False,
                        outer_validation_accessed=False, outer_test_accessed=False, predictors_trained=False,
                        production_bank_generated=False, completed_at_utc=_utc(),
                        artifact_sha256={p.relative_to(output).as_posix():_sha(p) for p in files})
                    atomic_json(output/'progress.json', dict(status='completed', signature=signature, updated_at_utc=_utc()))
                    atomic_json(output/'summary.json', summary)
                    print(f'Completed matched experiment. Results: {output / "comparison.csv"}', flush=True)
                    return summary
            except BaseException as exc:
                atomic_json(output/'progress.json', dict(signature=signature,
                    status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                    error_type=type(exc).__name__, error=str(exc), updated_at_utc=_utc(),
                    resume='Rerun the identical command; do not modify or remove existing checkpoints.'))
                raise
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous)
