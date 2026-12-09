"""User-requested best-flow/terminal development comparison, with no training.

The frozen fine-tuning sources stay unchanged. Existing terminal banks retain
their original identities and directories. The targeted best-flow bank and the
expanded comparison live in a separate, source-bound experiment namespace.
"""
from pathlib import Path
import gc
import math
import shutil
import signal
import time

import numpy as np

from . import c_g8_distribution_finetune as parent
from .c_g8_finetune_checkpoint_bank import audit_bank
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_validation import _cached_npz, _cached_report
from .c_synthetic_banks import _array_sha, original_units, write_bank


OUTPUT = 'artifacts/c_g8_finetune_checkpoint_validation_v1'
CODE = ('scripts/c_44_validate_g8_finetune_checkpoints.py',
        'src/eeg_gaze/c_g8_finetune_checkpoint_validation.py',
        'src/eeg_gaze/c_g8_finetune_checkpoint_bank.py')
PROTOCOL = dict(count=500, batch_size=4, method='euler', steps=100,
                precision='float32', initial_seed=20261111, cpu_threads=4,
                work_seconds=3600, rest_seconds=600)


def select_candidates(results):
    """Select precisely the three requested checkpoints from completed histories."""
    for arm in ('control', 'targeted'):
        result = results[arm]
        history = result['history']
        _require(result['status'] == 'completed' and result['variant'] == arm
                 and result['completed_epochs'] == result['terminal_epoch'] == 10
                 and result['primary_checkpoint'] == 'terminal.pt'
                 and [row['epoch'] for row in history] == list(range(1, 11)),
                 'Only completed ten-epoch fine-tunes can be evaluated')
        _require(all(math.isfinite(row['validation_flow_mse']) for row in history),
                 'Invalid validation-flow history')
        best = min(history, key=lambda row: row['validation_flow_mse'])
        _require(result['best_flow_epoch'] == best['epoch']
                 and result['best_validation_flow_mse'] == best['validation_flow_mse'],
                 'Best-flow selection disagrees with completed history')
    candidates = []
    for arm, kind in (('control', 'terminal'), ('targeted', 'terminal'), ('targeted', 'best_flow')):
        result = results[arm]
        epoch = 10 if kind == 'terminal' else result['best_flow_epoch']
        filename = kind + '.pt'
        candidate_id = f'{arm}_{kind}_epoch_{epoch:03d}'
        candidates.append(dict(id=candidate_id, arm=arm, kind=kind, epoch=epoch,
            checkpoint=f'{parent.OUTPUT}/{arm}/{filename}', checkpoint_filename=filename,
            checkpoint_sha256=result['artifact_sha256'][filename],
            checkpoint_role=('prespecified_primary_epoch_10' if kind == 'terminal'
                             else 'validation_flow_diagnostic_only'),
            initial_weights_sha256=result['initial_weights_sha256'],
            selection=('fixed_terminal_epoch_10' if kind == 'terminal'
                       else 'minimum_inner_validation_flow_mse_first_tie'),
            legacy_cache=kind == 'terminal',
            directory=(f'{parent.OUTPUT}/evaluation/{arm}' if kind == 'terminal'
                       else f'{OUTPUT}/evaluation/{candidate_id}')))
    return candidates


def load_checkpoint(root, candidate, binding, signature, reference_sha):
    """CPU deserialization and identity checks only; never construct a model."""
    import torch
    path = parent.study._safe(root, candidate['checkpoint'])
    _require(_sha(path) == candidate['checkpoint_sha256'], 'Selected checkpoint changed')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(schema_version=1, signature=signature, reference_sha256=reference_sha,
        variant=candidate['arm'], epoch=candidate['epoch'], base_epoch=32,
        base_checkpoint_sha256=binding['base_checkpoint_sha256'],
        architecture=binding['architecture'], extension=binding['extension'],
        normalization_sha256=binding['normalization_sha256'],
        split_input_sha256=binding['split_input_sha256'],
        parent_training_signature=binding['parent_training_signature'],
        initial_weights_sha256=candidate['initial_weights_sha256'],
        checkpoint_role=candidate['checkpoint_role'], objective='conditional_linear_path_flow_matching')
    _require(all(saved.get(key) == value for key, value in expected.items()),
             'Selected checkpoint metadata/role/epoch differs')
    _require(isinstance(saved.get('model'), dict) and len(saved['model']) > 0, 'Checkpoint has no model weights')
    return saved


def bank_identity(candidate, contract, signature):
    if candidate['legacy_cache']:
        # EXACT historical identity is required to resume without regeneration.
        return dict(signature=contract['parent_signature'], arm=candidate['arm'],
            reference_sha256=contract['reference_sha256'], checkpoint_sha256=candidate['checkpoint_sha256'])
    return dict(signature=signature, candidate=candidate['id'],
        parent_signature=contract['parent_signature'], reference_sha256=contract['reference_sha256'],
        checkpoint_sha256=candidate['checkpoint_sha256'])


def _prepare(root):
    from .c_generator_pilot import _runtime_identity
    root = Path(root).resolve()
    directory = parent.study._safe(root, parent.OUTPUT)
    manifest = _read(directory/'manifest.json')
    binding, parent_signature = manifest['contract'], manifest['signature']
    _require(_signature(binding) == parent_signature, 'Parent manifest signature differs')
    _require(binding['base_epoch'] == 32 and binding['config'] == parent._config(root),
             'Fine-tuning protocol changed')
    parent._verify(root, binding)
    _require(_runtime_identity('cuda') == binding['runtime'], 'Frozen CUDA/runtime differs; no fallback')
    reference = _read(directory/'feature_reference.json')
    _require(reference['signature'] == parent_signature and reference['role'] == 'inner_train'
             and reference['sha256'] == _sha(directory/'feature_reference.npz')
             and reference['audit_sha256'] == _sha(directory/'train_amplitude_audit.json'),
             'Frozen TRAIN reference changed')
    results = {}
    consumed = dict(binding['data_binding_sha256'])
    for filename in ('manifest.json', 'feature_reference.json', 'feature_reference.npz', 'train_amplitude_audit.json'):
        relative = f'{parent.OUTPUT}/{filename}'
        consumed[relative] = _sha(root/relative)
    for arm in ('control', 'targeted'):
        result = parent.arm_completed(directory/arm, parent_signature, reference['sha256'])
        _require(result is not None, f'{arm} training is incomplete; this command never trains')
        _require(_read(directory/arm/'history.json') == result['history'], 'History/result differ')
        results[arm] = result
        consumed[f'{parent.OUTPUT}/{arm}/result.json'] = _sha(directory/arm/'result.json')
        for relative, digest in result['artifact_sha256'].items():
            consumed[f'{parent.OUTPUT}/{arm}/{relative}'] = digest
    _require(results['control']['initial_weights_sha256'] == results['targeted']['initial_weights_sha256'],
             'Fine-tunes did not start from the same weights')
    candidates = select_candidates(results)
    for candidate in candidates:
        load_checkpoint(root, candidate, binding, parent_signature, reference['sha256'])
    contract = dict(schema_version=1, protocol=PROTOCOL, parent_signature=parent_signature,
        parent_manifest=f'{parent.OUTPUT}/manifest.json', reference_sha256=reference['sha256'],
        candidates=candidates, runtime=binding['runtime'],
        code_sha256={**binding['code_sha256'], **{p: _sha(root/p) for p in CODE}},
        consumed_sha256=consumed,
        comparison_scope='User-requested post-training best-flow versus terminal development comparison',
        best_definition='minimum inner-validation flow MSE; not best signal quality or predictor utility',
        baseline_reused=True, training_steps=0, test_accessed=False, predictors_trained=False,
        automatic_scientific_selection=False)
    return contract, binding


def _conditions(root, binding):
    import torch
    from .c_generator_g7_sampling import _load_conditions
    source = binding['source_sampling_contract']
    conditions, normalization = _load_conditions(root, source)
    initial = torch.randn((500, 128, 500), dtype=torch.float32,
        generator=torch.Generator('cpu').manual_seed(PROTOCOL['initial_seed'])).numpy()
    _require(_array_sha(initial) == source['expected_noise_sha256'], 'Historical initial noise differs')
    _require(np.array_equal(conditions['subject_index'], binding['panel']['subject_indices']),
             'Historical subject order differs')
    return conditions, normalization, initial


def _audit_cached_metrics(directory, identity, bank):
    """Validate reusable cache certificates without recomputing any metrics."""
    for name in ('features', 'report'):
        path = directory/(name+'.json')
        if not path.exists():
            continue
        _require(bank['complete'], 'Feature/report cache exists before bank completion')
        expected = dict(**identity, bank_sha256=bank['bank_sha256'])
        saved = _read(path)
        _require(saved['identity'] == expected, f'Existing {name} cache identity differs')
        if name == 'features':
            _require(_sha(directory/'features.npz') == saved['sha256'], 'Feature cache changed')
        else:
            _require(_signature(saved['report']) == saved['report_sha256'], 'Report cache changed')


def _audit_progress(root, contract, initial):
    signature = _signature(contract)
    states = []
    for candidate in contract['candidates']:
        directory = parent.study._safe(root, candidate['directory'])
        identity = bank_identity(candidate, contract, signature)
        bank = audit_bank(directory/'bank', identity=identity, initial=initial, batch_size=4)
        _audit_cached_metrics(directory, identity, bank)
        states.append(dict(id=candidate['id'], epoch=candidate['epoch'], **bank,
                           report_complete=(directory/'report.json').exists()))
    return states


def estimate_remaining(states, cooling_state):
    rates = [s['generation_seconds']/s['existing_committed_rows'] for s in states
             if s['existing_committed_rows'] and s['generation_seconds'] > 0]
    _require(rates, 'No measured generation speed is available')
    fallback = max(rates)
    seconds = sum(s['remaining_rows'] * (s['generation_seconds']/s['existing_committed_rows']
        if s['existing_committed_rows'] and s['generation_seconds'] > 0 else fallback) for s in states)
    reports = sum(not s['report_complete'] for s in states)
    active = [seconds*1.08 + reports*30 + 60, seconds*1.30 + reports*120 + 180]
    carry = float(cooling_state.get('active_seconds', 0.))
    pending = max(0., float(cooling_state.get('rest_until_utc') or 0.) - time.time())
    if cooling_state.get('rest_until_utc') is not None:
        carry = 0.
    elapsed = [value + pending + 600*max(0, math.ceil((carry+value)/3600)-1) for value in active]
    return dict(remaining_samples=sum(s['remaining_rows'] for s in states),
        nominal_generation_minutes=seconds/60, elapsed_minutes_range=[x/60 for x in elapsed],
        includes='generation, I/O/startup and metric allowances, inherited hourly cooling budget',
        exact_runtime_guaranteed=False)


def preflight(root):
    root = Path(root).resolve()
    contract, binding = _prepare(root)
    _, _, initial = _conditions(root, binding)
    states = _audit_progress(root, contract, initial)
    _require(shutil.disk_usage(root).free >= 1024**3, 'At least one GiB free required')
    cooling_path = root/parent.OUTPUT/'cooling.json'
    cooling = _read(cooling_path) if cooling_path.exists() else {}
    return dict(status='ready', candidates=states, estimate=estimate_remaining(states, cooling),
        output=str(root/OUTPUT), signature=_signature(contract), training_steps=0,
        raw_real_eeg_rows_read=0, existing_synthetic_chunks_verified=True,
        models_constructed=0, generated_samples=0, test_accessed=False,
        creates_output_directory=False)


def _verify(root, contract):
    parent.study._verify(root, {**contract['consumed_sha256'], **contract['code_sha256']})


def _manifest(root, output, contract):
    saved = dict(signature=_signature(contract), contract=contract)
    path = output/'manifest.json'
    if path.exists():
        _require(_read(path) == saved, 'Add-on inputs/code changed; preserve existing output')
    else:
        _require({p.name for p in output.iterdir()} <= {'queue.lock', 'source_snapshot'}, 'Unbound add-on output')
        atomic_json(path, saved)
    for relative, digest in contract['code_sha256'].items():
        target = parent.study._safe(output/'source_snapshot', relative)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/relative, target)
        _require(_sha(target) == digest, 'Add-on source snapshot changed')
    return saved['signature']


def _load_model(root, candidate, contract, binding):
    saved = load_checkpoint(root, candidate, binding, contract['parent_signature'], contract['reference_sha256'])
    model, _ = parent._build(root, binding['config'], binding)
    model.load_state_dict(saved['model'], strict=True)
    return model.eval().requires_grad_(False)


def _calculate_report(root, candidate, binding, conditions, features, bank):
    from .c_generator_g5_validation import gaze_moment_diagnostics
    from .c_generator_validation_metrics import compare_features
    from .c_g8_sampler_diagnostics import distribution_report
    real = parent.study._read_npz(root/parent.study.REAL/'real_features.npz')
    reference = parent.study._read_npz(root/parent.study.REAL/'real_reference_features.npz')
    xy, subjects = conditions['xy_normalized'], conditions['subject_index']
    c = binding['metric_config']
    metrics = compare_features(real, features, xy, subjects, permutations=c['permutations'],
        bootstrap=c['bootstrap'], seed=c['statistics_seed'],
        bootstrap_groups=np.asarray(binding['panel']['bootstrap_component_ids']))
    dispersion = distribution_report(real, features, subjects, binding['subject_to_index'], reference_features=reference)
    _require(np.isclose(dispersion['pooled']['ratio'],
        metrics['diversity']['within_subject_standardized_log_band_variance_ratio'], rtol=1e-6),
        'Diagnostics differ from frozen variance metric')
    # Terminal report schema/ID remain compatible with the original queue.
    report_id = (candidate['arm']+'_epoch_010' if candidate['legacy_cache'] else candidate['id'])
    return dict(id=report_id, arm=candidate['arm'], epoch=candidate['epoch'], method='euler', steps=100, nfe=100,
        reused=False, generation_seconds=bank['generation_seconds'], metrics=metrics,
        gaze_moments=gaze_moment_diagnostics(real, features, xy, subjects), dispersion=dispersion,
        checkpoint_sha256=candidate['checkpoint_sha256'], bank_sha256=bank['eeg_sha256'],
        test_accessed=False, predictor_evaluation=False, automatic_scientific_selection=False)


def evaluate_candidate(root, output, candidate, contract, binding, signature,
                       conditions, normalization, initial, cooling, cancelled):
    import torch
    from .c_generator_g6_validation import extract_bank_features
    from .c_g8_sampler_solver import sample_flow
    directory = parent.study._safe(root, candidate['directory'])
    identity = bank_identity(candidate, contract, signature)
    before = audit_bank(directory/'bank', identity=identity, initial=initial, batch_size=4)
    _audit_cached_metrics(directory, identity, before)
    model = None

    def boundary():
        if cancelled():
            raise KeyboardInterrupt
        cooling.check()

    def make_batch(start, end):
        nonlocal model
        if model is None:
            model = _load_model(root, candidate, contract, binding)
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
        if not cached:
            cooling.flush()
        if end % 20 == 0 or end == 500:
            print(f'{candidate["id"]}: {end}/500 saved; new this run={new_rows}', flush=True)
        atomic_json(output/'progress.json', dict(signature=signature, status='generation',
            candidate=candidate['id'], saved_or_reused=end, new_this_run=new_rows, updated_at_utc=_utc()))
    try:
        bank = write_bank(directory/'bank', identity=identity, count=500, batch_size=4,
            make_batch=make_batch, before_batch=boundary, progress=progress)
        after = audit_bank(directory/'bank', identity=identity, initial=initial, batch_size=4)
        _require(after['complete'] and after['remaining_rows'] == 0, 'Bank did not complete')
        model = None
        gc.collect(); torch.cuda.empty_cache()
        cache_identity = dict(**identity, bank_sha256=bank['eeg_sha256'])
        if not (directory/'report.json').exists():
            boundary()
            atomic_json(output/'progress.json', dict(signature=signature, status='metrics',
                candidate=candidate['id'], updated_at_utc=_utc()))
        features = _cached_npz(directory, 'features', cache_identity,
            lambda: extract_bank_features(directory/'bank/eeg.npy', batch_size=32))
        report = _cached_report(directory, 'report', cache_identity,
            lambda: _calculate_report(root, candidate, binding, conditions, features, bank))
        _require(report['checkpoint_sha256'] == candidate['checkpoint_sha256']
                 and report['bank_sha256'] == bank['eeg_sha256']
                 and report['epoch'] == candidate['epoch'] and report['arm'] == candidate['arm'],
                 'Cached report checkpoint differs')
        return dict(report, id=candidate['id'], checkpoint_selection=candidate['selection'],
                    previously_committed_samples=before['existing_committed_rows'])
    finally:
        model = None
        gc.collect(); torch.cuda.empty_cache()


def write_comparison(output, reports, candidates):
    parent.study._tables(output, reports)
    summary = _read(output/'comparison.json')
    summary.update(panel='500 inner-validation windows per checkpoint; identical conditions/noise and Euler100 FP32',
        experiment='requested_targeted_best_flow_and_terminal_with_control_terminal',
        planned_candidates=['base_epoch_032', *[c['id'] for c in candidates]],
        selection=[dict(id=c['id'], epoch=c['epoch'], criterion=c['selection'],
                        checkpoint_sha256=c['checkpoint_sha256']) for c in candidates],
        best_means='minimum inner-validation flow MSE, not best measured signal quality',
        automatic_scientific_selection=False)
    atomic_json(output/'comparison.json', summary)


def _completed(root, output, signature):
    path = output/'summary.json'
    if not path.exists():
        return None
    summary = _read(path)
    _require(summary['signature'] == signature and summary['status'] == 'completed', 'Add-on summary differs')
    for relative, digest in summary['artifact_sha256'].items():
        _require(_sha(parent.study._safe(root, relative)) == digest, 'Completed evaluation artifact changed')
    return summary


def run(root):
    from threadpoolctl import threadpool_limits
    root = Path(root).resolve()
    original = parent.study._safe(root, parent.OUTPUT)
    _require(original.is_dir(), 'Completed fine-tune directory is missing')
    output = parent.study._safe(root, OUTPUT)
    stopped = [False]

    def cancelled():
        return stopped[0]

    def stop(signum, frame):
        stopped[0] = True
        print('Stop requested; finish the current four-sample commit, then exit safely.', flush=True)

    previous = signal.signal(signal.SIGINT, stop)
    try:
        # This lock also excludes the original training/evaluation command.
        with _queue_lock(original), _queue_lock(output):
            print('Verifying completed training, selected weights and reusable evaluation chunks. No training.', flush=True)
            contract, binding = _prepare(root)
            signature = _manifest(root, output, contract)
            completed = _completed(root, output, signature)
            if completed is not None:
                print('All three requested checkpoint evaluations are complete and verified.', flush=True)
                return completed
            _require(shutil.disk_usage(root).free >= 1024**3, 'At least one GiB free required')
            parent._runtime_settings(binding['config'])
            conditions, normalization, initial = _conditions(root, binding)
            states = _audit_progress(root, contract, initial)
            # Preserve the existing rest budget across old/new command boundaries.
            cooling = CoolingBudget(original/'cooling.json', 3600, 600, cancelled=cancelled)
            print('Remaining estimate:', estimate_remaining(states, cooling.snapshot()), flush=True)
            try:
                with threadpool_limits(limits=4):
                    reports = [parent._baseline(root, output, binding, contract['parent_signature'])]
                    for candidate in contract['candidates']:
                        if cancelled():
                            raise KeyboardInterrupt
                        reports.append(evaluate_candidate(root, output, candidate, contract, binding, signature,
                            conditions, normalization, initial, cooling, cancelled))
                        write_comparison(output, reports, contract['candidates'])
                _verify(root, contract)
                cooling.finish()
                files = [p for p in output.rglob('*') if p.is_file()
                         and p.name not in ('summary.json', 'queue.lock', 'progress.json')]
                for candidate in contract['candidates']:
                    if candidate['legacy_cache']:
                        files.extend(p for p in (root/candidate['directory']).rglob('*') if p.is_file())
                summary = dict(status='completed', signature=signature, training_steps=0,
                    candidates=[c['id'] for c in contract['candidates']], samples_per_checkpoint=500,
                    evaluated_samples=1500, baseline_reused=True, test_accessed=False,
                    predictor_utility_evaluated=False, automatic_scientific_selection=False,
                    artifact_sha256={p.relative_to(root).as_posix():_sha(p) for p in files},
                    completed_at_utc=_utc())
                atomic_json(output/'summary.json', summary)
                atomic_json(output/'progress.json', dict(status='completed', signature=signature, updated_at_utc=_utc()))
                print(f'Completed. Comparison: {output / "comparison.csv"}', flush=True)
                return summary
            except BaseException as exc:
                atomic_json(output/'progress.json', dict(signature=signature,
                    status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                    error_type=type(exc).__name__, error=str(exc), updated_at_utc=_utc(),
                    resume='Rerun c_44 with the identical command; committed samples are preserved.'))
                raise
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous)
