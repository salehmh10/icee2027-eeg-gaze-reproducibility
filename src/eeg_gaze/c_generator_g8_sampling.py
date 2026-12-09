"""Explicit matched 500-case development panels for the three completed G8s.

Sampling only: no training, test access, metrics, automatic checkpoint selection,
or full TRAIN bank. Uses the historical validation conditions and common FP32
Euler100 waveform noise. Statistics for C are drawn from its frozen prior.
"""
from pathlib import Path
import shutil
import time

import numpy as np

from . import c_generator_g8_training as training
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_g6_sampling import checkpoint_file
from .c_generator_g6_training import _runtime_settings, _weight_digest, _atomic_npz
from .c_synthetic_banks import write_bank, original_units, _array_sha

VARIANTS = training.VARIANTS
OUTPUT = 'artifacts/c_generator_g8_sampling_v1/validation'
RECOVERY = 'artifacts/c_generator_g8_recovery_v1'
CODE = ('scripts/c_37_sample_g8.py', 'src/eeg_gaze/c_generator_g8_sampling.py',
        'src/eeg_gaze/c_generator_g6_sampling.py', 'src/eeg_gaze/c_generator_g7_sampling.py',
        'src/eeg_gaze/c_synthetic_banks.py', 'src/eeg_gaze/c_synthetic_g5_banks.py')


def output_path(root, variant, checkpoint):
    _require(variant in VARIANTS, 'Unknown G8 variant')
    return Path(root)/OUTPUT/variant/Path(checkpoint_file(checkpoint)).stem


def _validate_checkpoint(saved, variant, contract, signature, reference_sha, expected_epoch):
    _require(saved['signature'] == signature and saved['variant'] == variant
             and saved['epoch'] == expected_epoch and saved['base_epoch'] == 30
             and saved['reference_sha256'] == reference_sha
             and saved['architecture'] == contract['architecture']
             and saved['extension'] == contract['config']['variants'][variant]['extension']
             and saved['objective'] == 'conditional_linear_path_flow_matching',
             'G8 checkpoint metadata differs')
    stats = saved.get('statistics')
    _require((stats is not None) == (variant == 'g8_statistics'), 'Unexpected or missing statistical prior')
    if stats is not None:
        import torch
        _require(stats['feature_dimension'] == contract['config']['variants'][variant]['extension']['statistics_dim']
                 and stats['prior_config'] == contract['config']['statistics']['prior']
                 and stats['statistics_are_standardized'] is True
                 and stats['real_statistics_required_at_inference'] is False,
                 'Statistical inference protocol changed')
        _require(stats['feature_mean'].shape == stats['feature_scale'].shape == (stats['feature_dimension'],)
                 and bool(torch.isfinite(stats['feature_mean']).all())
                 and bool(torch.isfinite(stats['feature_scale']).all())
                 and bool((stats['feature_scale'] > 0).all()), 'Invalid frozen statistical scaling')


def _audit_trainings(root):
    """Verify completed originals and the separately signed C continuation."""
    config, current = training._prepare(root)
    paths = {v: training.OUTPUT if v != 'g8_statistics' else RECOVERY for v in VARIANTS}
    contracts, signatures, results, consumed = {}, {}, {}, {}
    ref = _read(root/training.PARENT/'feature_reference.json')['sha256']
    for directory in dict.fromkeys(paths.values()):
        manifest = _read(root/directory/'manifest.json')
        contract, signature = manifest['contract'], manifest['signature']
        _require(_signature(contract) == signature, 'G8 training manifest changed')
        if directory == training.OUTPUT:
            _require({k:v for k,v in contract.items() if k != 'runtime'} == current,
                     'Original G8 training binding differs')
        else:
            _require(contract['config'] == config
                     and contract['recovery']['parent_signature'] == signatures[training.OUTPUT],
                     'G8 continuation lineage differs')
            for key in ('architecture','geometry','normalization_sha256','source_archive_sha256','split_input_sha256'):
                _require(contract[key] == current[key], f'G8 continuation {key} differs')
        training._verify_bindings(root, contract)
        for relative, digest in contract['code_sha256'].items():
            _require(_sha(root/directory/'source_snapshot'/relative) == digest, 'Training snapshot changed')
        contracts[directory], signatures[directory] = contract, signature
        consumed[f'{directory}/manifest.json'] = _sha(root/directory/'manifest.json')
    for variant, directory in paths.items():
        result = training._completed(root/directory/variant, signatures[directory], ref)
        _require(result is not None, f'Complete {variant} before panel sampling')
        results[variant] = result
        consumed[f'{directory}/{variant}/result.json'] = _sha(root/directory/variant/'result.json')
    return paths, contracts, signatures, results, consumed, ref


def preflight(root, variant='all', checkpoint='best_flow.pt', *, hourly_rest=False):
    import torch
    from .c_generator_g6_sampling import preflight as g6_preflight
    root = Path(root).resolve()
    checkpoint = checkpoint_file(checkpoint)
    selected = list(VARIANTS) if variant == 'all' else [variant]
    _require(all(v in VARIANTS for v in selected), 'Unknown G8 variant')
    paths, contracts, signatures, results, consumed, ref = _audit_trainings(root)
    historical = g6_preflight(root, 'milestone_epoch_030.pt', mode='validation', hourly_rest=False)
    shared = dict(consumed, **historical['consumed_sha256'])
    candidates = []
    for name in selected:
        directory, result = paths[name], results[name]
        _require(checkpoint in result['artifact_sha256'], f'{name} did not retain {checkpoint}')
        relative = f'{directory}/{name}/{checkpoint}'
        digest = result['artifact_sha256'][checkpoint]
        _require(_sha(root/relative) == digest, 'G8 checkpoint hash differs')
        saved = torch.load(root/relative, map_location='cpu', weights_only=True)
        epoch = result['best_flow_epoch'] if checkpoint == 'best_flow.pt' else (
            result['completed_epochs'] if checkpoint == 'terminal.pt' else int(checkpoint[-6:-3]))
        trained = contracts[directory]
        _validate_checkpoint(saved, name, trained, signatures[directory], ref, epoch)
        for key in ('normalization_sha256','split_input_sha256'):
            _require(trained[key] == historical['training_contract'][key], 'Historical panel data binding differs')
        files = dict(shared, **{relative: digest})
        if name == 'g8_statistics':
            certificate_path = f'{directory}/statistics_prior/certificate.json'
            cert = _read(root/certificate_path)
            _require(saved['statistics']['certificate_sha256'] == result['prior_certificate_sha256'] == _sha(root/certificate_path)
                     and _weight_digest(saved['statistics']['prior_model']) == cert['weights_sha256'],
                     'Embedded frozen statistical prior differs')
            files[certificate_path] = _sha(root/certificate_path)
        candidates.append(dict(schema_version=1, variant=name, epoch=epoch,
            checkpoint=relative, checkpoint_alias=checkpoint, checkpoint_sha256=digest,
            training_contract=trained, training_signature=signatures[directory], reference_sha256=ref,
            source_conditions=historical['source_conditions'], mode='validation', count=500,
            sampling_steps=100, batch_size=4, precision='float32', sampler='flow_explicit_euler',
            initial_seed=20261111, expected_noise_sha256=historical['expected_noise_sha256'],
            statistics_seed=20261112 if name == 'g8_statistics' else None,
            statistics_rng='independent per fixed four-row chunk; seed + start; one draw per trajectory',
            real_statistics_used_as_condition=False, signal_clipping=False,
            hourly_rest=bool(hourly_rest), consumed_sha256=files,
            code_sha256={p:_sha(root/p) for p in CODE},
            checkpoint_selection='explicit caller alias; best_flow is not a scientific quality winner',
            optimizer_updates=0, test_accessed=False, metrics_evaluated=False))
        del saved
    return candidates


def _sample_batch(model, prior, noise, gaze, ids, *, start, statistics_seed=20261112, steps=100):
    import torch
    from .c_generator_g5_model import flow_sample
    from .c_generator_g8_statistics import sample_statistics_g8
    if prior is None:
        return flow_sample(model, noise, gaze, ids, steps=steps)
    generator = torch.Generator(device=noise.device).manual_seed(statistics_seed + start)
    return sample_statistics_g8(model, prior, noise, gaze, ids, generator=generator, steps=steps)


def _load_models(root, contract, subject_count):
    import torch
    from .c_generator_pilot import _geometry
    from .c_generator_g8_model import build_g8
    from .c_generator_g8_statistics import build_statistics_g8, build_statistics_prior
    trained = contract['training_contract']
    points, _ = _geometry(root, trained['geometry'])
    geometry = torch.as_tensor(points, dtype=torch.float32)
    saved = torch.load(root/contract['checkpoint'], map_location='cpu', weights_only=True)
    _validate_checkpoint(saved, contract['variant'], trained, contract['training_signature'],
                         contract['reference_sha256'], contract['epoch'])
    extension = saved['extension']
    if contract['variant'] == 'g8_statistics':
        model = build_statistics_g8(subject_count, {**trained['architecture'], **extension}, electrode_coordinates=geometry)
        stats = saved['statistics']
        prior = build_statistics_prior(subject_count, stats['feature_dimension'], stats['prior_config'])
        prior.load_state_dict(stats['prior_model'], strict=True)
        prior = prior.to(device='cuda', dtype=torch.float32).eval().requires_grad_(False)
    else:
        model = build_g8(subject_count, contract['variant'], trained['architecture'],
                         electrode_coordinates=geometry, extension=extension)
        prior = None
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device='cuda', dtype=torch.float32).eval().requires_grad_(False), prior


def _verify_completed(destination, signature):
    path = destination/'summary.json'
    if not path.exists():
        return None
    result = _read(path)
    _require(result['status'] == 'completed' and result['signature'] == signature, 'Completed sampling identity differs')
    for relative, digest in result['artifact_sha256'].items():
        target = (destination/relative).resolve()
        _require(target.is_relative_to(destination.resolve()) and _sha(target) == digest, 'Completed sampling artifact changed')
    return result


def _verify_inputs(root, contract):
    training._verify_bindings(root, contract['training_contract'])
    for relative, digest in {**contract['code_sha256'], **contract['consumed_sha256']}.items():
        _require(_sha(root/relative) == digest, f'Sampling input changed: {relative}')


def _run_one(root, contract, conditions, normalization, initial, cooling):
    import torch
    destination = output_path(root, contract['variant'], contract['checkpoint_alias'])
    signature = _signature(contract)
    with _queue_lock(destination):
        manifest = destination/'manifest.json'
        if manifest.exists():
            _require(_read(manifest) == dict(signature=signature, contract=contract), 'Sampling contract changed')
        else:
            _require({p.name for p in destination.iterdir()} == {'queue.lock'}, 'Unbound sampling output')
            for relative in CODE:
                target = destination/'source_snapshot'/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root/relative, target)
            atomic_json(manifest, dict(signature=signature, contract=contract))
        for relative, digest in contract['code_sha256'].items():
            _require(_sha(destination/'source_snapshot'/relative) == digest, 'Sampling source snapshot changed')
        done = _verify_completed(destination, signature)
        if done:
            print(f'{contract["variant"]}: already complete; skipping.', flush=True)
            return done
        labels, label_meta = destination/'conditions.npz', destination/'conditions.json'
        if label_meta.exists():
            _require(_read(label_meta) == dict(signature=signature, sha256=_sha(labels)), 'Output conditions changed')
        else:
            _atomic_npz(labels, conditions)
            atomic_json(label_meta, dict(signature=signature, sha256=_sha(labels)))
        model = prior = None
        last_log = time.monotonic()

        def make_batch(start, end):
            nonlocal model, prior
            if model is None:
                model, prior = _load_models(root, contract, len(normalization['subject_to_index']))
            torch.cuda.synchronize()
            began = time.monotonic()
            noise = initial[start:end]
            with torch.inference_mode():
                generated = _sample_batch(model, prior, torch.from_numpy(noise).to('cuda'),
                    torch.as_tensor(conditions['xy_normalized'][start:end], dtype=torch.float32, device='cuda'),
                    torch.as_tensor(conditions['subject_index'][start:end], dtype=torch.long, device='cuda'),
                    start=start, statistics_seed=contract['statistics_seed'], steps=contract['sampling_steps'])
            torch.cuda.synchronize()
            return original_units(generated.cpu().numpy(), normalization), time.monotonic()-began, _array_sha(noise)

        def progress(done, cached, fresh_rows, fresh_seconds):
            nonlocal last_log
            if cooling is not None and not cached:
                cooling.flush()
            if done == 500 or time.monotonic()-last_log >= 30:
                remaining = (500-done)*fresh_seconds/fresh_rows if fresh_rows else None
                atomic_json(destination/'progress.json', dict(signature=signature, saved_samples=done,
                    count=500, estimated_remaining_compute_seconds=remaining, updated_at_utc=_utc()))
                suffix = '' if remaining is None else f'; remaining ~{remaining/60:.1f} min'
                print(f'{contract["variant"]}: {done}/500 saved{suffix}', flush=True)
                last_log = time.monotonic()
        try:
            bank = write_bank(destination/'bank', identity=dict(signature=signature, variant=contract['variant'], epoch=contract['epoch']),
                count=500, batch_size=4, make_batch=make_batch, progress=progress,
                before_batch=cooling.check if cooling else None)
            _verify_inputs(root, contract)
            files = ['bank/eeg.npy','bank/bank.json','bank/result.json','conditions.npz','conditions.json']
            result = dict(status='completed', signature=signature, variant=contract['variant'], epoch=contract['epoch'],
                count=500, mode='inner_validation_development', bank=bank, output=str(destination),
                optimizer_updates=0, metrics_evaluated=False, test_accessed=False,
                real_statistics_used_as_condition=False, automatic_winner_selection=False,
                artifact_sha256={p:_sha(destination/p) for p in files}, completed_at_utc=_utc())
            atomic_json(destination/'summary.json', result)
            return result
        finally:
            if cooling:
                cooling.flush()
            del model, prior
            torch.cuda.empty_cache()


def readiness(root, variant='all', checkpoint='best_flow.pt', *, hourly_rest=False):
    from .c_generator_pilot import _runtime_identity
    contracts = preflight(root, variant, checkpoint, hourly_rest=hourly_rest)
    runtime = _runtime_identity('cuda')
    _require(all(c['training_contract']['runtime'] == runtime for c in contracts), 'Sampling runtime differs')
    free = shutil.disk_usage(root).free
    required = len(contracts)*500*128*500*4 + 1024**3
    return dict(status='ready' if free >= required else 'needs_disk_space', samples_per_model=500,
        total_samples=500*len(contracts), candidates=[dict(variant=c['variant'], epoch=c['epoch'],
            output=str(output_path(root,c['variant'],checkpoint))) for c in contracts],
        sampling_steps=100, precision='float32', free_bytes=free, required_free_bytes=required,
        generated_samples=0, real_eeg_rows_read=0, optimizer_updates=0, metrics_evaluated=False)


def run(root, variant='all', checkpoint='best_flow.pt', *, hourly_rest=False):
    import torch
    from .c_generator_g7_sampling import _load_conditions
    from .c_generator_pilot import _runtime_identity
    root = Path(root).resolve()
    contracts = preflight(root, variant, checkpoint, hourly_rest=hourly_rest)
    _require(shutil.disk_usage(root).free >= len(contracts)*500*128*500*4 + 1024**3, 'Insufficient sampling disk space')
    _runtime_settings(contracts[0]['training_contract']['config'])
    runtime = _runtime_identity('cuda')
    _require(all(c['training_contract']['runtime'] == runtime for c in contracts), 'Sampling runtime differs')
    with _queue_lock(root/OUTPUT):
        conditions, normalization = _load_conditions(root, contracts[0])
        initial = torch.randn((500,128,500), generator=torch.Generator('cpu').manual_seed(20261111)).numpy()
        _require(all(_array_sha(initial) == c['expected_noise_sha256'] for c in contracts), 'Historical common noise changed')
        cooling = CoolingBudget(root/OUTPUT/'cooling.json') if hourly_rest else None
        results = []
        try:
            for contract in contracts:
                print(f'{contract["variant"]}: epoch {contract["epoch"]}, 500 samples, FP32 Euler100.', flush=True)
                results.append(_run_one(root, contract, conditions, normalization, initial, cooling))
            if cooling:
                cooling.finish()
            return results
        finally:
            if cooling:
                cooling.flush()
