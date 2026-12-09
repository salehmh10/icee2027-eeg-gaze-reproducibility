"""Inference-only conditioning audit of the seven production checkpoints.

Uses cached generator validation signals and existing real-only predictors.
Never opens the raw EEG archive or any test array. Existing source/checkpoint
files remain read-only. Batch caches bind all inputs and allow interruption.
"""
from __future__ import annotations

import csv
import gc
import math
from pathlib import Path
import shutil
import time

import numpy as np

from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _queue_lock, _read, _sha, _signature, _utc
from .c_generator_validation import _cached_npz, _original
from .c_conditioning_metrics import (
    require, finite, condition_permutations, row_noise, make_noisy_pair, paired_losses,
    denoising_summary, choose_grid, decoder_masks, compact_features,
    sweep_summary, sweep_prediction_summary, cluster_summary, identity_profile_summary,
)

CONFIG = 'configs/c_conditioning_audit_v1.json'
OUTPUT = 'artifacts/c_conditioning_audit_v1'
PREVIOUS = 'artifacts/c_generator_validation_v1'
RATIOS = 'artifacts/c_ratio_utility_v1'
BANKS = ('artifacts/c_synthetic_banks_v1/n13793', 'artifacts/c_synthetic_g5_banks_v1/n13793')
CODE = (CONFIG, 'scripts/c_21_audit_conditioning.py',
        'src/eeg_gaze/c_conditioning_audit.py', 'src/eeg_gaze/c_conditioning_metrics.py',
        'src/eeg_gaze/c_conditioning_report.py')
DEPENDENCIES = (
    'src/eeg_gaze/c_generator_control.py', 'src/eeg_gaze/c_generator_training.py',
    'src/eeg_gaze/c_generator_validation.py', 'src/eeg_gaze/c_generator_validation_metrics.py',
    'src/eeg_gaze/c_generator_g4_validation.py', 'src/eeg_gaze/c_generator_g5_validation.py',
    'src/eeg_gaze/c_generator_pilot.py', 'src/eeg_gaze/c_generator_quality.py',
    'src/eeg_gaze/paper_cnns.py', 'src/eeg_gaze/part_b_models.py',
    'src/eeg_gaze/research_final_metrics.py', 'src/eeg_gaze/research_ensemble_scoring.py',
)


def safe_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root), f'Path escaped project: {relative}')
    return path


def _validate_config(c):
    require(c['schema_version'] == 1 and c['batch_size'] == 4 and c['cpu_threads'] == 4,
            'Expected FP32 batch4/thread4 audit')
    require(c['denoising_noise_levels'] == [.1, .5, .9] and c['denoising_repeats'] == 2
            and c['grid_axis_fractions'] == [0., .5, 1.] and len(c['grid_seeds']) == 2
            and len(set(c['grid_seeds'])) == 2 and c['bootstrap'] == 1999,
            'Audit panel/repetition policy changed')
    require(c['predictors'] == ['pyramidal_cnn', 'sf_raw'] and c['predictor_arm'] == 'real_only_r30'
            and c['training_steps'] == 0 and c['precision'] == 'float32', 'Invalid audit scope')
    require(all(type(x) is int and x >= 0 for x in [c['seed'], *c['grid_seeds']]), 'Invalid seeds')
    require(len(c['candidate_ids']) == len(set(c['candidate_ids'])) == 7, 'Expected seven production weights')


def preflight(root, *, hourly_rest=False):
    """Hash opaque inputs/read metadata only; no weights, signal rows or CUDA."""
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    _validate_config(config)
    consumed = {}

    def bind(relative, expected=None):
        path = safe_path(root, relative)
        if relative not in consumed:
            before = path.stat()
            consumed[relative] = _sha(path)
            after = path.stat()
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                    f'Input changed while hashing: {relative}')
        require(expected is None or consumed[relative] == expected, f'Frozen input changed: {relative}')
        return consumed[relative]

    manifests, summaries = {}, {}

    def completed(directory):
        if directory not in manifests:
            bind(directory + '/manifest.json')
            bind(directory + '/summary.json')
            m, s = _read(root / directory / 'manifest.json'), _read(root / directory / 'summary.json')
            require(_signature(m['contract']) == m['signature'] == s['signature']
                    and s['status'] == 'completed', f'Incomplete/inconsistent source: {directory}')
            manifests[directory], summaries[directory] = m, s
        return manifests[directory], summaries[directory]

    def cache(directory, stem):
        m, s = completed(directory)
        for suffix in ('.json', '.npz'):
            name = stem + suffix
            bind(directory + '/' + name, s['artifact_sha256'][name])
        meta = _read(root / directory / (stem + '.json'))
        require(meta['identity'] == dict(signature=m['signature'], role=stem)
                and meta['sha256'] == consumed[directory + '/' + stem + '.npz'], 'Invalid cache provenance')
        return directory + '/' + stem + '.npz'

    original, _ = completed(PREVIOUS)
    panel_meta = original['contract']['panel']
    require(len(panel_meta['source_indices']) == 500 and len(panel_meta['subject_to_index']) == 20,
            'Expected frozen20-person/25-cell panel')
    real_path, reference_path = cache(PREVIOUS, 'real_panel'), cache(PREVIOUS, 'real_reference_panel')
    norm_path = 'artifacts/c_generator_normalization_v1/normalization.json'
    bind(norm_path, original['contract']['normalization_sha256'])
    normalization = _read(root / norm_path)
    require(normalization['subject_to_index'] == panel_meta['subject_to_index'], 'Normalization ID map differs')
    for relative, digest in original['contract']['split_input_sha256'].items():
        bind(relative, digest)
    assignments_path = 'artifacts/c_generator_split_v1/assignments.csv'
    assignments = list(csv.DictReader((root / assignments_path).open(encoding='utf-8')))
    by_source = {int(row['sample_index']): row for row in assignments}
    require(len(by_source) == len(assignments), 'Duplicate split assignment')
    inverse = {int(i): name for name, i in panel_meta['subject_to_index'].items()}
    for key in ('source_indices', 'reference_source_indices'):
        for i, source in enumerate(panel_meta[key]):
            row = by_source[source]
            require(row['inner_split'] == 'validation'
                    and row['subject_id'] == inverse[panel_meta['subject_indices'][i]],
                    'Audit panel includes a non-validation row or wrong identity')

    candidates = []
    training = {}
    for bank_dir in BANKS:
        bank_manifest, bank_summary = completed(bank_dir)
        bc = bank_manifest['contract']
        require(bc['parent_contract']['normalization_sha256'] == consumed[norm_path]
                and bc['parent_contract']['panel'] == panel_meta, 'Production panel/normalization differs')
        for selected in bc['candidates']:
            c = dict(selected)
            training_dir = str(Path(c['path']).parent.parent).replace('\\', '/')
            tm, _ = completed(training_dir)
            trained = tm['contract']
            require(trained['normalization_sha256'] == consumed[norm_path]
                    and trained['source_archive_sha256'] == original['contract']['source_archive_sha256']
                    and trained['split_input_sha256'] == original['contract']['split_input_sha256'],
                    'Generator training data binding differs')
            training[training_dir] = tm
            bind(c['path'], c['sha256'])
            result_path = str(Path(c['path']).parent / 'result.json').replace('\\', '/')
            bind(result_path)
            result = _read(root / result_path)
            recorded = {**result.get('checkpoint_sha256', {}), **result.get('artifact_sha256', {})}
            require(result['status'] == 'completed' and result['signature'] == tm['signature']
                    and recorded[c['file']] == c['sha256'], 'Selected checkpoint is not a completed training artifact')
            c['training_directory'] = training_dir
            c['training_signature'] = tm['signature']
            if c['model'] in ('g1', 'g2'):
                directory, stem = PREVIOUS, f'{c["model"]}_epoch_{c["epoch"]:03d}/generated'
                history = next(x for x in summaries[PREVIOUS]['candidates']
                               if x['model'] == c['model'] and x['epoch'] == c['epoch'])
            elif c['model'] == 'g3':
                directory, stem = 'artifacts/c_generator_sampler_check_v1', 'generated_250'
                _, s = completed(directory)
                history = dict(s['comparison'], checkpoint_sha256=s['checkpoint']['sha256'])
            else:
                directory = ('artifacts/c_generator_g4_validation_v1' if c['model'] == 'g4'
                             else 'artifacts/c_generator_g5_validation_v1')
                stem = c['id'] + '/generated'
                _, s = completed(directory)
                history = next(x for x in s['candidates'] if x['id'] == c['id'])
            c['cached_panel_path'] = cache(directory, stem)
            require(history['checkpoint_sha256'] == c['sha256'], 'Validation cache uses different weights')
            vc = manifests[directory]['contract']
            if directory != PREVIOUS:
                require(vc['parent_contract']['panel'] == panel_meta, 'Cached condition panel differs')
            seconds = float(c['historical_seconds_per_500'])
            require(math.isfinite(seconds) and seconds > 0, 'Invalid historical timing')
            candidates.append(c)
    indexed = {c['id']: c for c in candidates}
    require(set(indexed) == set(config['candidate_ids']), 'Production checkpoint shortlist differs')
    candidates = [indexed[key] for key in config['candidate_ids']]
    for directory, m in training.items():
        for relative, digest in m['contract']['code_sha256'].items():
            bind(relative, digest)
        geometry = m['contract'].get('geometry')
        if geometry:
            bind(geometry['path'], geometry['sha256'])

    bm, bs = completed(BANKS[0])
    for name in ('conditions.npz', 'conditions.json'):
        bind(BANKS[0] + '/' + name, bs['artifact_sha256'][name])
    condition_path = BANKS[0] + '/conditions.npz'
    condition_meta = _read(root / BANKS[0] / 'conditions.json')
    require(condition_meta['sha256'] == consumed[condition_path]
            and condition_meta['identity']['signature'] == bm['signature'], 'TRAIN condition cache changed')

    ratio_manifest, ratio_summary = completed(RATIOS)
    ratio = ratio_manifest['contract']
    bind(RATIOS + '/selection.json', ratio_summary['artifact_sha256']['selection.json'])
    selection = _read(root / RATIOS / 'selection.json')
    require(selection == ratio['selection'] and _signature(selection) == ratio['selection_sha256'],
            'Predictor selection differs from its completed contract')
    split_path = 'artifacts/a0_20261022/split_indices.npz'
    # Only the small TRAIN index member is read; no signal archive is opened.
    bind(split_path, ratio['consumed_sha256'][split_path])
    with np.load(root / split_path, allow_pickle=False) as index_file:
        outer_train = index_file['train']
    require(set(map(int, outer_train)) == set(by_source), 'Outer TRAIN/assignment universe mismatch')
    selected_rows = np.asarray(selection['fractions']['r30']['real_rows'], dtype=np.int64)
    require(len(selected_rows) == len(np.unique(selected_rows)) == 4138
            and np.all((selected_rows >= 0) & (selected_rows < len(outer_train))), 'Invalid real30 selection')
    train_sources = outer_train[selected_rows]
    masks = decoder_masks(panel_meta['source_indices'], panel_meta['reference_source_indices'], train_sources,
                          {key: row['group_id'] for key, row in by_source.items()})
    predictors = []
    for name in config['predictors']:
        directory = f'{RATIOS}/runs/{name}/{config["predictor_arm"]}'
        bind(directory + '/report.json', ratio_summary['artifact_sha256'][f'runs/{name}/real_only_r30/report.json'])
        report = _read(root / directory / 'report.json')
        binding, caller = report['binding'], report['binding']['caller']
        require(report['status'] == 'completed' and report['predictor'] == name
                and caller['signature'] == ratio_manifest['signature']
                and caller['arm'] == 'real_only_r30' and caller['train_count'] == 4138
                and caller['selection_sha256'] == ratio['selection_sha256']
                and caller['source_archive_sha256'] == original['contract']['source_archive_sha256']
                and binding['settings']['preprocessing'] == 'raw'
                and report['transform'] == dict(mode='raw', fitted=False), 'Invalid real-only predictor provenance')
        checkpoint = directory + '/selected.pt'
        bind(checkpoint, report['artifact_sha256']['selected.pt'])
        predictors.append(dict(name=name, path=checkpoint, sha256=consumed[checkpoint],
            report_path=directory + '/report.json', epoch=report['selected_epoch']))
    for relative in (*CODE, *DEPENDENCIES):
        bind(relative)
    grid_count = 20 * len(config['grid_axis_fractions']) ** 2 * len(config['grid_seeds'])
    estimates = []
    for c in candidates:
        seconds = c['historical_seconds_per_500']
        # Every loss arm is a single forward pass, versus sampling_steps per generated row.
        losses = seconds * (config['denoising_repeats'] * len(config['denoising_noise_levels']) * 3) / c['sampling_steps']
        estimates.append(dict(candidate=c['id'], grid_generation_seconds=seconds * grid_count / 500,
                              paired_denoising_seconds=losses))
    core = sum(x['grid_generation_seconds'] + x['paired_denoising_seconds'] for x in estimates)
    low, high = core * 1.1 + 300, core * 1.4 + 600
    with_rest = lambda sec: sec + (max(0, math.ceil(sec / 3600) - 1) * 600 if hourly_rest else 0)
    return dict(schema_version=1, config=config, candidates=candidates, predictors=predictors,
        training=training, panel=panel_meta, real_panel_path=real_path, real_reference_path=reference_path,
        normalization_path=norm_path, conditions_path=condition_path,
        predictor_masks={key: mask.tolist() for key, mask in masks.items()},
        predictor_train_source_indices=train_sources.tolist(),
        predictor_mask_counts={key: int(mask.sum()) for key, mask in masks.items()},
        component_ids=[by_source[i]['component_id'] for i in panel_meta['source_indices']],
        geometry=ratio['geometry'], consumed_sha256=consumed,
        cooling=dict(enabled=bool(hourly_rest), work_seconds=3600, rest_seconds=600),
        estimate=dict(by_candidate=estimates, generation_and_denoising_seconds=core,
            active_minutes_range=[low / 60, high / 60], wall_minutes_range=[with_rest(low)/60, with_rest(high)/60],
            new_samples_per_candidate=grid_count, new_samples_total=grid_count * len(candidates),
            existing_samples_reused=500 * len(candidates), additional_disk_gib_upper=1.2,
            basis='Historical RTX3070 laptop FP32 batch4 timings; no new timing run'),
        scope=dict(training_steps=0, raw_archive_opened=False, test_arrays_accessed=False,
            final_test_claim=False, independent_recording_claim=False,
            note='Known-person generator validation. Predictor row-heldout and stricter block-heldout masks reported.'))


def load_arrays(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def validate_panel(panel, meta, *, reference=False):
    key = 'reference_source_indices' if reference else 'source_indices'
    require(panel['eeg'].shape == (500, 128, 500) and panel['eeg'].dtype == np.float32
            and panel['xy'].shape == (500, 2) and panel['xy'].dtype == np.float32,
            'Invalid normalized validation panel')
    finite(panel['eeg'], 'panel EEG'); finite(panel['xy'], 'panel gaze')
    require(panel['source_index'].tolist() == meta[key]
            and panel['subject_index'].tolist() == meta['subject_indices'], 'Panel row alignment changed')


def load_generator(root, c, contract, device='cuda'):
    import torch
    from .c_generator_pilot import _geometry
    m = contract['training'][c['training_directory']]
    trained = m['contract']
    require(_sha(root / c['path']) == c['sha256'], 'Checkpoint changed before loading')
    saved = torch.load(root / c['path'], map_location='cpu', weights_only=True)
    require(saved['signature'] == m['signature'] and saved['epoch'] == c['epoch'], 'Checkpoint payload differs')
    family = 'flow' if c['model'].startswith('g5') else 'diffusion'
    architecture = trained['architecture'] if family == 'flow' else trained['architectures'][c['model']]
    coordinates = None
    if architecture.get('use_geometry'):
        points, _ = _geometry(root, trained['geometry'])
        coordinates = torch.as_tensor(points, dtype=torch.float32)
    n = len(contract['panel']['subject_to_index'])
    if family == 'flow':
        from .c_generator_g5_model import build_g5
        require(saved['variant'] == c['model'] and saved['reference_sha256'] == c['reference_sha256']
                and saved['architecture'] == architecture
                and saved['objective'] == 'conditional_linear_path_flow_matching', 'Flow binding differs')
        model = build_g5(n, architecture, electrode_coordinates=coordinates)
    elif c['model'] == 'g4':
        from .c_generator_g4_model import build_g4
        model = build_g4(n, architecture, electrode_coordinates=coordinates)
    else:
        from .c_generator_models import build_generator
        model = build_generator(c['model'], n, architecture, electrode_coordinates=coordinates)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model.requires_grad_(False)
    return model.to(device=device, dtype=torch.float32).eval()


def _denoising(model, c, panel, contract, directory, signature, tick, device):
    import torch
    from .c_generator_pilot import cosine_alpha_bar
    config = contract['config']
    family = 'flow' if c['model'].startswith('g5') else 'diffusion'
    schedule = cosine_alpha_bar(device) if family == 'diffusion' else None
    all_losses = []
    for repeat in range(config['denoising_repeats']):
        wrong_rows, wrong_subjects = condition_permutations(panel['subject_index'],
            contract['panel']['stimulus_indices'], config['seed'] + repeat)
        level_losses = []
        for level_index, level in enumerate(config['denoising_noise_levels']):
            chunks = []
            for start in range(0, 500, 64):
                end = min(500, start + 64)
                def build():
                    parts = []
                    for a in range(start, end, config['batch_size']):
                        tick()
                        b = min(end, a + config['batch_size'])
                        clean = torch.as_tensor(panel['eeg'][a:b], device=device)
                        noise = torch.as_tensor(row_noise(config['seed'], repeat, level_index, range(a, b)), device=device)
                        noisy, target, t = make_noisy_pair(clean, noise, family=family, level=level, alpha_bar=schedule)
                        values = paired_losses(model, noisy, target, t,
                            torch.as_tensor(panel['xy'][a:b], device=device),
                            torch.as_tensor(panel['subject_index'][a:b], device=device),
                            torch.as_tensor(panel['xy'][wrong_rows[a:b]], device=device),
                            torch.as_tensor(wrong_subjects[a:b], device=device))
                        parts.append(values)
                    return dict(losses=np.concatenate(parts))
                name = f'r{repeat}_l{level_index}_{start:04d}'
                part = _cached_npz(directory / 'loss_batches', name,
                    dict(signature=signature, candidate=c['id'], phase='paired_denoising', chunk=name), build)
                require(part['losses'].shape == (end-start, 3), 'Invalid cached paired losses')
                chunks.append(part['losses'])
            level_losses.append(np.concatenate(chunks))
            print(f'{c["id"]}: paired loss repeat{repeat+1}/2 level{level:g} complete', flush=True)
        all_losses.append(np.stack(level_losses))
    return np.stack(all_losses)


def _grid_generate(model, c, grid, contract, directory, signature, tick, device):
    from .c_generator_g4_validation import sample_ddim_batch
    from .c_generator_g5_validation import sample_flow_batch
    from .c_generator_pilot import cosine_alpha_bar
    config = contract['config']
    people, points = len(contract['panel']['subject_to_index']), len(grid['xy'])
    count = 2 * people * points
    subjects = np.tile(np.repeat(np.arange(people), points), 2).astype(np.int64)
    gazes = np.tile(grid['xy'], (2 * people, 1))
    draws = np.repeat(np.arange(2), people * points)
    noises = np.stack([np.random.default_rng(seed).standard_normal((128, 500), dtype=np.float32)
                       for seed in config['grid_seeds']])
    flow = c['model'].startswith('g5')
    schedule = None if flow else cosine_alpha_bar(device)
    chunks, began, fresh_seconds, fresh_rows = [], time.monotonic(), 0., 0
    for start in range(0, count, config['batch_size']):
        end = min(count, start + config['batch_size'])
        name = f'batch_{start:04d}'
        fresh = False
        def build():
            nonlocal fresh
            tick()
            fresh = True
            started = time.monotonic()
            kwargs = dict(initial=noises[draws[start:end]], gaze=gazes[start:end],
                          subjects=subjects[start:end], device=device, sampling_steps=c['sampling_steps'])
            eeg = sample_flow_batch(model, **kwargs) if flow else sample_ddim_batch(model, alpha_bar=schedule, **kwargs)
            require(eeg.shape == (end-start, 128, 500), 'Invalid generated grid batch')
            finite(eeg, 'generated grid EEG')
            return dict(eeg=eeg, seconds=np.array(time.monotonic()-started))
        part = _cached_npz(directory / 'grid_batches', name,
            dict(signature=signature, candidate=c['id'], phase='common_noise_grid', start=start, end=end), build)
        chunks.append(part['eeg'])
        if fresh:
            fresh_seconds += float(part['seconds']); fresh_rows += end-start
        if end == count or time.monotonic()-began >= 30:
            remain = (count-end)*fresh_seconds/fresh_rows/60 if fresh_rows else None
            print(f'{c["id"]}: grid {end}/{count}, remaining~{remain:.1f}min' if remain is not None
                  else f'{c["id"]}: grid {end}/{count} cached', flush=True)
            atomic_json(directory / 'progress.json', dict(saved_grid_rows=end, total_grid_rows=count,
                        estimated_remaining_minutes=remain, updated_at_utc=_utc()))
            began = time.monotonic()
    return np.concatenate(chunks)


def load_predictor_weights(path):
    """The frozen ratio checkpoints contain NumPy Unicode subject scalars.

    Match the existing c_14 compatibility wrapper, scoped to this load; never
    switch to unrestricted pickle or persist a process-wide allowlist.
    """
    import torch
    with torch.serialization.safe_globals([
        np._core.multiarray.scalar, np.dtype, type(np.dtype('U1')),
    ]):
        return torch.load(path, map_location='cpu', weights_only=True)


def _load_predictor(root, spec, device):
    import torch
    require(_sha(root / spec['path']) == spec['sha256'], 'Predictor checkpoint changed')
    record = _read(root / spec['report_path'])
    saved = load_predictor_weights(root / spec['path'])
    require(saved['binding'] == record['binding'] and saved['epoch'] == spec['epoch'], 'Predictor payload differs')
    if spec['name'] == 'pyramidal_cnn':
        from .paper_cnns import build_cnn
        model = build_cnn('pyramidal_cnn')
    else:
        from .part_b_models import build_model
        model = build_model('spatial_filter_cnn', channels=128, time_samples=500)
    model.load_state_dict(saved['model'], strict=True)
    model.requires_grad_(False)
    return model.to(device=device, dtype=torch.float32).eval()


def predict_raw(model, name, eeg, normalization, *, device, tick=lambda: None):
    """Invert generator normalization exactly once; predictors expect raw units."""
    import torch
    parts = []
    with torch.inference_mode(), torch.autocast(device_type=device.split(':')[0], enabled=False):
        for start in range(0, len(eeg), 32):
            tick()
            raw = _original(eeg[start:start+32], normalization).astype(np.float32)
            finite(raw, 'predictor raw-unit input')
            x = torch.as_tensor(raw, device=device)
            out = model(x.unsqueeze(1)) if name == 'pyramidal_cnn' else model(x)['xy']
            require(out.shape == (len(raw), 2) and bool(torch.isfinite(out).all()), 'Invalid pixel predictions')
            parts.append(out.cpu().numpy())
    return np.concatenate(parts)


def _features(eeg, norm, tick):
    parts = []
    for start in range(0, len(eeg), 32):
        tick()
        parts.append(compact_features(_original(eeg[start:start+32], norm)))
    return np.concatenate(parts)


def _decode_report(predicted, target, subjects, mask, geometry):
    from .research_final_metrics import score_final_prediction
    use = np.asarray(mask, dtype=bool)
    count = int(use.sum())
    result = dict(count=count, subject_count=len(np.unique(np.asarray(subjects)[use])))
    result['metrics'] = (score_final_prediction(predicted[use], target[use], np.asarray(subjects)[use].tolist(),
                         pixels_per_mm=2., geometry=geometry) if count >= 2 else None)
    return result


def _predict_candidate(root, c, cached_eeg, grid_eeg, panel, reference, norm, grid,
                       contract, output, directory, signature, tick, device):
    import torch
    target = panel['xy'].astype(np.float64) * norm['xy_std'] + norm['xy_mean']
    reference_target = reference['xy'].astype(np.float64) * norm['xy_std'] + norm['xy_mean']
    names = {i: s for s, i in contract['panel']['subject_to_index'].items()}
    subjects = [names[int(s)] for s in panel['subject_index']]
    wrong_rows, _ = condition_permutations(panel['subject_index'], contract['panel']['stimulus_indices'],
                                          contract['config']['seed'] + 100)
    masks = {k: np.asarray(v, dtype=bool) for k, v in contract['predictor_masks'].items()}
    reports = []
    for spec in contract['predictors']:
        model = None
        def predict(eeg):
            nonlocal model
            if model is None:
                model = _load_predictor(root, spec, device)
            return dict(xy=predict_raw(model, spec['name'], eeg, norm, device=device, tick=tick))
        try:
            real = _cached_npz(output / 'real_predictions', spec['name'],
                dict(signature=signature, role='real_decoder', predictor=spec['name']), lambda: predict(panel['eeg']))['xy']
            ref = _cached_npz(output / 'real_predictions', spec['name'] + '_reference',
                dict(signature=signature, role='real_reference_decoder', predictor=spec['name']),
                lambda: predict(reference['eeg']))['xy']
            fake = _cached_npz(directory, spec['name'] + '_cached_predictions',
                dict(signature=signature, role='cached_decoder', predictor=spec['name'], candidate=c['id']),
                lambda: predict(cached_eeg))['xy']
            sweep = _cached_npz(directory, spec['name'] + '_grid_predictions',
                dict(signature=signature, role='grid_decoder', predictor=spec['name'], candidate=c['id']),
                lambda: predict(grid_eeg))['xy']
        finally:
            del model
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
        scopes = {}
        for kind in ('row_heldout', 'block_heldout'):
            mask = masks['panel_' + kind]
            scopes[kind] = dict(
                real=_decode_report(real, target, subjects, mask, contract['geometry']),
                synthetic=_decode_report(fake, target, subjects, mask, contract['geometry']),
                real_reference=_decode_report(ref, reference_target, subjects, masks['reference_' + kind], contract['geometry']),
                synthetic_wrong_gaze=_decode_report(fake, target[wrong_rows], subjects, mask, contract['geometry']))
            if mask.sum() >= 2:
                correct = np.sum((fake-target)**2, axis=1) / 4
                swapped = np.sum((fake-target[wrong_rows])**2, axis=1) / 4
                scopes[kind]['label_permutation_delta_squared_distance_mm2'] = cluster_summary(
                    (swapped-correct)[mask], np.asarray(contract['component_ids'])[mask],
                    seed=contract['config']['seed'], bootstrap=contract['config']['bootstrap'])
        shaped = sweep.reshape(2, 20, len(grid['xy']), 2)
        grid_names = [names[s] for _ in range(2) for s in range(20) for _ in range(len(grid['xy']))]
        grid_targets = np.tile(grid['xy_pixels'], (40, 1))
        reports.append(dict(predictor=spec['name'], predictor_epoch=spec['epoch'], scopes=scopes,
            grid_accuracy=_decode_report(sweep, grid_targets, grid_names, np.ones(len(sweep), bool), contract['geometry']),
            grid_response=sweep_prediction_summary(shaped, grid['xy_pixels'], grid['edges']),
            limitations=['Row-heldout does not imply independent recording or unseen subject.',
                'Block-heldout subset can be small and unbalanced; sample/subject counts are reported.',
                'Real30 evaluators have limited accuracy; this is conditional fidelity, not downstream TSTR.']))
    return reports


def run(root, *, hourly_rest=False):
    import torch
    from importlib.metadata import version
    from threadpoolctl import threadpool_limits
    from .c_generator_pilot import _runtime_identity
    from .c_conditioning_report import write_reports
    root = Path(root).resolve()
    print('Verifying seven production checkpoints, cached validation and two real-only evaluators...', flush=True)
    contract = preflight(root, hourly_rest=hourly_rest)
    estimate = contract['estimate']
    lo, hi = estimate['wall_minutes_range']
    print(f'Ready: {estimate["new_samples_total"]} new controlled samples, '
          f'{estimate["existing_samples_reused"]} cached samples, zero training; '
          f'estimated elapsed {lo:.0f}-{hi:.0f} minutes.', flush=True)
    print(f'Predictor exclusion counts: {contract["predictor_mask_counts"]}', flush=True)
    output = safe_path(root, OUTPUT)
    require(not output.is_symlink(), 'Output must not be a symbolic link')
    signature = _signature(contract)
    with _queue_lock(output):
        mp = output / 'manifest.json'
        if mp.exists():
            manifest = _read(mp)
            require(manifest['contract'] == contract and manifest['signature'] == signature,
                    'Audit inputs/code changed. Preserve this run; do not overwrite its results.')
        else:
            require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound audit output exists')
            manifest = dict(contract=contract, signature=signature, created_at_utc=_utc(), runtime=None)
            atomic_json(mp, manifest)
        summary_path = output / 'summary.json'
        if summary_path.exists():
            summary = _read(summary_path)
            require(summary['status'] == 'completed' and summary['signature'] == signature, 'Invalid summary')
            for relative, digest in summary['artifact_sha256'].items():
                require(_sha(output / relative) == digest, f'Completed audit output changed: {relative}')
            print(f'All conditioning diagnostics already complete: {output / "report.html"}', flush=True)
            return summary
        require(torch.cuda.is_available(), 'CUDA required; no automatic CPU generation')
        runtime = dict(_runtime_identity('cuda'), numpy_version=np.__version__, matplotlib_version=version('matplotlib'))
        require(manifest['runtime'] in (None, runtime), 'Runtime changed during resume')
        manifest['runtime'] = runtime
        atomic_json(mp, manifest)
        require(shutil.disk_usage(output).free > 1400 * 1024**2, 'At least1.4GiB free space required')
        for relative in CODE:
            destination = output / 'source_snapshot' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(root / relative, destination)
            require(_sha(destination) == contract['consumed_sha256'][relative], 'Audit snapshot changed')
        torch.set_num_threads(contract['config']['cpu_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cooling = CoolingBudget(output / 'cooling.json') if hourly_rest else None
        tick = cooling.check if cooling else lambda: None
        began = time.monotonic()
        try:
            with threadpool_limits(limits=4):
                panel, reference = load_arrays(root / contract['real_panel_path']), load_arrays(root / contract['real_reference_path'])
                validate_panel(panel, contract['panel']); validate_panel(reference, contract['panel'], reference=True)
                norm = _read(root / contract['normalization_path'])
                conditions = load_arrays(root / contract['conditions_path'])
                train_indices = {int(row['sample_index']) for row in csv.DictReader(
                    (root / 'artifacts/c_generator_split_v1/assignments.csv').open(encoding='utf-8'))
                    if row['inner_split'] == 'train'}
                require(set(map(int, conditions['source_index'])) == train_indices,
                        'Grid conditions must come exclusively from inner TRAIN')
                require(np.allclose((conditions['xy_pixels']-norm['xy_mean'])/norm['xy_std'],
                                    conditions['xy_normalized'], rtol=1e-6, atol=1e-6), 'TRAIN gaze normalization differs')
                grid = _cached_npz(output, 'grid_conditions', dict(signature=signature, role='grid_conditions'),
                    lambda: choose_grid(conditions, contract['panel']['nominal_coordinates'], contract['config']['grid_axis_fractions']))
                real_features = _cached_npz(output, 'real_compact_features',
                    dict(signature=signature, role='real_compact_features'),
                    lambda: dict(features=np.concatenate((_features(panel['eeg'], norm, tick),
                                                          _features(reference['eeg'], norm, tick)))))['features']
                atomic_json(output / 'coverage.json', dict(predictor_masks=contract['predictor_mask_counts'],
                    subject_to_index=contract['panel']['subject_to_index'],
                    grid_cells=grid['cells'].tolist(), grid_measured_xy_pixels=grid['xy_pixels'].tolist(),
                    grid_train_source_indices=grid['source_index'].tolist(),
                    nearest_train_gaze_pixels_by_subject=grid['nearest_train_gaze_pixels'].tolist(),
                    note='Observed-cell control grid; not an unseen-coordinate interpolation experiment.'))
                results = []
                for number, c in enumerate(contract['candidates'], 1):
                    print(f'[{number}/7] {c["id"]}', flush=True)
                    directory = output / c['id']
                    model = None
                    try:
                        model = load_generator(root, c, contract)
                        losses = _cached_npz(directory, 'paired_losses',
                            dict(signature=signature, candidate=c['id'], role='paired_losses'),
                            lambda: dict(losses=_denoising(model, c, panel, contract, directory, signature, tick, 'cuda')))['losses']
                        generated = _grid_generate(model, c, grid, contract, directory, signature, tick, 'cuda')
                    finally:
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()
                    require(generated.shape == (360, 128, 500), 'Incomplete controlled grid')
                    features = _cached_npz(directory, 'grid_features',
                        dict(signature=signature, candidate=c['id'], role='grid_features'),
                        lambda: dict(features=_features(generated, norm, tick)))['features']
                    bank = load_arrays(root / c['cached_panel_path'])
                    require(bank['eeg'].shape == (500, 128, 500), 'Cached candidate panel shape differs')
                    finite(bank['eeg'], 'cached generated EEG')
                    for key in ('xy', 'subject_index', 'source_index'):
                        if key in bank:
                            require(np.array_equal(bank[key], panel[key]), 'Cached candidate panel labels differ')
                    decoders = _predict_candidate(root, c, bank['eeg'], generated, panel, reference, norm, grid,
                        contract, output, directory, signature, tick, 'cuda')
                    result = dict(id=c['id'], model=c['model'], epoch=c['epoch'],
                        sampler='Euler' if c['model'].startswith('g5') else 'DDIM', sampling_steps=c['sampling_steps'],
                        denoising=denoising_summary(losses, contract['component_ids'],
                            contract['config']['denoising_noise_levels'], seed=contract['config']['seed'],
                            bootstrap=contract['config']['bootstrap']),
                        sweep=sweep_summary(features.reshape(2, 20, 9, -1), real_features, grid['edges']),
                        identity_profile=identity_profile_summary(features.reshape(2,20,9,-1), real_features,
                            panel['subject_index'], contract['panel']['stimulus_indices'], grid['cells']),
                        predictors=decoders, new_samples=360, cached_samples=500,
                        training_steps=0, checkpoint_sha256=c['sha256'])
                    atomic_json(directory / 'result.json', result)
                    results.append(result)
                    write_reports(output, results, contract)
                    atomic_json(output / 'progress.json', dict(completed_candidates=number, total_candidates=7,
                                last_candidate=c['id'], updated_at_utc=_utc()))
                    del generated, bank, features, losses
                    print(f'[{number}/7] Complete; report: {output / "report.html"}', flush=True)
                for relative, digest in contract['consumed_sha256'].items():
                    require(_sha(root / relative) == digest, f'Input changed during audit: {relative}')
            if cooling:
                cooling.finish()
            summary = dict(signature=signature, status='completed', results=results,
                completed_at_utc=_utc(), current_invocation_seconds=time.monotonic()-began,
                **contract['scope'], new_samples=2520, cached_samples_reused=3500,
                predictor_training_steps=0, predictor_mask_counts=contract['predictor_mask_counts'])
            summary['artifact_sha256'] = {p.relative_to(output).as_posix(): _sha(p) for p in sorted(output.rglob('*'))
                if p.is_file() and p.name not in ('queue.lock', 'manifest.json', 'summary.json',
                    'progress.json', 'failure.json', 'cooling.json') and not p.name.endswith('.tmp')}
            atomic_json(summary_path, summary)
            print(f'Conditioning audit completed: {output / "report.html"}', flush=True)
            return summary
        except BaseException as exc:
            if cooling:
                cooling.flush()
            atomic_json(output / 'failure.json', dict(type=type(exc).__name__, message=str(exc), at_utc=_utc(),
                resume='Rerun the same command; committed loss/grid/prediction caches are reused.'))
            raise
