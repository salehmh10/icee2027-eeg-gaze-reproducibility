"""Read-only replay adapters for already completed, frozen development runs.

Importing this module does not import torch, open data, deserialize weights,
fit preprocessing, or run inference. Discovery verifies metadata and file
bytes only. The closure workflow owns split authorization and must pass an
already authorized dataset to ``predict_member``; this module has no archive
loader and grants no permission to open the final test split.
"""
from __future__ import annotations

from contextlib import nullcontext
import gc
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (11, 22, 33, 44, 55)
_FLAGS = ('test_arrays_accessed', 'test_evaluated')
_REGISTRY = (
    ('route1', 'tcnet_no_tcn', 'N', True),
    ('route1', 'tcnet_pretrained', 'T', True),
    ('part_b', 'sf_raw', 'S', True),
    ('route4', 'population_readout', 'P', True),
    ('part_b', 'sf_rms250', None, False),
    ('route4', 'concat_control', None, False),
)
_BASES = {
    'route1': 'artifacts/research_route1_direct_full_v2',
    'route4': 'artifacts/research_route4_direct_full_v2',
    'part_b': 'artifacts/part_b_development',
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(relative):
    _require(isinstance(relative, str) and relative, 'Missing relative artifact path')
    value = Path(relative)
    _require(not value.is_absolute() and '..' not in value.parts, 'Unsafe artifact path')
    result = (ROOT / value).resolve()
    _require(result.is_relative_to(ROOT.resolve()), 'Artifact escaped the project root')
    return result


def _relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _digest(path):
    """Fresh SHA256 with a concurrent-change check; never unpickle weights."""
    path = Path(path)
    before = path.stat()
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    after = path.stat()
    stamp = lambda s: (s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)
    _require(stamp(before) == stamp(after), f'File changed while hashing: {path}')
    return value.hexdigest()


def _registry_entry(kind, experiment):
    entries = [entry for entry in _REGISTRY if entry[:2] == (kind, experiment)]
    _require(len(entries) == 1, 'Unregistered closure member architecture')
    return entries[0]


def _verify_b_selection(common, config, prepared, record, experiment):
    """The original training selection verifier imports torch; repeat its
    metadata contract here without importing the training runner.
    """
    from .research_routes_common import digest as checked_digest
    selection_path = common.OUTPUT_ROOT / 'finalist_selection.json'
    selection = _read(selection_path)
    binding = record['comparison_binding']
    choices = selection.get('selected_experiments')
    _require(selection.get('status') == 'selected' and isinstance(choices, list)
             and len(choices) == 2 and choices[0] == 'sf_raw'
             and choices[1] != 'sf_raw' and experiment in choices
             and all(name in config['experiments'] for name in choices),
             'Part B member is not one of the frozen full finalists')
    _require(_digest(selection_path) == binding['selection_sha256']
             and selection['config_sha256'] == binding['config_sha256']
             and selection['prepared_sha256'] == binding['prepared_sha256']
             and selection['code_and_protocol_sha256'] == binding['code_and_protocol_sha256']
             and all(selection.get(flag) is False for flag in _FLAGS),
             'Part B finalist selection provenance changed')
    expected = {
        _relative(common.OUTPUT_ROOT / 'runs/screen' / name / f'seed_{seed}' / 'run.json')
        for name in config['experiments'] for seed in config['profiles']['screen']['seeds']
    }
    evidence = selection.get('screen_run_bindings', {})
    _require(set(evidence) == expected, 'Part B selection lacks its complete screen evidence')
    # Existing completed-run verification checks the full run. These hashes
    # additionally bind the historical selection without running any model.
    for relative, proof in evidence.items():
        path = _path(relative)
        _require(_digest(path) == proof['run_json_sha256'], 'Part B screen record changed')
        screen = _read(path)
        for name in ('best', 'last'):
            expected_hash = proof[f'{name}_checkpoint_sha256']
            _require(screen.get(f'{name}_checkpoint_sha256') == expected_hash
                     and checked_digest(path.parent / f'{name}.pt') == expected_hash,
                     'Part B screened checkpoint changed after selection')
    _require(record['train_count'] == prepared['partition_bindings']['train']['sample_count']
             and record['validation_count'] == prepared['partition_bindings']['validation']['sample_count'],
             'Part B full partition counts changed')
    return selection_path


def _verify_b_history(record, config):
    """Supplement the legacy verifier with the original strict-MSE rule."""
    profile = config['profiles']['full']
    _require(record['max_epochs'] == profile['max_epochs']
             and record['patience'] == profile['patience'], 'Part B stopping settings changed')
    best, stale, first_best = math.inf, 0, None
    last = record['last_complete_epoch']
    for row in record['history']:
        metrics, score = row['validation_metrics'], row['validation_metrics']['mse_px2']
        _require(math.isfinite(score) and score >= 0
                 and row['training_samples_seen'] == record['train_count']
                 and row['validation_samples_seen'] == record['validation_count']
                 and metrics['sample_count'] == record['validation_count']
                 and math.isclose(metrics['coordinate_rmse_mm'], math.sqrt(score) / 2,
                                  rel_tol=1e-10, abs_tol=1e-10), 'Invalid Part B epoch evidence')
        if score < best:
            best, stale, first_best = score, 0, row['epoch']
        else:
            stale += 1
        _require(not (stale >= profile['patience'] and row['epoch'] < last),
                 'Part B continued past its registered stopping rule')
    _require(first_best == record['best_epoch'] and best == record['best_validation_mse']
             and stale == record['stale_epochs']
             and record['final_validation_metrics'] == record['history'][-1]['validation_metrics']
             and 1 <= last <= profile['max_epochs']
             and (last == profile['max_epochs'] or stale >= profile['patience']),
             'Part B best checkpoint or completion rule disagrees with history')


def _describe(kind, experiment, seed):
    _, _, family, _ = _registry_entry(kind, experiment)
    _require(type(seed) is int and seed in SEEDS, 'Unregistered closure seed')
    directory = _path(f'{_BASES[kind]}/runs/full/{experiment}/seed_{seed}')
    record_path, transform_path = directory / 'run.json', directory / 'transform.json'
    if kind == 'part_b':
        from . import part_b_common as common
        prepared = common.load_prepared()
        record = common.verify_completed_run(directory, profile='full', experiment=experiment, seed=seed)
        config_path, prepared_path = common.CONFIG_PATH, common.OUTPUT_ROOT / 'prepared.json'
        config = _read(config_path)
        selection_path = _verify_b_selection(common, config, prepared, record, experiment)
        _verify_b_history(record, config)
        sources = record['comparison_binding']['code_and_protocol_sha256']
        binding = {
            'comparison': record['comparison_binding'], 'experiment': experiment, 'seed': seed,
            'environment': record['environment'], 'transform_sha256': record['transform_sha256'],
            'train_count': record['train_count'], 'validation_count': record['validation_count'],
            'train_subjects': sorted(prepared['train_subjects']),
            'validation_subjects': sorted(prepared['validation_subjects']),
        }
        transform_hash = record['transform_sha256']
        spec = config['experiments'][experiment]
        _require(record['model'] == spec['model'] == 'spatial_filter_cnn'
                 and record['preprocessing'] == spec['preprocessing']
                 and record['batch_size'] == config['training']['batch_size']
                 and config['training']['amp'] is False,
                 'Part B full architecture or inference settings changed')
        construction = {'model': 'spatial_filter_cnn'}
        batch_size, amp, asset_dir, asset_hash = record['batch_size'], False, None, None
        extra_files = {_relative(selection_path): _digest(selection_path)}
        archive_hash = prepared['archive_sha256']
    else:
        if kind == 'route1':
            from . import research_route1_direct_full_common as common
        else:
            from . import research_route4_direct_full_common as common
        record = common.verify_run(kind, 'full', experiment, seed)
        config_path, prepared_path = common.CONFIG, common.BASE / 'prepared.json'
        config = _read(config_path)
        binding = record['binding']
        sources = binding['code_sha256']
        transform_hash = binding['transform_sha256']
        spec = {k: v for k, v in config['experiments'][experiment].items() if k != 'stage'}
        asset_directory, asset_hash = common.verified_assets(kind, spec)
        asset_dir = _relative(asset_directory) if asset_directory is not None else None
        construction = {'spec': spec, 'model_defaults': config.get('model_defaults', {})}
        batch_size, amp = record['settings']['micro_batch_size'], record['settings']['amp']
        _require(record['settings']['amp_dtype'] == 'float16', 'Unsupported replay AMP dtype')
        extra_files = {}
        if asset_directory is not None:
            asset_manifest = ROOT / 'artifacts/research_routes_v1/route1/assets.json'
            asset_record = _read(asset_manifest)
            extra_files[_relative(asset_manifest)] = asset_hash
            for name, expected in asset_record['files'].items():
                extra_files[_relative(asset_directory / name)] = expected
            if 'download_provenance_sha256' in asset_record:
                extra_files[_relative(asset_directory / 'download_provenance.json')] = asset_record['download_provenance_sha256']
        prepared = _read(prepared_path)
        archive_hash = prepared['data']['archive_sha256']
    _require(_digest(transform_path) == transform_hash, 'Frozen training transform changed')
    transform = _read(transform_path)
    _require(record['best_validation_metrics']['sample_count'] == 3009,
             'Closure requires the common original development validation rows')
    for name, expected in sources.items():
        _require(_digest(_path(name)) == expected, f'Bound source changed: {name}')
        _require(_digest(directory / 'source_snapshot' / name) == expected,
                 f'Saved training source snapshot changed: {name}')
    if kind == 'part_b':
        _require(transform.get('schema_version') == 1 and transform.get('profile') == 'full'
                 and transform.get('source_split') == 'train'
                 and transform.get('archive_sha256') == archive_hash
                 and transform.get('preprocessing') == spec['preprocessing']
                 and transform.get('demean') is False
                 and sorted(transform.get('fit_subject_ids', [])) == sorted(prepared['train_subjects'])
                 and transform.get('channel_names') == [f'E{i}' for i in range(1, 129)]
                 and transform.get('input_time_samples') == 500,
                 'Part B frozen transform does not describe training-only full preprocessing')
        construction['time_samples'] = transform['time_samples']
    _require(type(batch_size) is int and batch_size > 0 and type(amp) is bool,
             'Invalid inference batch size or precision')
    files = {
        _relative(record_path): _digest(record_path),
        _relative(directory / 'best.pt'): record['best_checkpoint_sha256'],
        _relative(transform_path): transform_hash,
        _relative(config_path): _digest(config_path),
        _relative(prepared_path): _digest(prepared_path),
        **sources, **extra_files,
    }
    value = {
        'schema_version': 1, 'member_id': f'{kind}/{experiment}/seed_{seed}',
        'family': family, 'kind': kind, 'experiment': experiment, 'seed': seed,
        'profile': 'full', 'checkpoint_policy': 'best_validation_mse',
        'run_json_path': _relative(record_path), 'run_json_sha256': files[_relative(record_path)],
        'checkpoint_path': _relative(directory / 'best.pt'),
        'checkpoint_sha256': record['best_checkpoint_sha256'],
        'transform_path': _relative(transform_path), 'transform_sha256': transform_hash,
        'config_path': _relative(config_path), 'config_sha256': files[_relative(config_path)],
        'prepared_path': _relative(prepared_path), 'prepared_sha256': files[_relative(prepared_path)],
        'source_sha256': sources, 'frozen_file_sha256': files,
        'binding': binding, 'best_epoch': record['best_epoch'],
        'expected_validation_metrics': record['best_validation_metrics'],
        'construction': construction, 'asset_dir': asset_dir, 'assets_sha256': asset_hash,
        'batch_size': batch_size, 'amp': amp, 'amp_dtype': 'float16' if amp else None,
        'parameter_count': record['parameter_count'], 'environment': record['environment'],
        'archive_sha256': archive_hash, 'output_units': 'original_screen_pixels',
    }
    # Return detached JSON primitives, suitable for a separately frozen registry.
    return json.loads(json.dumps(value, allow_nan=False))


def discover_neural_members():
    """Verify all twenty core members plus complete optional comparison sets.

    Absence of an optional set is allowed; partial or unfinished sets fail.
    No model import, weight deserialization, EEG access or fitting occurs.
    """
    from .research_route4_direct_full_common import verification_scope
    members = []
    with verification_scope():
        for kind, experiment, _, required in _REGISTRY:
            paths = [_path(f'{_BASES[kind]}/runs/full/{experiment}/seed_{seed}/run.json') for seed in SEEDS]
            if not required and not any(path.exists() for path in paths):
                continue
            _require(all(path.is_file() for path in paths), f'Incomplete five-seed family: {experiment}')
            members.extend(_describe(kind, experiment, seed) for seed in SEEDS)
    _require(len({member['member_id'] for member in members}) == len(members), 'Duplicate member IDs')
    return members


def verify_member(member):
    """Require the frozen member to equal freshly verified original evidence."""
    _require(isinstance(member, dict) and member.get('schema_version') == 1, 'Invalid frozen member')
    from .research_route4_direct_full_common import verification_scope
    with verification_scope():
        fresh = _describe(member.get('kind'), member.get('experiment'), member.get('seed'))
    _require(fresh == member, f'Frozen member provenance changed: {member.get("member_id")}')
    return fresh


def _verify_frozen_files(member):
    for relative, expected in member['frozen_file_sha256'].items():
        _require(_digest(_path(relative)) == expected, f'Frozen replay dependency changed: {relative}')


def _configure_runtime(member, torch, np):
    expected = member['environment']
    observed = {
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'numpy': str(np.__version__), 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0),
    }
    for package in ('scipy', 'transformers', 'safetensors'):
        if package in expected:
            observed[package] = metadata.version(package)
    for key, value in observed.items():
        _require(value == expected.get(key), f'Replay environment differs from training: {key}')
    torch.set_num_threads(expected['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class _PartBTransformed:
    def __init__(self, dataset, state):
        self.dataset, self.state = dataset, state

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        from .part_b_data import apply_transform
        eeg, xy = self.dataset[index]
        return apply_transform(eeg, self.state), xy


def predict_member(member, dataset, device='cuda'):
    """Replay one verified best checkpoint in source-row order, then free it.

    The caller authorizes/owns ``dataset`` and validation-drift checks. It must
    yield finite float32 raw EEG (128,500), XY (2,), and expose subject_ids.
    This function neither fits nor averages anything. Returned XY is float32
    in original screen pixels. Final-test permission is not inferred here.
    """
    member = verify_member(member)
    import numpy as np
    import torch

    device = torch.device(device)
    _require(device.type == 'cuda' and device.index in (None, 0) and torch.cuda.is_available(),
             'Replay requires the original CUDA device; CPU fallback is disabled')
    device = torch.device('cuda:0')
    _require(torch.get_default_dtype() == torch.float32, 'Replay construction requires float32 defaults')
    _require(len(dataset) > 0 and len(dataset.subject_ids) == len(dataset),
             'Replay needs a nonempty, subject-aligned authorized dataset')
    if hasattr(dataset, 'archive_sha256'):
        _require(dataset.archive_sha256 == member['archive_sha256'], 'Replay archive identity differs')
    _configure_runtime(member, torch, np)
    _verify_frozen_files(member)
    transform = _read(_path(member['transform_path']))
    checkpoint = torch.load(_path(member['checkpoint_path']), map_location='cpu', weights_only=True)
    _require(isinstance(checkpoint, dict) and checkpoint.get('schema_version') == 1
             and checkpoint.get('binding') == member['binding']
             and checkpoint.get('epoch') == member['best_epoch']
             and checkpoint.get('validation_metrics') == member['expected_validation_metrics']
             and all(checkpoint.get(flag) is False for flag in _FLAGS),
             'Best checkpoint payload differs from frozen run evidence')
    _require(_digest(_path(member['checkpoint_path'])) == member['checkpoint_sha256'],
             'Checkpoint changed during deserialization')
    model = loader = wrapped = None
    try:
        kind, construction = member['kind'], member['construction']
        if kind == 'part_b':
            from .part_b_models import build_model
            from .part_b_data import _transform_parameters
            _transform_parameters(transform)
            model = build_model('spatial_filter_cnn', channels=128,
                                time_samples=construction['time_samples'], projection=None)
            wrapped = _PartBTransformed(dataset, transform)
        else:
            from .research_routes_data import TransformedDataset, validate_transform
            config = _read(_path(member['config_path']))
            validate_transform(transform, config, member['binding']['fit_partition_sha256'])
            spec = construction['spec']
            if kind == 'route1':
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                from .research_route1_models import build_route1_model
                model = build_route1_model(spec, channels=128, samples=500,
                                           asset_dir=_path(member['asset_dir']))
            else:
                from .research_route4_models import build_route4_model
                resolved = {**construction['model_defaults'], **spec, 'rms_scale': transform['rms_scale']}
                model = build_route4_model(resolved, channels=128, samples=500,
                    anchors=transform['anchors'] if spec['variant'] == 'population' else None)
                original_buffers = dict(model.named_buffers())
                for name in ('rms_scale', 'proxy_matrix', 'head.anchors'):
                    if name in original_buffers:
                        _require(name in checkpoint['model']
                                 and torch.equal(original_buffers[name], checkpoint['model'][name]),
                                 f'Checkpoint fixed buffer differs from the training transform: {name}')
            wrapped = TransformedDataset(dataset, transform)
        _require(sum(p.numel() for p in model.parameters()) == member['parameter_count'],
                 'Reconstructed architecture parameter count differs')
        model.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        model = model.to(device).eval()
        generator = torch.Generator().manual_seed(member['seed'] + 1)
        loader = torch.utils.data.DataLoader(wrapped, batch_size=member['batch_size'],
            shuffle=False, num_workers=0, pin_memory=kind != 'part_b',
            drop_last=False, generator=generator)
        predictions = []
        with torch.no_grad():
            for eeg, xy in loader:
                _require(tuple(eeg.shape[1:]) == (128, transform['time_samples'])
                         and eeg.dtype == torch.float32 and xy.dtype == torch.float32
                         and xy.ndim == 2 and xy.shape[1] == 2
                         and bool(torch.isfinite(eeg).all()) and bool(torch.isfinite(xy).all()),
                         'Invalid raw/preprocessed replay batch')
                precision = (torch.autocast(device_type='cuda', dtype=torch.float16, enabled=member['amp'])
                             if kind != 'part_b' else nullcontext())
                with precision:
                    output = model(eeg.to(device, non_blocking=kind != 'part_b'))
                    predicted = output['xy'] if kind == 'part_b' else output
                _require(predicted.shape == xy.shape and bool(torch.isfinite(predicted).all()),
                         'Invalid model prediction')
                predictions.append(predicted.float().cpu().numpy())
        result = np.ascontiguousarray(np.concatenate(predictions), dtype=np.float32)
        _require(result.shape == (len(dataset), 2) and np.isfinite(result).all(), 'Incomplete replay output')
        _verify_frozen_files(member)
        return result
    finally:
        model = loader = wrapped = None
        # Dataset lifetime belongs to the caller; never close it here.
        gc.collect()
        torch.cuda.empty_cache()
