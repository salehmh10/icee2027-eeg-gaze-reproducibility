"""Frozen neural features for the separately invoked B+ calibration workflow.

Importing this module performs no I/O, imports no numerical runtime and loads
no weights. Only ``extract_features`` runs a model. Its caller must supply a
guard-issued final dataset and must compare returned predictions with the
previously recorded, source-row-aligned A/B predictions before caching features.

These are observations of an existing model, not a new training run: all
parameters are frozen, dropout is off, and normalization buffers stay fixed.
No classical estimator, base checkpoint, transform, or A/B artifact is changed.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import os
import platform


_SPECS = {
    ('part_a_neural', 'cnn'): ('output', 16, 'global temporal mean before output'),
    ('part_a_neural', 'pyramidal_cnn'): ('output', 96, 'global temporal mean before output'),
    ('part_a_neural', 'eegnet'): ('output', 1280, 'channels-last flattened final representation'),
    ('part_a_neural', 'inception_time'): ('output', 64, 'global temporal mean before output'),
    ('part_a_neural', 'xception'): ('output', 64, 'global temporal mean before output'),
    ('part_b', 'sf_raw'): ('readout.3', 256, 'hidden readout after ReLU'),
    ('part_b', 'sf_rms250'): ('readout.3', 256, 'hidden readout after ReLU'),
    ('route1', 'tcnet_no_tcn'): ('head.0', 768, 'normalized CLS token before regression head'),
    ('route1', 'tcnet_pretrained'): ('head.0', 768, 'normalized CLS token before regression head'),
    ('route4', 'population_readout'): ('head.residual', 128, 'head hidden representation after GELU'),
    ('route4', 'concat_control'): ('head.xy', 128, 'head hidden representation after GELU'),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def is_neural_member(member):
    """Recognize the eleven existing neural families without inspecting files."""
    return (isinstance(member, dict)
            and isinstance(member.get('kind'), str)
            and isinstance(member.get('experiment'), str)
            and (member.get('kind'), member.get('experiment')) in _SPECS)


def feature_spec(member):
    """Return stable cache metadata; this does not verify or load a checkpoint."""
    _require(is_neural_member(member), 'B+ features require a registered neural member')
    path, dimension, description = _SPECS[(member['kind'], member['experiment'])]
    return {
        'schema_version': 1,
        'kind': member['kind'],
        'experiment': member['experiment'],
        'module_path': path,
        'capture': 'forward_pre_hook_first_input',
        'feature_dimension': dimension,
        'description': description,
        'feature_dtype': 'float32',
        'prediction_dtype': 'float32',
        'prediction_units': 'original_screen_pixels',
        'evaluation_mode': True,
        'backbone_frozen': True,
        'normalization_buffers_frozen': True,
        'fit_on_dataset': False,
    }


def _require_dataset(dataset):
    # A duck-typed dataset or a legacy development view is not sufficient. In
    # particular, no caller-created validation view can grant access to test.
    from .research_final_data import FinalEvaluationDataset
    from .research_ensemble_references import _check_dataset

    _require(isinstance(dataset, FinalEvaluationDataset),
             'B+ feature extraction requires a guard-issued final dataset')
    dataset._assert_final_access()
    _check_dataset(dataset)


class _FeatureTap:
    """Non-mutating observation of one head input, with per-forward validation."""

    def __init__(self, model, spec):
        self.model = model
        self.spec = spec
        self._handle = None
        self._value = None
        self._calls = 0

    def __enter__(self):
        import torch

        target = self.model.get_submodule(self.spec['module_path'])
        _require(isinstance(target, torch.nn.Linear)
                 and target.in_features == self.spec['feature_dimension'],
                 'Feature tap no longer matches the registered architecture')
        self._handle = target.register_forward_pre_hook(self._capture)
        return self

    def _capture(self, module, args):
        import torch

        self._calls += 1
        _require(self._calls == 1 and len(args) == 1 and isinstance(args[0], torch.Tensor),
                 'Feature tap must fire exactly once with one tensor per forward')
        value = args[0]
        _require(value.ndim == 2 and value.shape[1] == self.spec['feature_dimension']
                 and bool(torch.isfinite(value).all()), 'Invalid extracted feature tensor')
        # Clone to protect against a subsequent in-place operation in a head.
        self._value = value.detach().float().cpu().clone().numpy()

    def begin(self):
        self._value = None
        self._calls = 0

    def finish(self, expected_rows):
        _require(self._calls == 1 and self._value is not None
                 and self._value.shape == (expected_rows, self.spec['feature_dimension']),
                 'Missing or incomplete neural features')
        result = self._value
        self._value = None
        return result

    def __exit__(self, exc_type, exc_value, traceback):
        if self._handle is not None:
            self._handle.remove()
        self._handle = self._value = None


@contextmanager
def _offline_assets():
    names = ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
    old = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = '1'
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _load_part_a(member, dataset, device, torch, np):
    """Replay the original LAST-checkpoint payload contract and construction."""
    from . import research_ensemble_references as original
    from .paper_cnns import build_cnn

    environment = member['environment']
    _require(platform.python_version() == environment['python']
             and str(torch.__version__) == environment['torch']
             and np.__version__ == environment['numpy'],
             'CNN feature runtime differs from the frozen run')
    if device.type == 'cuda':
        _require(torch.cuda.is_available() and torch.version.cuda == environment['cuda']
                 and torch.backends.cudnn.version() == environment['cudnn'],
                 'CNN feature CUDA runtime differs from the frozen run')
    path = original._path(member['checkpoint_path'])
    original._verify_digest(path, member['checkpoint_sha256'])
    before = original._stat(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    _require(original._stat(path) == before and isinstance(checkpoint, dict),
             'CNN checkpoint changed while loading features')
    original._sealed(checkpoint)
    _require(checkpoint.get('checkpoint_version') == 2
             and checkpoint.get('binding') == member['binding']
             and checkpoint.get('model_name') == member['experiment']
             and checkpoint.get('seed') == member['seed']
             and checkpoint.get('epoch') == member['epoch']
             and checkpoint.get('training_finished') is True
             and checkpoint.get('code_and_protocol_sha256')
             == member['binding']['code_and_protocol_sha256'],
             'CNN LAST checkpoint differs from its frozen training evidence')
    record = original._read(original._path(member['run_json_path']))
    history = checkpoint.get('history')
    _require(history == record['history'] and history[-1]['validation_metrics']
             == member['expected_validation_metrics']
             and checkpoint.get('best_validation_mse') == record['best_validation_mse']
             and checkpoint.get('stale_epochs') == record['stale_epochs'],
             'CNN checkpoint history differs from its frozen run')
    with torch.random.fork_rng(devices=[]):
        model = build_cnn(member['experiment'])
    model.load_state_dict(checkpoint['model'], strict=True)
    # Part A uses raw EEG without the transforms belonging to later families.
    return model, dataset, 500


def _load_later(member, dataset, torch):
    """Use original model factories and training-only transforms without edits."""
    from . import research_ensemble_models as original

    original._verify_frozen_files(member)
    transform = original._read(original._path(member['transform_path']))
    checkpoint = torch.load(original._path(member['checkpoint_path']),
                            map_location='cpu', weights_only=True)
    _require(isinstance(checkpoint, dict) and checkpoint.get('schema_version') == 1
             and checkpoint.get('binding') == member['binding']
             and checkpoint.get('epoch') == member['best_epoch']
             and checkpoint.get('validation_metrics') == member['expected_validation_metrics']
             and all(checkpoint.get(flag) is False for flag in original._FLAGS),
             'Best checkpoint payload differs from frozen run evidence')
    _require(original._digest(original._path(member['checkpoint_path']))
             == member['checkpoint_sha256'], 'Checkpoint changed during feature loading')
    kind, construction = member['kind'], member['construction']
    with torch.random.fork_rng(devices=[]), _offline_assets():
        if kind == 'part_b':
            from .part_b_models import build_model
            from .part_b_data import _transform_parameters

            _transform_parameters(transform)
            model = build_model('spatial_filter_cnn', channels=128,
                                time_samples=construction['time_samples'], projection=None)
            wrapped = original._PartBTransformed(dataset, transform)
        else:
            from .research_routes_data import TransformedDataset, validate_transform

            config = original._read(original._path(member['config_path']))
            validate_transform(transform, config, member['binding']['fit_partition_sha256'])
            spec = construction['spec']
            if kind == 'route1':
                from .research_route1_models import build_route1_model

                model = build_route1_model(spec, channels=128, samples=500,
                                          asset_dir=original._path(member['asset_dir']))
            else:
                from .research_route4_models import build_route4_model

                resolved = {**construction['model_defaults'], **spec,
                            'rms_scale': transform['rms_scale']}
                model = build_route4_model(resolved, channels=128, samples=500,
                    anchors=transform['anchors'] if spec['variant'] == 'population' else None)
                original_buffers = dict(model.named_buffers())
                for name in ('rms_scale', 'proxy_matrix', 'head.anchors'):
                    if name in original_buffers:
                        _require(name in checkpoint['model']
                                 and torch.equal(original_buffers[name], checkpoint['model'][name]),
                                 f'Checkpoint fixed buffer changed: {name}')
            wrapped = TransformedDataset(dataset, transform)
    _require(sum(parameter.numel() for parameter in model.parameters())
             == member['parameter_count'], 'Reconstructed parameter count differs')
    model.load_state_dict(checkpoint['model'], strict=True)
    return model, wrapped, transform['time_samples']


def _collect_batches(model, batches, spec, *, device, amp, dictionary_output,
                     add_channel_axis, time_samples):
    """Collect one pass; separate from artifact loading for synthetic tests."""
    import numpy as np
    import torch

    model.eval()
    model.requires_grad_(False)
    features, predictions = [], []
    with _FeatureTap(model, spec) as tap, torch.inference_mode():
        for eeg, xy in batches:
            _require(tuple(eeg.shape[1:]) == (128, time_samples)
                     and eeg.dtype == torch.float32 and xy.dtype == torch.float32
                     and xy.ndim == 2 and xy.shape == (eeg.shape[0], 2)
                     and bool(torch.isfinite(eeg).all()) and bool(torch.isfinite(xy).all()),
                     'Invalid raw or transformed feature batch')
            tap.begin()
            inputs = eeg.unsqueeze(1) if add_channel_axis else eeg
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                output = model(inputs.to(device, non_blocking=device.type == 'cuda'))
                predicted = output['xy'] if dictionary_output else output
            _require(predicted.shape == xy.shape and bool(torch.isfinite(predicted).all()),
                     'Invalid prediction during feature extraction')
            features.append(tap.finish(eeg.shape[0]))
            predictions.append(predicted.float().cpu().numpy())
    _require(bool(features), 'Feature extraction requires a nonempty authorized split')
    return (np.ascontiguousarray(np.concatenate(features), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(predictions), dtype=np.float32))


def assert_prediction_parity(predictions, frozen_predictions, *, atol=1e-3, rtol=1e-5):
    """Reject feature caches whose forward predictions drift from frozen A/B.

    Tolerances are in original screen pixels. Callers must additionally bind
    identical source indices; matching shapes alone does not establish ordering.
    This helper compares arrays only and neither opens nor writes an artifact.
    """
    import numpy as np

    actual, expected = np.asarray(predictions), np.asarray(frozen_predictions)
    _require(actual.ndim == 2 and actual.shape[1] == 2 and actual.shape == expected.shape
             and actual.shape[0] > 0 and np.isfinite(actual).all() and np.isfinite(expected).all(),
             'Feature prediction parity requires finite aligned N-by-2 arrays')
    _require(np.isfinite(atol) and np.isfinite(rtol) and atol >= 0 and rtol >= 0,
             'Invalid prediction parity tolerance')
    maximum = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    _require(np.allclose(actual, expected, atol=atol, rtol=rtol),
             f'Feature extraction predictions drifted from frozen A/B; max error {maximum:g} px')
    return {'max_absolute_error_px': maximum, 'atol_px': float(atol), 'rtol': float(rtol)}


def extract_features(member, dataset, device='cuda', microbatch=None):
    """Extract frozen features/predictions from an already authorized full split.

    Returns ``(features, predictions)`` as contiguous float32 arrays in dataset
    order. ``microbatch=None`` uses the original replay batch size. Smaller
    explicit batches are permitted, but prediction parity must still be checked
    by the caller. There is deliberately no skip-verification or open-data flag.
    Later families require their original CUDA runtime; Part A also supports the
    original adapter's explicit CPU mode. No optimizer or backward pass exists.
    """
    spec = feature_spec(member)
    _require_dataset(dataset)
    from . import research_ensemble_models as later
    from . import research_ensemble_references as references

    if member['kind'] == 'part_a_neural':
        member = references.verify_reference_member(member)
        batch_size = 64
    else:
        member = later.verify_member(member)
        batch_size = member['batch_size']
    if microbatch is not None:
        _require(type(microbatch) is int and 1 <= microbatch <= batch_size,
                 'Feature microbatch must be a positive integer no larger than original replay')
        batch_size = microbatch

    import numpy as np
    import torch

    target = torch.device(device)
    _require(target.type in ('cpu', 'cuda'), 'Unsupported feature extraction device')
    _require(torch.get_default_dtype() == torch.float32,
             'Feature construction requires float32 defaults')
    is_part_a = member['kind'] == 'part_a_neural'
    if not is_part_a:
        _require(target.type == 'cuda' and target.index in (None, 0)
                 and torch.cuda.is_available(), 'Later features require the original CUDA device')
        _require(dataset.archive_sha256 == member['archive_sha256'], 'Feature archive differs')
        target = torch.device('cuda:0')
    model = wrapped = loader = None
    try:
        # This scope restores deterministic/runtime flags even after a failure.
        with references._neural_settings(torch):
            if is_part_a:
                model, wrapped, samples = _load_part_a(member, dataset, target, torch, np)
            else:
                later._configure_runtime(member, torch, np)
                model, wrapped, samples = _load_later(member, dataset, torch)
            dataset._assert_final_access()
            model.to(device=target, dtype=torch.float32).eval()
            generator = torch.Generator().manual_seed(member['seed'] + 1)
            loader = torch.utils.data.DataLoader(
                wrapped, batch_size=batch_size, shuffle=False, num_workers=0,
                pin_memory=target.type == 'cuda' and member['kind'] != 'part_b',
                drop_last=False, generator=generator)
            features, predictions = _collect_batches(
                model, loader, spec, device=target,
                amp=False if is_part_a else member['amp'],
                dictionary_output=member['kind'] == 'part_b',
                add_channel_axis=is_part_a, time_samples=samples)
        _require(features.shape == (len(dataset), spec['feature_dimension'])
                 and predictions.shape == (len(dataset), 2)
                 and np.isfinite(features).all() and np.isfinite(predictions).all(),
                 'Incomplete or nonfinite extracted feature arrays')
        dataset._assert_final_access()
        if is_part_a:
            references.verify_reference_member(member)
        else:
            later._verify_frozen_files(member)
        return features, predictions
    finally:
        model = wrapped = loader = None
        # Dataset ownership and its lifetime remain with the authorizing caller.
        gc.collect()
        if target.type == 'cuda' and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
