"""Bindings for synthetic, paper-batch neural execution checks."""
import hashlib
from pathlib import Path

CNN_NAMES = ('cnn', 'pyramidal_cnn', 'eegnet', 'inception_time', 'xception')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_bindings(root, name):
    root = Path(root)
    if name in CNN_NAMES:
        paths = ('src/eeg_gaze/paper_cnns.py', 'src/eeg_gaze/keras_adam.py',
                 'configs/part_a_cnn_models.json')
    else:
        raise ValueError('Unknown registered neural model')
    return {'model_code_sha256': {path: digest(root/path) for path in paths},
            'protocol_sha256': digest(root/'configs/part_a_protocol.json')}


def validate_preflight(record, root, name, *, gpu, torch_version, vram_bytes,
                       allow_shared_gpu_memory=False):
    required = dict(schema_version=2, model=name, status='passed', synthetic_only=True,
                    test_evaluated=False, batch_size=64, precision='float32', amp=False,
                    gradient_accumulation=False, gpu=gpu, torch=torch_version,
                    vram_bytes=vram_bytes, **expected_bindings(root, name))
    for key, value in required.items():
        if record.get(key) != value:
            raise ValueError(f'Synthetic preflight missing or stale ({key}); run part 3 for {name}')
    peak = max(record.get('max_memory_allocated', float('inf')),
               record.get('max_memory_reserved', float('inf')))
    if peak > vram_bytes and not allow_shared_gpu_memory:
        raise ValueError('Paper batch exceeds physical VRAM; a larger GPU or explicit slow shared-memory opt-in is required')
