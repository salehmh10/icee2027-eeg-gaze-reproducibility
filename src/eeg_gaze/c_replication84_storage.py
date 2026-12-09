"""Space-aware atomic checkpoint saves, confined to the new queue outputs."""
from pathlib import Path
import shutil
import torch
from .training_state import atomic_torch_save as _atomic_save


def tensor_bytes(value):
    seen = set()
    def visit(x):
        if isinstance(x, torch.Tensor):
            store = x.untyped_storage()
            key = (str(x.device), store.data_ptr(), store.nbytes())
            if key not in seen:
                seen.add(key)
                return store.nbytes()
        elif isinstance(x, dict):
            return sum(visit(v) for v in x.values())
        elif isinstance(x, (tuple,list)):
            return sum(visit(v) for v in x)
        return 0
    return visit(value)


def atomic_torch_save(value, path):
    path = Path(path)
    required = int(tensor_bytes(value)*1.08) + 256*1024**2
    free = shutil.disk_usage(path.parent).free
    if free < required:
        raise OSError(28, f'Checkpoint not replaced: need {required/1024**3:.2f} GiB, have {free/1024**3:.2f} GiB')
    _atomic_save(value, path)
