"""Resume the frozen ratio queue with its NumPy Unicode subject metadata.

The existing queue and its frozen source/data contracts are unchanged. Its
checkpoint loader still uses weights_only=True. A scoped allowlist permits
only the NumPy scalar/dtype constructors needed by the saved subject IDs.
This entry point does not modify checkpoints or change numerical training.
"""
from contextlib import contextmanager


@contextmanager
def subject_metadata_compatibility():
    import numpy as np
    import torch
    with torch.serialization.safe_globals([
        np._core.multiarray.scalar, np.dtype, type(np.dtype('U1')),
    ]):
        yield


def main():
    from c_14_train_ratios import main as original_main
    with subject_metadata_compatibility():
        original_main()


if __name__ == '__main__':
    main()
