"""Manual C stage 1 only: fit/reuse frozen inner-TRAIN normalization; no model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true',
                        help='Explicitly authorize this manual normalization invocation')
    parser.add_argument('--chunk-size', type=int, default=32,
                        help='Training windows per float64 statistics chunk (default: 32)')
    args = parser.parse_args()
    if not args.manual_run:
        parser.error('No data were opened. Supply --manual-run for a deliberate stage-1 run.')
    if args.chunk_size < 1:
        parser.error('--chunk-size must be positive')
    # Guard precedes all project/NumPy imports and all data access.
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_data import NORMALIZATION_RELATIVE, fit_normalization
    destination = root / NORMALIZATION_RELATIVE
    existed = destination.exists()
    result = fit_normalization(root, destination, chunk_size=args.chunk_size)
    print(json.dumps({'status': 'reused' if existed else 'created',
                      'output': str(destination), 'fit_sample_count': result['fit_sample_count'],
                      'channels': len(result['channel_names']), 'training_steps': 0},
                     ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
