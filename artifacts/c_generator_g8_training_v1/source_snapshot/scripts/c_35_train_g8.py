"""Explicitly train/resume the three G8 proposals, or inspect metadata only."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--variant', choices=('all', 'g8_spectral', 'g8_memory', 'g8_statistics'),
                        default='all', help='all runs sequentially, never concurrently')
    parser.add_argument('--hourly-rest', action='store_true',
                        help='Training always uses 3600 seconds work / 600 seconds rest')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_g8_training import preflight, run_training_queue
    if args.preflight_only:
        print(json.dumps(preflight(root, args.variant), indent=2, ensure_ascii=False))
    else:
        run_training_queue(root, args.variant)


if __name__ == '__main__':
    main()
