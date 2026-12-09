"""Manually start/resume G7 training with the established hourly cooling policy."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true',
                      help='Verify frozen metadata and code; no EEG, CUDA, model or training')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_g7_training import preflight, run_training_queue
    if args.preflight_only:
        print(json.dumps(preflight(root), ensure_ascii=False, indent=2))
    else:
        run_training_queue(root)


if __name__ == '__main__':
    main()
