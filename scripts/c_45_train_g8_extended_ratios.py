"""Train/resume only eight G8-memory jobs: 40/60 and 50/50 real/synthetic."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--manual-run', action='store_true')
    action.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--hourly-rest', action='store_true',
                        help='Hourly ten-minute cooling is always enabled for this extension.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from eeg_gaze.c_g8_extended_ratio_utility import readiness, run
    from c_14_train_ratios_compatible import subject_metadata_compatibility
    with subject_metadata_compatibility():
        if args.preflight_only:
            print(json.dumps(readiness(root), indent=2))
        else:
            run(root)


if __name__ == '__main__':
    main()
