"""Build the selected G8 memory epoch32 bank of 13793 TRAIN-conditioned signals."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--manual-run', action='store_true')
    action.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--hourly-rest', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from eeg_gaze.c_generator_g8_production import readiness, run
    if args.preflight_only:
        print(json.dumps(readiness(root, hourly_rest=args.hourly_rest), indent=2))
    else:
        run(root, hourly_rest=args.hourly_rest)


if __name__ == '__main__':
    main()
