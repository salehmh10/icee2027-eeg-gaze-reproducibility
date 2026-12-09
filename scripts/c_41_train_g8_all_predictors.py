"""G8 memory: four synthetic-only jobs followed by twelve historical mixtures."""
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
    from eeg_gaze.c_g8_ratio_utility import readiness, run_all
    from c_14_train_ratios_compatible import subject_metadata_compatibility
    with subject_metadata_compatibility():
        if args.preflight_only:
            print(json.dumps(readiness(root, hourly_rest=args.hourly_rest), indent=2))
        else:
            run_all(root, hourly_rest=args.hourly_rest)


if __name__ == '__main__':
    main()
