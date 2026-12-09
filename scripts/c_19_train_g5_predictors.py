"""Train/resume36 G5 ratio jobs only; --preflight-only performs no training."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--manual-run', action='store_true')
    parser.add_argument('--hourly-rest', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_g5_predictor_utility import preflight, run, disk_requirement
    if args.preflight_only:
        contract = preflight(root, hourly_rest=args.hourly_rest)
        disk = disk_requirement(root, contract)
        print(json.dumps(dict(status='ready' if disk['sufficient'] else 'needs_disk_space',
            new_jobs=len(contract['jobs']), references_reused=len(contract['references'])+4,
            arms=contract['arms'], estimate={k:v for k,v in contract['estimate'].items() if k != 'jobs'},
            disk=disk, training_steps=0, models_constructed=0, test_arrays_accessed=False), indent=2))
    else:
        run(root, hourly_rest=args.hourly_rest)


if __name__ == '__main__':
    # Same narrowly scoped NumPy-Unicode checkpoint compatibility as the ratio queue.
    from c_14_train_ratios_compatible import subject_metadata_compatibility
    with subject_metadata_compatibility():
        main()
