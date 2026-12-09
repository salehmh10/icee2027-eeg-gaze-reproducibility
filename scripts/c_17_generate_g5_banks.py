"""Generate/resume three selected G5 banks, 13,793 samples each; no training."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--hourly-rest', action='store_true',
                        help='Rest 600 seconds after each 3600 seconds of work, across all three banks.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_synthetic_g5_banks import preflight, run, disk_requirement
    if args.preflight_only:
        contract = preflight(root, hourly_rest=args.hourly_rest)
        disk = disk_requirement(root, contract)
        print(json.dumps(dict(status='ready' if disk['sufficient'] else 'needs_disk_space',
            metadata_and_checkpoint_checks='passed', candidates=contract['candidates'],
            samples_per_bank=contract['samples_per_model'], total_samples=3*contract['samples_per_model'],
            estimate=contract['estimate'], disk=disk, cooling_policy=contract['cooling_policy'],
            training_steps=0, models_constructed=0, source_arrays_loaded=0), indent=2))
    else:
        run(root, hourly_rest=args.hourly_rest)


if __name__ == '__main__':
    main()
