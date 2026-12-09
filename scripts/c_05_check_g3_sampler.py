"""Compare frozen G3 epoch 60 at 100 and 250 DDIM steps; no training."""
from pathlib import Path
import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true', help='Start/resume the bounded comparison.')
    mode.add_argument('--preflight-only', action='store_true', help='Check hashes; no inference or EEG loading.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_sampler_check import preflight, run
    if args.preflight_only:
        contract = preflight(root)
        print(json.dumps(dict(status='preflight_passed', config=contract['config'],
                              checkpoint=contract['candidate'], training_steps=0), indent=2))
    else:
        result = run(root)
        print(json.dumps(dict(status=result['status'], training_steps=0,
                              output=str(root / 'artifacts/c_generator_sampler_check_v1/summary.json'))))


if __name__ == '__main__':
    main()
