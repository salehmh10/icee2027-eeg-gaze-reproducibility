"""Generate/evaluate four 500-sample full-1000-step banks, without rests or training."""
from pathlib import Path
import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true', help='Start/resume all four banks and reports.')
    mode.add_argument('--preflight-only', action='store_true', help='Verify files/metadata; no EEG decoding or model loading.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_full_sampling import preflight, run
    if args.preflight_only:
        contract = preflight(root)
        print(json.dumps(dict(status='preflight_passed', candidates=contract['candidates'],
            samples_per_candidate=500, new_samples=2000, steps=1000, training_steps=0,
            rest_seconds=0, eeg_rows_decoded=0, models_loaded=0), indent=2))
    else:
        result = run(root)
        print(json.dumps(dict(status=result['status'], training_steps=0,
            output=str(root / 'artifacts/c_generator_full_sampling_v1/summary.json'))))


if __name__ == '__main__':
    main()
