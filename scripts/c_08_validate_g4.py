"""Manually generate/evaluate 3 x 500 G4 samples with 250-step DDIM, no rests."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_g4_validation import preflight, run
    if args.preflight_only:
        contract = preflight(root)
        print(json.dumps(dict(status='passed', candidates=contract['candidates'],
                              synthetic_samples_planned=1500, training_steps=0,
                              eeg_arrays_loaded=0, models_constructed=0,
                              sampling_steps=250, scheduled_rest_seconds=0), indent=2))
    else:
        run(root)


if __name__ == '__main__':
    main()
