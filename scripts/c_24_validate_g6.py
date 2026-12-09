"""Generate/evaluate three small G6 validation panels, without training."""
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
    sys.path.insert(0, str(root/'src'))
    from eeg_gaze.c_generator_g6_validation import preflight, run
    if args.preflight_only:
        contract = preflight(root)
        print(json.dumps(dict(status='passed', candidates=contract['config']['candidates'],
            samples_per_checkpoint=500, total_samples=1500, sampler='Euler', steps=100,
            training_steps=0, generated_samples=0, automatic_winner_selection=False), indent=2))
    else:
        run(root)


if __name__ == '__main__':
    main()
