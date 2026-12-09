"""Check or explicitly run the four G8 head5-then-full predictor fine-tunes."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'run'))
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT/'src'))
    from eeg_gaze import c_g8_head_warmup as queue
    from c_14_train_ratios_compatible import subject_metadata_compatibility
    with subject_metadata_compatibility():
        result = queue.readiness(ROOT) if args.command == 'check' else queue.run(ROOT)
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','artifact_sha256')}, indent=2))


if __name__ == '__main__':
    main()
