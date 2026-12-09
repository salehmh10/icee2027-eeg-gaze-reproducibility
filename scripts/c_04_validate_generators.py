"""Generate and compare all ten C checkpoints, without training or scheduled rests."""
from pathlib import Path
import sys


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true', help='Start/resume all ten candidates.')
    mode.add_argument('--preflight-only', action='store_true',
                      help='Verify metadata and checkpoint file hashes; no EEG reads or model loading.')
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_validation import preflight, run_validation_queue
    if arguments.preflight_only:
        import json
        result = preflight(root)
        print(json.dumps({'status': 'preflight_passed', 'candidates': result['candidates'],
                          'panel_count': 500, 'synthetic_sample_count': 5000,
                          'training_steps': 0, 'eeg_rows_read': 0, 'models_loaded': 0}, indent=2))
    else:
        run_validation_queue(root)


if __name__ == '__main__':
    main()
