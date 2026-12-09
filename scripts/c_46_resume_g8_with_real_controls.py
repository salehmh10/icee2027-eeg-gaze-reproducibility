"""Resume G8 40/50 mixtures, then train eight matched real-only controls."""
from contextlib import contextmanager
from datetime import datetime, timezone
import faulthandler
import json
from pathlib import Path
import sys
import traceback


@contextmanager
def execution_log(root):
    folder = root/'artifacts/c_g8_real_control_launcher_v1'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    path = folder/(stamp+'.log')
    original_out, original_err = sys.stdout, sys.stderr

    class Tee:
        def __init__(self, terminal, file):
            self.terminal, self.file = terminal, file
        def write(self, value):
            self.terminal.write(value)
            self.file.write(value)
            self.file.flush()
            return len(value)
        def flush(self):
            self.terminal.flush()
            self.file.flush()

    with path.open('a', encoding='utf-8', buffering=1) as file:
        sys.stdout, sys.stderr = Tee(original_out, file), Tee(original_err, file)
        faulthandler.enable(file=file, all_threads=True)
        try:
            print('Execution log:', path, flush=True)
            yield
        except BaseException:
            traceback.print_exc(file=file)
            file.flush()
            raise
        finally:
            faulthandler.disable()
            sys.stdout, sys.stderr = original_out, original_err


def execute(root, mixtures, controls):
    # The original queue verifies/skips its six completed jobs and resumes last.pt.
    mixtures.run(root)
    return controls.run(root)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--manual-run', action='store_true')
    action.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--hourly-rest', action='store_true',
                        help='Hourly ten-minute cooling is always enabled.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    if args.manual_run:
        with execution_log(root):
            _run(root)
    else:
        from eeg_gaze.c_g8_real_control_utility import readiness
        from c_14_train_ratios_compatible import subject_metadata_compatibility
        with subject_metadata_compatibility():
            result = readiness(root)
        result['memory_guard_enabled'] = False
        print(json.dumps(result, indent=2))


def _run(root):
    from eeg_gaze import c_g8_extended_ratio_utility as mixtures
    from eeg_gaze import c_g8_real_control_utility as controls
    from eeg_gaze.c_generator_training import _sha
    from c_14_train_ratios_compatible import subject_metadata_compatibility
    print('Launcher source hashes:', json.dumps({rel: _sha(root/rel) for rel in controls.CODE}), flush=True)
    print('Memory guard disabled; hourly cooling and checkpoint resume remain enabled.', flush=True)
    with subject_metadata_compatibility():
        execute(root, mixtures, controls)


if __name__ == '__main__':
    main()
