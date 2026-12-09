"""Resume the original frozen ICEE test with NumPy subject-metadata support."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

if __name__ == '__main__':
    from eeg_gaze.c_icee_test_compatibility import main
    main()
