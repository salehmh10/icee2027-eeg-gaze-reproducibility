"""Explicitly authorized, resumable final A/B evaluation; no fitting."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

if __name__ == '__main__':
    from eeg_gaze.research_final_workflow import main
    main()
