"""Verify all ten direct-full runs and summarize development; no inference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

if __name__ == '__main__':
    from eeg_gaze.research_route1_direct_full_workflow import main_summary
    main_summary()
