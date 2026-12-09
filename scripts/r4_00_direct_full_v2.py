"""One manually invoked Route4 queue: checks, diagnostics, screen, full, summary.

No work occurs on import. Eight-minute rests persist across restarts.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

if __name__ == '__main__':
    from eeg_gaze.research_route4_direct_full_workflow import main
    main()
