"""Route 1, part 6: repeat finalists.

Use --freeze after complete CV, then --all for 5 seeds per finalist.
Prepared by text editing only; no runtime validation has been performed.
Example (run only after the user requests it):
  .venv\\Scripts\\python.exe scripts\\r1_06_repeat_finalists.py --manual-run --freeze
No action runs on import. No download or final-test stage is provided.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from eeg_gaze.research_routes_workflow import main
    main("route1", 6)

