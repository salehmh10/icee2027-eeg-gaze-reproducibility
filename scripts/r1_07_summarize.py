"""Route 1, part 7: summarize.

Verify and summarize development results only. No test access.
Prepared by text editing only; no runtime validation has been performed.
Example (run only after the user requests it):
  .venv\\Scripts\\python.exe scripts\\r1_07_summarize.py --manual-run
No action runs on import. No download or final-test stage is provided.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from eeg_gaze.research_routes_workflow import main
    main("route1", 7)

