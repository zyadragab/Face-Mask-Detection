"""Face Mask Detection backend package."""
import sys
from pathlib import Path

# The shared `src` package (src/architecture.py holds the canonical FaceMaskCNN) sits in the project
# root, one level above this backend folder. Make it importable however the backend is started
# (uvicorn, pytest, scripts), without depending on the current working directory.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
