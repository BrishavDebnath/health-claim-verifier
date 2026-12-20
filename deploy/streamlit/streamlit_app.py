"""
Entry point for Streamlit Community Cloud.

It runs the repository's app.py unchanged. It sits in its own folder so the
host installs deploy/streamlit/requirements.txt (CPU-only torch, pinned
versions) instead of the root requirements.txt, which leaves the torch build
to the user.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
