"""Root Streamlit Community Cloud entry point for the FlytBase Drone Security Analyst."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drone_analyst.dashboard.app import render_dashboard  # noqa: E402

if __name__ == "__main__":
    render_dashboard()
