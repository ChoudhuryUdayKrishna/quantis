"""Streamlit Community Cloud entry point with a session-local archive."""

from pathlib import Path
from runpy import run_path

run_path(str(Path(__file__).with_name("dashboard.py")), init_globals={"PUBLIC_DEMO": True})
