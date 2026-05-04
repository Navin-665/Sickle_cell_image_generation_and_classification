"""Compatibility entry point for the Streamlit application.

Run with:
    streamlit run app.py
"""
from pathlib import Path
import runpy
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

runpy.run_path(str(PROJECT_ROOT / 'app' / 'streamlit_app.py'), run_name='__main__')

