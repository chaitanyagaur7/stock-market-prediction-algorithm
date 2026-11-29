"""
Root entry point for the Stock Market Prediction application.
Redirects to app/app.py for Streamlit deployment compatibility.
"""

from pathlib import Path
import sys
import streamlit as st

# Must be the very first Streamlit call to guarantee full-screen wide layout
st.set_page_config(
    page_title="Hybrid Stock Forecaster",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure root directory is on Python search path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app import main

if __name__ == "__main__":
    main()