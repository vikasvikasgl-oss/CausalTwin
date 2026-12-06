"""Streamlit application entrypoint for CausalTwin."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure workspace root is importable when launched via `streamlit run frontend/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from frontend.dashboard import render_dashboard


st.set_page_config(
    page_title="CausalTwin – Causal Digital Twin",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).resolve().parent / "styles" / "theme.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

render_dashboard()
