"""Resolve data and model paths relative to the app folder.

Streamlit Cloud starts the app from the repository root, so plain relative
paths such as "artifacts/model.pkl" would point to the wrong place.
"""

import os

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def app_path(*parts: str) -> str:
    """Return an absolute path inside the app folder."""
    return os.path.join(APP_DIR, *parts)
