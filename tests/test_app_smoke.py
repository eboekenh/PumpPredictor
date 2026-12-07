"""Smoke tests for the multipage Streamlit app in app/.

Every page is rendered headlessly with Streamlit's AppTest and must finish
without an exception or an error message. The prediction page is also
submitted once to check the end-to-end single prediction path.

These tests need the app dependencies (pip install -r app/requirements.txt)
and are skipped when they are not installed.
"""

import glob
import os

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
pytest.importorskip("folium")
pytest.importorskip("streamlit_folium")
pytest.importorskip("xgboost")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_DIR = os.path.join(os.path.dirname(__file__), "..", "app")
PAGES = [os.path.join(APP_DIR, "app.py")] + sorted(glob.glob(os.path.join(APP_DIR, "pages", "*.py")))


def _run(path: str) -> AppTest:
    at = AppTest.from_file(path, default_timeout=300)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES, ids=[os.path.basename(p) for p in PAGES])
def test_page_renders_without_errors(page):
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.title, "page should render a title"


def test_single_prediction_returns_a_status():
    page = next(p for p in PAGES if p.endswith("_Predictions.py"))
    at = _run(page)
    button = next(b for b in at.button if "Make Prediction" in b.label)
    button.click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
