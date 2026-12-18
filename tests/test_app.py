"""Runs the Streamlit pages headlessly and checks that none of them crashes."""

import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from database.database import DetectionDatabase
from utils.metrics import compute_metrics

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")


def open_page(page: str) -> AppTest:
    st.cache_resource.clear()  # each test uses its own temporary database
    app = AppTest.from_file(APP_FILE, default_timeout=120)
    app.run()
    if page != "Home":
        app.sidebar.radio[0].set_value(page).run()
    return app


def test_home_page_empty_database():
    app = open_page("Home")
    assert not app.exception
    assert "No detections yet" in " ".join(info.value for info in app.info)


def test_home_page_with_data():
    from config import settings
    db = DetectionDatabase(settings.DATABASE_PATH)
    db.add_detection("REAL", 0.9, 0.9)
    db.add_detection("SPOOF", 0.1, 0.9)
    app = open_page("Home")
    assert not app.exception
    assert any("Total detections" in markdown.value for markdown in app.markdown)


@pytest.mark.parametrize("page", ["Live Camera", "Image Test"])
def test_pages_that_need_a_model_explain_what_to_do(page):
    app = open_page(page)
    assert not app.exception
    assert any("No trained model found" in error.value for error in app.error)


def test_history_page_and_clear():
    from config import settings
    DetectionDatabase(settings.DATABASE_PATH).add_detection("REAL", 0.9, 0.9)
    app = open_page("History")
    assert not app.exception
    assert len(app.dataframe) == 1


def test_performance_page_without_and_with_report():
    from config import settings
    assert any("No evaluation yet" in info.value for info in open_page("Model Performance").info)

    metrics = compute_metrics([0, 0, 1, 1], [0.2, 0.7, 0.9, 0.8])
    report = {"best_epoch": 3, "epochs_run": 5, "warnings": ["Only one test subject."],
              "settings": {"epochs": 5}, "results": {"test": {"default_threshold": metrics}}}
    (settings.REPORTS_DIR / "evaluation_report.json").write_text(json.dumps(report), encoding="utf-8")
    app = open_page("Model Performance")
    assert not app.exception
    assert any("Only one test subject" in warning.value for warning in app.warning)
    assert len(app.metric) == 8
