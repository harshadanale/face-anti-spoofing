"""Shared fixtures: every test runs against temporary files, never your real database, model or reports."""

import pytest

from config import settings


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    (tmp_path / "reports").mkdir()
    (tmp_path / "plots").mkdir()
    monkeypatch.setattr(settings, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(settings, "MODEL_PATH", tmp_path / "model.pth")
    monkeypatch.setattr(settings, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(settings, "PLOTS_DIR", tmp_path / "plots")
    return tmp_path
