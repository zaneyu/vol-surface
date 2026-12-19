"""Shared fixtures."""

import pytest

from volsurface import periods


@pytest.fixture
def locked(tmp_path, monkeypatch):
    """Repo root with no HOLDOUT_UNLOCK file: holdout is locked."""
    monkeypatch.setattr(periods, "REPO_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def unlocked(tmp_path, monkeypatch):
    """Repo root containing HOLDOUT_UNLOCK: holdout is readable."""
    (tmp_path / "HOLDOUT_UNLOCK").write_text("0" * 40 + "\n2026-01-01T00:00:00+00:00\n")
    monkeypatch.setattr(periods, "REPO_ROOT", tmp_path)
    return tmp_path
