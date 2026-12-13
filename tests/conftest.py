"""Shared fixtures. Tests never need a board and never need PyTorch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tinylm.config import load_task  # noqa: E402
from tinylm.data.dataset import generate  # noqa: E402
from tinylm.data.templates import load_templates  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def task():
    return load_task(ROOT / "config" / "task.yaml")


@pytest.fixture(scope="session")
def templates():
    return load_templates(ROOT / "data" / "templates" / "en.yaml")


@pytest.fixture(scope="session")
def dataset(task, templates):
    return generate(task, templates, seed=task.seed)


@pytest.fixture(scope="session")
def pt_templates():
    return load_templates(ROOT / "data" / "templates" / "pt-br.yaml")
