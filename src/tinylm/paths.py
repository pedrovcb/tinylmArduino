"""Repository paths, resolved relative to the package location."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG = ROOT / "config"
BOARDS = CONFIG / "boards"
MODELS = CONFIG / "models"
DATA = ROOT / "data"
TEMPLATES = DATA / "templates"
GENERATED = DATA / "generated"
ARTIFACTS = ROOT / "artifacts"
RUNS = ROOT / "runs"
FIRMWARE = ROOT / "firmware"
GENERATED_FIRMWARE = FIRMWARE / "generated"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
BACKUPS = ROOT / "backups"
TOOLS = ROOT / ".tools"


def ensure_dirs() -> None:
    """Create the writable output directories (never the versioned ones)."""
    for path in (RUNS, RESULTS, REPORTS, BACKUPS, ARTIFACTS):
        path.mkdir(parents=True, exist_ok=True)
