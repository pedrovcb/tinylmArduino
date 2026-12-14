"""The Windows/R4 WiFi guide and wrapper are part of the tested deliverable."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_guide_covers_clone_to_share():
    text = (ROOT / "GUIA_R4_WIFI_WINDOWS.md").read_text(encoding="utf-8")
    for needle in (
        "git clone",
        "setup.ps1",
        "tinylm.cmd doctor",
        "tinylm.cmd detect",
        "tinylm.cmd run --board auto --suite standard --all-models --confirm",
        "tinylm.cmd report --latest --zip",
        "tinylm.cmd verify --package",
        "uno_r4_wifi",
        "não ficam no repositório",
    ):
        assert needle in text, needle


def test_windows_wrapper_points_at_local_venv():
    wrapper = (ROOT / "tinylm.cmd").read_text(encoding="utf-8")
    assert r".venv\Scripts\tinylm.exe" in wrapper
    assert "setup.ps1" in wrapper


def test_readmes_link_the_guide():
    assert "GUIA_R4_WIFI_WINDOWS.md" in (ROOT / "README.pt-BR.md").read_text(encoding="utf-8")
    assert "GUIA_R4_WIFI_WINDOWS.md" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_results_and_reports_are_not_tracked():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "results/*" in ignore
    assert "!results/README.md" in ignore
    assert "reports/" in ignore
    assert "dist/" in ignore
