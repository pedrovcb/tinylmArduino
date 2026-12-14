"""CLI smoke tests: every command that must work without a board."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from tinylm.cli import _default_model, main


def test_default_model_is_per_board():
    assert _default_model("uno_r3") == "mlp-r3-8b-d16"
    assert _default_model("uno_r4_wifi") == "lm-r4-8b-d48-l2"
    assert _default_model("uno_r4_minima") == "lm-r4-8b-d48-l2"


def test_doctor_reports_and_returns_a_status(capsys):
    code = main(["doctor"])
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "tinylm doctor" in out
    assert "python" in out


def test_detect_is_read_only(capsys):
    assert main(["detect"]) == 0
    assert (
        "No board detected" in capsys.readouterr().out or "not connected" in capsys.readouterr().out
    )


def test_verify_accepts_the_committed_artifacts(capsys):
    assert main(["verify"]) == 0
    assert "verify ok" in capsys.readouterr().out


def test_verify_detects_a_changed_file(tmp_path, capsys):
    manifest = json.loads((Path("artifacts") / "manifest.json").read_text())
    model = next(iter(manifest["models"]))
    relative = next(iter(manifest["models"][model]))
    target = tmp_path / model / relative
    target.parent.mkdir(parents=True)
    target.write_text("tampered")
    copy = tmp_path / "manifest.json"
    copy.write_text(json.dumps(manifest))
    assert main(["verify", "--manifest", str(copy)]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_bundle_writes_a_zip(tmp_path, capsys):
    out = tmp_path / "bundle.zip"
    assert main(["bundle", "--out", str(out)]) == 0
    assert out.exists()
    with zipfile.ZipFile(out) as archive:
        names = archive.namelist()
    assert any(name.startswith("artifacts/") for name in names)
    assert any(name.endswith("config/task.yaml") for name in names)


def test_help_lists_every_command(capsys):
    try:
        main(["--help"])
    except SystemExit:
        pass
    out = capsys.readouterr().out
    for command in ("doctor", "detect", "run", "restore", "report", "verify", "bundle"):
        assert command in out
