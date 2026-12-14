"""v2 scope: the Uno R3 profile is compile-only unless explicitly enabled."""

from __future__ import annotations

import pytest

from tinylm.boards import load_board
from tinylm.cli import main


def test_r3_profile_is_disabled_for_hardware_tests():
    assert load_board("uno_r3").hardware_tests == "disabled"
    assert load_board("uno_r4_wifi").hardware_tests == "enabled"


def test_r3_run_is_refused_before_touching_any_adapter(monkeypatch, capsys):
    def explode(*args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("adapter must not be created without --enable-r3-hardware")

    monkeypatch.setattr("tinylm.device.get_adapter", explode)
    with pytest.raises(SystemExit) as exc:
        main(["run", "--board", "uno_r3", "--suite", "smoke", "--confirm"])
    assert "compile-only" in str(exc.value)
    assert "--enable-r3-hardware" in str(exc.value)


def test_r3_dry_run_does_not_emit_upload_without_flag(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--board", "uno_r3", "--suite", "smoke", "--dry-run"])
    assert "upload" not in capsys.readouterr().out.lower()
