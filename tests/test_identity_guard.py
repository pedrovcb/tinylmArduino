"""A wrong board must abort before the first write."""

from __future__ import annotations

from tinylm.boards import load_board
from tinylm.device.base import DeviceInfo
from tinylm.safety.identity import verify
from tinylm.safety.preflight import run_preflight
from tinylm.safety.uploads import UploadCounter


def _info(**overrides):
    base = dict(
        board_id="uno_r3",
        port="/dev/ttyUSB0",
        name="Arduino Uno R3",
        family="avr",
        fqbn="arduino:avr:uno",
        vid="0x2341",
        signature="1E950F",
    )
    base.update(overrides)
    return DeviceInfo(**base)


def test_matching_board_passes(tmp_path):
    board = load_board("uno_r3")
    assert verify(board, _info()) == []
    result = run_preflight(
        board,
        _info(),
        suite="smoke",
        confirm=True,
        identity_problems=[],
        uploads=UploadCounter(tmp_path / "uploads.json"),
        upload_limit=4,
    )
    assert result.ok


def test_wrong_board_aborts(tmp_path):
    board = load_board("uno_r3")
    problems = verify(board, _info(board_id="uno_r4_minima", fqbn="arduino:renesas_uno:minima"))
    assert problems
    result = run_preflight(
        board,
        _info(detected=False),
        suite="smoke",
        confirm=True,
        identity_problems=problems,
        uploads=UploadCounter(tmp_path / "u.json"),
        upload_limit=4,
    )
    assert not result.ok


def test_signature_mismatch_aborts():
    board = load_board("uno_r3")
    assert verify(board, _info(signature="1E9500"))


def test_fqbn_mismatch_aborts_even_with_the_expected_profile_id():
    board = load_board("uno_r3")
    problems = verify(board, _info(fqbn="arduino:renesas_uno:minima"))
    assert any("FQBN" in problem for problem in problems)


def test_inaccessible_serial_port_blocks_the_preflight(tmp_path):
    board = load_board("uno_r3")
    missing = tmp_path / "ttyACM0"
    result = run_preflight(
        board,
        _info(port=str(missing)),
        suite="smoke",
        confirm=True,
        identity_problems=[],
        uploads=UploadCounter(tmp_path / "uploads.json"),
        upload_limit=4,
        serial_port=str(missing),
    )
    assert not result.ok
    assert any("serial_access" in failure for failure in result.failures())


def test_missing_upload_tool_blocks_the_preflight(tmp_path):
    board = load_board("uno_r3")
    result = run_preflight(
        board,
        _info(),
        suite="smoke",
        confirm=True,
        identity_problems=[],
        uploads=UploadCounter(tmp_path / "uploads.json"),
        upload_limit=4,
        upload_tool_ok=False,
    )
    assert not result.ok
    assert any("upload_tool" in failure for failure in result.failures())


def test_upload_budget_blocks(tmp_path):
    board = load_board("uno_r3")
    counter = UploadCounter(tmp_path / "uploads.json")
    for _ in range(4):
        counter.record("uno_r3")
    result = run_preflight(
        board,
        _info(),
        suite="smoke",
        confirm=True,
        identity_problems=[],
        uploads=counter,
        upload_limit=4,
    )
    assert not result.ok
    allowed = run_preflight(
        board,
        _info(),
        suite="smoke",
        confirm=True,
        identity_problems=[],
        uploads=counter,
        upload_limit=4,
        allow_more_uploads=True,
    )
    assert allowed.ok


def test_port_accessible_rejects_an_unknown_device(monkeypatch):
    """Neither a missing path (Linux) nor a made-up COM port (Windows) may pass."""
    from tinylm.device import ports

    monkeypatch.setattr(ports, "_list_ports", lambda: [])
    assert ports.port_accessible("/dev/ttyACM0") is False
    assert ports.port_accessible("COM99") is False


def test_port_accessible_requires_membership_even_with_permissive_access(monkeypatch):
    from tinylm.device import ports

    monkeypatch.setattr(ports, "_list_ports", lambda: [])
    monkeypatch.setattr(ports.os, "access", lambda *a, **k: True)
    assert ports.port_accessible("/dev/ttyACM0") is False
