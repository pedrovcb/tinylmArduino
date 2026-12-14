"""Identity guard: the declared board must be the detected board (S8)."""

from __future__ import annotations

from ..boards import Board
from ..device.base import DeviceInfo


def _norm(value) -> str:
    """Normalize a USB id that may be an int (from YAML) or a "0x...." string."""
    if value is None:
        return ""
    if isinstance(value, int):
        return f"{value:04x}"
    return str(value).lower().replace("0x", "")


def verify(board: Board, info: DeviceInfo) -> list[str]:
    problems: list[str] = []
    if not info.detected:
        problems.append("no board detected on the expected port")
    if info.board_id != board.id:
        problems.append(f"declared {board.id} but detected {info.board_id} ({info.fqbn})")
    if info.fqbn.lower() != board.fqbn.lower():
        problems.append(f"declared FQBN {board.fqbn} but detected {info.fqbn or 'unknown'}")
    if board.signature and info.signature and board.signature.lower() != info.signature.lower():
        problems.append(f"chip signature {info.signature} != expected {board.signature}")
    expected_vid = _norm((board.raw.get("usb") or {}).get("vid"))
    if expected_vid and info.vid and expected_vid != _norm(info.vid):
        problems.append(f"VID {info.vid} != expected {expected_vid}")
    return problems
