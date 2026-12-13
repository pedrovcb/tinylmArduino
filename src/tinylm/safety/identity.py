"""Identity guard: the declared board must be the detected board (S8)."""

from __future__ import annotations

from ..boards import Board
from ..device.base import DeviceInfo


def verify(board: Board, info: DeviceInfo) -> list[str]:
    problems: list[str] = []
    if not info.detected:
        problems.append("no board detected on the expected port")
    if info.board_id != board.id and info.fqbn != board.fqbn:
        problems.append(f"declared {board.id} but detected {info.board_id} ({info.fqbn})")
    if board.signature and info.signature and board.signature.lower() != info.signature.lower():
        problems.append(f"chip signature {info.signature} != expected {board.signature}")
    expected_vid = str((board.raw.get("usb") or {}).get("vid") or "").lower()
    if expected_vid and info.vid and expected_vid != str(info.vid).lower():
        problems.append(f"VID {info.vid} != expected {expected_vid}")
    return problems
