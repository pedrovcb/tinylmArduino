"""Device adapters: detect, identify, backup, upload, restore."""

from __future__ import annotations

from .base import (
    BackupResult,
    CommandPlan,
    DeviceAdapter,
    DeviceInfo,
    RestoreResult,
    UploadResult,
    check_allowed,
    run_plan,
)


def get_adapter(
    board_id: str, *, dry_run: bool = True, port: str | None = None, **kwargs
) -> DeviceAdapter:
    """Factory used by the CLI and the benchmark."""
    if board_id in {"sim", "auto"} and board_id == "sim":
        from .sim import SimAdapter

        return SimAdapter(port=port, dry_run=dry_run, **kwargs)
    from ..boards import load_board

    profile = load_board(board_id)
    if profile.family == "avr":
        from .avr import AvrAdapter

        return AvrAdapter(board_id=board_id, dry_run=dry_run, port=port)
    if profile.family == "renesas":
        from .renesas import RenesasAdapter

        return RenesasAdapter(board_id=board_id, dry_run=dry_run, port=port)
    if profile.family == "esp32":
        from .esp32 import Esp32Adapter

        return Esp32Adapter(board_id=board_id, dry_run=dry_run, port=port)
    raise ValueError(f"no adapter for board {board_id!r}")


__all__ = [
    "BackupResult",
    "CommandPlan",
    "DeviceAdapter",
    "DeviceInfo",
    "RestoreResult",
    "UploadResult",
    "check_allowed",
    "get_adapter",
    "run_plan",
]
