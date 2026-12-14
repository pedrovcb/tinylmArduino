"""Preflight: everything that must be true before the first write (S4/S7/S8)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..boards import Board
from ..device.base import DeviceInfo
from .uploads import UploadCounter


@dataclass
class PreflightResult:
    ok: bool
    checks: list[dict] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append({"check": name, "ok": ok, "detail": detail})
        self.ok = self.ok and ok

    def failures(self) -> list[str]:
        return [f"{c['check']}: {c['detail']}" for c in self.checks if not c["ok"]]


def run_preflight(
    board: Board,
    info: DeviceInfo,
    *,
    suite: str,
    confirm: bool,
    identity_problems: list[str],
    uploads: UploadCounter,
    upload_limit: int,
    allow_more_uploads: bool = False,
    backup_possible: bool | None = None,
    serial_port: str | None = None,
    upload_tool_ok: bool | None = None,
    questions: list[str] | None = None,
) -> PreflightResult:
    result = PreflightResult(ok=True, questions=questions or [])
    result.add("identity", not identity_problems, "; ".join(identity_problems))
    result.add("single_board", info.detected, "one board per run")
    result.add("usb_power_only", confirm, "operator confirmed USB-only power and no wiring")
    used = uploads.total(board.id)
    result.add(
        "upload_budget",
        allow_more_uploads or used < upload_limit,
        f"{used} uploads recorded, limit {upload_limit} for suite {suite}",
    )
    if serial_port is not None:
        from ..device.ports import port_accessible

        result.add(
            "serial_access",
            port_accessible(serial_port),
            f"{serial_port} is not readable/writable by this user; on Linux add the user "
            "to uucp (Arch) or dialout (Debian/Ubuntu) and log back in",
        )
    if upload_tool_ok is not None:
        result.add(
            "upload_tool",
            upload_tool_ok,
            "arduino-cli for uploads was not found (looked in .tools/arduino and PATH)",
        )
    if backup_possible is not None:
        result.add("backup", backup_possible, "backup must exist before the first write")
    return result
