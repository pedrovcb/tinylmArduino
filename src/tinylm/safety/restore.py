"""Backup and restore orchestration with audit trail (S7/S10/S12).

The restore is registered on the run session, so it also runs when the process
is interrupted with Ctrl-C or fails in the middle of a benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..device.base import BackupResult, DeviceAdapter, RestoreResult
from ..paths import BACKUPS
from .audit import AuditLog


@dataclass
class BackupOutcome:
    backup: BackupResult
    accepted: bool
    detail: str


class RestoreManager:
    def __init__(
        self,
        adapter: DeviceAdapter,
        audit: AuditLog,
        backups_dir: str | Path | None = None,
    ) -> None:
        self.adapter = adapter
        self.audit = audit
        self.backups_dir = Path(backups_dir) if backups_dir else BACKUPS

    def take_backup(self, *, accept_missing: bool = False) -> BackupOutcome:
        result = self.adapter.backup(self.backups_dir)
        self.audit.record(
            "backup",
            board=self.adapter.board_id,
            path=str(result.path) if result.path else None,
            sha256=result.sha256,
            coverage=result.coverage,
            verified=result.verified,
            note=result.note,
        )
        if result.usable or accept_missing or getattr(self.adapter, "simulated", False):
            return BackupOutcome(result, True, result.note or "backup stored")
        return BackupOutcome(
            result,
            False,
            "backup could not be produced; pass --no-backup-original-known only if the "
            "owner has the original firmware and accepts that it cannot be restored "
            "automatically",
        )

    def restore(self, backup: BackupResult) -> RestoreResult:
        result = self.adapter.restore(backup)
        self.audit.record(
            "restore",
            board=self.adapter.board_id,
            sha256_before=result.sha256_before,
            sha256_after=result.sha256_after,
            verified=result.verified,
            ok=result.ok,
            note=result.note,
        )
        return result
