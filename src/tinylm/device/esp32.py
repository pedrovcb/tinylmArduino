"""ESP32 adapter (optional profile, highest risk).

The standard Arduino-ESP32 upload is not application-only, so a complete
read_flash backup is mandatory and the preflight aborts on secure boot or flash
encryption (the backup would not be restorable). eFuse access is read-only.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..data.dataset import sha256_file
from .base import (
    BackupResult,
    CommandPlan,
    RestoreResult,
    UploadResult,
    run_plan,
)
from .bootloader import BootloaderAdapter


class Esp32Adapter(BootloaderAdapter):
    family = "esp32"
    programmer = "esptool.py"
    mcu = "esp32"

    def memory_probe(self) -> str:
        return "heap_free"

    # -- read-only security summary --------------------------------------
    def security_summary(self) -> dict[str, str]:
        tool = shutil.which("espefuse.py")
        if tool is None:
            return {}
        result = subprocess.run(
            [tool, "--port", self.port or "<port>", "summary"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        summary = {}
        for line in result.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                summary[key.strip()] = value.strip()
        return summary

    def preflight_ok(self) -> tuple[bool, str]:
        summary = self.security_summary()
        if summary.get("Secure Boot", "Disabled").startswith("Enabled"):
            return False, "secure boot is enabled: a backup could not be restored"
        if summary.get("Flash Encryption", "Disabled").startswith("Enabled"):
            return False, "flash encryption is enabled: a backup could not be restored"
        return (
            True,
            "eFuse summary read-only check passed"
            if summary
            else "eFuse check skipped (espefuse.py missing)",
        )

    # -- writes ----------------------------------------------------------
    def backup(self, dest: Path) -> BackupResult:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"{self.board_id}_full.bin"
        plan = CommandPlan(
            [
                "esptool.py",
                "--port",
                self.port or "<port>",
                "read_flash",
                "0x0",
                "0x400000",
                str(path),
            ],
            "read the entire 4 MB flash before writing anything",
        )
        try:
            run_plan(plan, dry_run=self.dry_run)
        except (PermissionError, FileNotFoundError) as exc:
            return BackupResult(None, None, "none", False, str(exc))
        if path.exists():
            return BackupResult(path, sha256_file(path), "full_chip", True)
        return BackupResult(None, None, "none", False, "dry-run: no backup file produced")

    def upload(self, artifact: Path) -> UploadResult:
        plan = CommandPlan(
            [
                "esptool.py",
                "--port",
                self.port or "<port>",
                "write_flash",
                "0x10000",
                str(artifact),
            ],
            "write the application partition only",
        )
        try:
            run_plan(plan, dry_run=self.dry_run)
        except (PermissionError, FileNotFoundError) as exc:
            return UploadResult(False, plan.argv, str(artifact), note=str(exc))
        return UploadResult(True, plan.argv, str(artifact), dry_run=self.dry_run)

    def restore(self, backup: BackupResult) -> RestoreResult:
        if backup.path is None:
            return RestoreResult(
                ok=False, verified=False, note="ESP32 requires a full backup; refusing to restore"
            )
        plan = CommandPlan(
            ["esptool.py", "--port", self.port or "<port>", "write_flash", "0x0", str(backup.path)],
            "restore the complete flash image",
        )
        try:
            run_plan(plan, dry_run=self.dry_run)
        except (PermissionError, FileNotFoundError) as exc:
            return RestoreResult(False, False, backup.sha256, None, str(exc))
        check_path = backup.path.parent / "restore_check.bin"
        verify_plan = CommandPlan(
            [
                "esptool.py",
                "--port",
                self.port or "<port>",
                "read_flash",
                "0x0",
                "0x400000",
                str(check_path),
            ],
            "read the flash back to verify the restore",
        )
        run_plan(verify_plan, dry_run=self.dry_run)
        after = sha256_file(check_path) if check_path.exists() else None
        return RestoreResult(
            ok=True,
            verified=after == backup.sha256,
            sha256_before=backup.sha256,
            sha256_after=after,
        )
