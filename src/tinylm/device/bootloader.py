"""Shared machinery for the serial (real hardware) adapters.

Everything here only *plans* commands; nothing is executed unless the caller
turns dry-run off, and every plan goes through the safety allowlist first.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from ..boards import Board, load_board
from ..data.dataset import sha256_file
from ..paths import ARTIFACTS, BACKUPS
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


class BootloaderAdapter(DeviceAdapter):
    """Base for families written through the board's own bootloader."""

    family = "unknown"
    programmer = "avrdude"
    mcu = "atmega328p"

    def profile(self) -> Board:
        return load_board(self.board_id)

    # -- read-only -------------------------------------------------------
    def _ports(self):
        try:
            from serial.tools import list_ports
        except ModuleNotFoundError:  # pragma: no cover - bench extra always has pyserial
            return []
        return list(list_ports.comports())

    def _usb_matches(self, port) -> bool:
        profile = self.profile()
        vid = str(profile.raw["usb"].get("vid") or "").lower().replace("0x", "")
        pid = str(profile.raw["usb"].get("pid") or "").lower().replace("0x", "")
        if not vid or port.vid is None:
            return False
        if f"{port.vid:04x}" != vid:
            return False
        if pid and port.pid is not None and f"{port.pid:04x}" != pid:
            return False
        return True

    def detect(self) -> list[DeviceInfo]:
        profile = self.profile()
        found = []
        for port in self._ports():
            if not self._usb_matches(port):
                continue
            found.append(
                DeviceInfo(
                    board_id=profile.id,
                    port=port.device,
                    name=profile.name,
                    family=self.family,
                    fqbn=profile.fqbn,
                    vid=f"0x{port.vid:04X}" if port.vid else None,
                    pid=f"0x{port.pid:04X}" if port.pid else None,
                    serial_number=port.serial_number,
                    signature=profile.signature,
                    bootloader=(profile.raw.get("chip") or {}).get("bootloader"),
                )
            )
        if not found and self.port:
            # An explicit port is allowed, but it must still match the profile.
            found.append(
                DeviceInfo(
                    board_id=profile.id,
                    port=self.port,
                    name=profile.name,
                    family=self.family,
                    fqbn=profile.fqbn,
                    signature=profile.signature,
                    notes=["port passed explicitly; USB identity not verified"],
                )
            )
        return found

    def identify(self, port: str | None = None) -> DeviceInfo:
        target = port or self.port
        candidates = self.detect()
        for candidate in candidates:
            if target is None or candidate.port == target:
                return candidate
        profile = self.profile()
        return DeviceInfo(
            board_id=profile.id,
            port=target,
            name=profile.name,
            family=self.family,
            fqbn=profile.fqbn,
            detected=False,
            notes=["no matching board found"],
        )

    def board_list(self) -> list[dict]:
        """Read-only `arduino-cli board list` output, if the tool exists."""
        tool = shutil.which("arduino-cli")
        if tool is None:
            return []
        result = subprocess.run(
            [tool, "board", "list", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            return []
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            return []
        return payload.get("detected_ports", [])

    # -- writes ----------------------------------------------------------
    def _backup_path(self, dest: Path) -> Path:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        return dest / f"{self.board_id}.hex"

    def backup(self, dest: Path) -> BackupResult:
        profile = self.profile()
        path = self._backup_path(dest)
        plan = CommandPlan(
            [
                self.programmer,
                "-c",
                "arduino",
                "-p",
                self.mcu,
                "-P",
                self.port or "<port>",
                "-b",
                "115200",
                "-D",
                "-U",
                f"flash:r:{path}:i",
            ],
            "read the application flash back through the bootloader",
        )
        try:
            run_plan(plan, dry_run=self.dry_run)
        except (PermissionError, FileNotFoundError) as exc:
            return BackupResult(None, None, "none", False, str(exc))
        if self.dry_run or not path.exists():
            return BackupResult(
                None if not path.exists() else path,
                sha256_file(path) if path.exists() else None,
                "full_application_area" if path.exists() else "none",
                False,
                f"read-back support on {profile.name} must be confirmed on hardware "
                "(docs/architecture.md §17)",
            )
        return BackupResult(path, sha256_file(path), "full_application_area", True)

    def upload(self, artifact: Path) -> UploadResult:
        profile = self.profile()
        plan = CommandPlan(
            [
                "arduino-cli",
                "upload",
                "-p",
                self.port or "<port>",
                "--fqbn",
                profile.fqbn,
                "--input-dir",
                str(artifact),
            ],
            f"upload {Path(artifact).name} to {profile.name} through its bootloader",
        )
        check_allowed(plan)
        try:
            run_plan(plan, dry_run=self.dry_run)
        except FileNotFoundError as exc:
            return UploadResult(False, plan.argv, str(artifact), note=str(exc))
        if self.dry_run:
            return UploadResult(True, plan.argv, str(artifact), dry_run=True)
        return UploadResult(True, plan.argv, str(artifact))

    def restore(self, backup: BackupResult) -> RestoreResult:
        if backup.path is None:
            return RestoreResult(
                ok=False, verified=False, note="no backup to restore; the owner must reflash"
            )
        plan = CommandPlan(
            [
                self.programmer,
                "-c",
                "arduino",
                "-p",
                self.mcu,
                "-P",
                self.port or "<port>",
                "-b",
                "115200",
                "-D",
                "-U",
                f"flash:w:{backup.path}:i",
            ],
            "write the saved application image back to the board",
        )
        try:
            run_plan(plan, dry_run=self.dry_run)
        except (PermissionError, FileNotFoundError) as exc:
            return RestoreResult(False, False, backup.sha256, None, str(exc))
        if self.dry_run:
            return RestoreResult(True, False, backup.sha256, None, "dry-run: nothing written")
        verify = self.backup(BACKUPS / "restore_check")
        verified = verify.sha256 == backup.sha256
        return RestoreResult(
            ok=True,
            verified=verified,
            sha256_before=backup.sha256,
            sha256_after=verify.sha256,
            note="" if verified else "read-back hash differs from the backup",
        )

    def artifact_dir(self, model_id: str) -> Path:
        return ARTIFACTS / model_id
