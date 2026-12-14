"""Shared machinery for the serial (real hardware) adapters.

Everything here only *plans* commands; nothing is executed unless the caller
turns dry-run off, and every plan goes through the safety allowlist first.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ..boards import Board, board_id_for_fqbn, load_board
from ..data.dataset import sha256_file
from ..paths import ARTIFACTS, BACKUPS
from ..toolchain import avrdude, cli_prefix, subprocess_env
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
from .ports import find_ports, port_exists


class BootloaderAdapter(DeviceAdapter):
    """Base for families written through the board's own bootloader."""

    family = "unknown"
    programmer = "avrdude"
    mcu = "atmega328p"

    def profile(self) -> Board:
        return load_board(self.board_id)

    # -- read-only -------------------------------------------------------

    def _usb_ids(self) -> tuple:
        profile = self.profile()
        usb = profile.raw.get("usb") or {}
        return usb.get("vid"), usb.get("pid")

    def _entry_for_port(self, port: str | None) -> dict | None:
        entries = self.board_list()
        if port is not None:
            for entry in entries:
                address = (entry.get("port") or {}).get("address")
                if address == port:
                    return entry
            return None

        # Without an explicit port, only trust an entry whose FQBN is the one
        # this profile expects. Picking the first matching board would silently
        # select the other Uno when both are connected.
        profile = self.profile()
        for entry in entries:
            fqbns = [item.get("fqbn") for item in (entry.get("matching_boards") or [])]
            if profile.fqbn in fqbns:
                return entry
        return None

    def _info_from_entry(self, entry: dict) -> DeviceInfo:
        profile = self.profile()
        port = entry.get("port") or {}
        properties = port.get("properties") or {}
        board = (entry.get("matching_boards") or [{}])[0]
        fqbn = board.get("fqbn") or profile.fqbn
        return DeviceInfo(
            board_id=board_id_for_fqbn(fqbn) or profile.id,
            port=port.get("address"),
            name=board.get("name") or profile.name,
            family=self.family,
            fqbn=fqbn,
            vid=properties.get("vid"),
            pid=properties.get("pid"),
            serial_number=properties.get("serialNumber"),
            signature=profile.signature,
            bootloader=(profile.raw.get("chip") or {}).get("bootloader"),
            notes=["identified with arduino-cli board list (read-only)"],
        )

    def detect(self) -> list[DeviceInfo]:
        """Boards matching this profile: FQBN first, USB ids as a fallback."""
        profile = self.profile()
        found: list[DeviceInfo] = []
        for entry in self.board_list():
            board = (entry.get("matching_boards") or [{}])[0]
            if board.get("fqbn") == profile.fqbn:
                found.append(self._info_from_entry(entry))
        if found:
            return found

        vid, pid = self._usb_ids()
        for device in find_ports(vid, pid):
            found.append(
                DeviceInfo(
                    board_id=profile.id,
                    port=device,
                    name=profile.name,
                    family=self.family,
                    fqbn=profile.fqbn,
                    signature=profile.signature,
                    notes=["port matched by USB id; FQBN not confirmed by arduino-cli"],
                )
            )
        return found

    def identify(self, port: str | None = None) -> DeviceInfo:
        target = port or self.port
        entry = self._entry_for_port(target)
        if entry is not None:
            info = self._info_from_entry(entry)
            info.port = target or info.port
            return info

        profile = self.profile()
        if target and port_exists(target):
            vid, pid = self._usb_ids()
            matching = find_ports(vid, pid)
            return DeviceInfo(
                board_id=profile.id,
                port=target,
                name=profile.name,
                family=self.family,
                fqbn=profile.fqbn,
                signature=profile.signature,
                notes=[
                    f"port exists but arduino-cli did not name it; expected FQBN {profile.fqbn}",
                ]
                + ([f"the profile USB id is on {matching}"] if matching else []),
            )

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
        """Read-only `arduino-cli board list` output (pinned binary first)."""
        from ..toolchain import cli_prefix, subprocess_env

        prefix = cli_prefix()
        if prefix is None:
            return []
        result = subprocess.run(
            [*prefix, "board", "list", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=30,
            env=subprocess_env(),
        )
        if result.returncode != 0:
            return []
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            return []
        return payload.get("detected_ports", [])

    # -- writes ----------------------------------------------------------
    def _avrdude_prefix(self) -> list[str] | None:
        binary, configuration = avrdude()
        if binary is None:
            return None
        prefix = [str(binary)]
        if configuration is not None:
            prefix += ["-C", str(configuration)]
        return prefix

    def _backup_path(self, dest: Path) -> Path:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        return dest / f"{self.board_id}.hex"

    def backup(self, dest: Path) -> BackupResult:
        profile = self.profile()
        path = self._backup_path(dest)
        prefix = self._avrdude_prefix()
        if prefix is None:
            return BackupResult(
                None,
                None,
                "none",
                False,
                "avrdude not found (looked in the pinned cores and PATH); "
                "the original firmware cannot be saved automatically",
            )
        plan = CommandPlan(
            [
                *prefix,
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
            run_plan(plan, dry_run=self.dry_run, env=subprocess_env())
        except (PermissionError, FileNotFoundError, subprocess.CalledProcessError) as exc:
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
        prefix = cli_prefix()
        if prefix is None:
            return UploadResult(
                False,
                [],
                str(artifact),
                note="arduino-cli not found (looked in .tools/arduino and PATH); "
                "run ./setup.sh --tools-only",
            )
        plan = CommandPlan(
            [
                *prefix,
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
            run_plan(plan, dry_run=self.dry_run, env=subprocess_env())
        except (PermissionError, FileNotFoundError, subprocess.CalledProcessError) as exc:
            return UploadResult(False, plan.argv, str(artifact), note=str(exc))
        if self.dry_run:
            return UploadResult(True, plan.argv, str(artifact), dry_run=True)
        return UploadResult(True, plan.argv, str(artifact))

    def restore(self, backup: BackupResult) -> RestoreResult:
        if backup.path is None:
            return RestoreResult(
                ok=False, verified=False, note="no backup to restore; the owner must reflash"
            )
        prefix = self._avrdude_prefix()
        if prefix is None:
            return RestoreResult(
                False,
                False,
                backup.sha256,
                None,
                "avrdude not found (looked in the pinned cores and PATH)",
            )
        plan = CommandPlan(
            [
                *prefix,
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
            run_plan(plan, dry_run=self.dry_run, env=subprocess_env())
        except (PermissionError, FileNotFoundError, subprocess.CalledProcessError) as exc:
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
