"""Device adapter contract.

Every family (AVR, Renesas, ESP32, simulator) implements the same interface, so
the safety layer, the benchmark and the report never branch on hardware. An
adapter that is not complete may only compile (`--dry-run`), never write.
"""

from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import load_yaml
from ..paths import CONFIG


@dataclass
class DeviceInfo:
    board_id: str
    port: str | None
    name: str
    family: str
    fqbn: str
    vid: str | None = None
    pid: str | None = None
    serial_number: str | None = None
    signature: str | None = None
    bootloader: str | None = None
    notes: list[str] = field(default_factory=list)
    detected: bool = True

    def redacted(self, keep: int = 4) -> DeviceInfo:
        from ..safety.redact import redact_identifier

        return DeviceInfo(
            **{
                **self.__dict__,
                "serial_number": redact_identifier(self.serial_number, keep),
            }
        )


@dataclass
class BackupResult:
    path: Path | None
    sha256: str | None
    coverage: str
    verified: bool
    note: str = ""

    @property
    def usable(self) -> bool:
        return self.path is not None and self.sha256 is not None


@dataclass
class UploadResult:
    ok: bool
    command: list[str]
    artifact: str
    bytes_written: int = 0
    dry_run: bool = False
    note: str = ""


@dataclass
class RestoreResult:
    ok: bool
    verified: bool
    sha256_before: str | None = None
    sha256_after: str | None = None
    note: str = ""


@dataclass
class CommandPlan:
    """A command we are about to run, so it can be audited and allowlisted."""

    argv: list[str]
    description: str
    writes_device: bool = True

    def as_text(self) -> str:
        return " ".join(self.argv)


def load_safety_rules() -> dict[str, Any]:
    return load_yaml(CONFIG / "safety.yaml")


def check_allowed(plan: CommandPlan, rules: dict[str, Any] | None = None) -> None:
    """Refuse any command that matches a forbidden operation (safety S1)."""
    rules = rules or load_safety_rules()
    text = plan.as_text()
    for pattern in rules["global"]["forbidden_operations"]:
        if pattern in text:
            raise PermissionError(f"forbidden operation {pattern!r} in: {text}")


class DeviceAdapter(ABC):
    """The interface from docs/architecture.md §16."""

    family: str = "unknown"
    board_id: str = "unknown"

    def __init__(self, board_id: str, dry_run: bool = True, port: str | None = None) -> None:
        self.board_id = board_id
        self.dry_run = dry_run
        self.port = port
        self.rules = load_safety_rules()

    # -- read-only -------------------------------------------------------
    @abstractmethod
    def detect(self) -> list[DeviceInfo]:
        """List candidate boards. Read-only."""

    @abstractmethod
    def identify(self, port: str | None = None) -> DeviceInfo:
        """Fill every field of the report's device identification section."""

    def safety_checks(self) -> list[str]:
        family = self.rules["families"].get(self.family, {})
        return [
            f"family={self.family}",
            f"allowed_pins={family.get('allowed_pins', [])}",
            f"backup={family.get('backup')}",
            f"recovery={family.get('recovery')}",
        ]

    def serial_params(self) -> dict[str, Any]:
        return {"baud": 115200, "reset": "dtr", "timeout_s": 3.0}

    def memory_probe(self) -> str:
        return "stack_painting"

    # -- writes ----------------------------------------------------------
    @abstractmethod
    def backup(self, dest: Path) -> BackupResult: ...

    @abstractmethod
    def upload(self, artifact: Path) -> UploadResult: ...

    @abstractmethod
    def restore(self, backup: BackupResult) -> RestoreResult: ...


def run_plan(
    plan: CommandPlan,
    *,
    dry_run: bool,
    timeout: int = 300,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess | None:
    """Execute (or print) a planned command after the allowlist check."""
    check_allowed(plan)
    if dry_run:
        print(f"[dry-run] {plan.as_text()}")
        return None
    tool = plan.argv[0]
    if shutil.which(tool) is None:
        raise FileNotFoundError(f"required tool not installed: {tool}")
    return subprocess.run(
        plan.argv, check=True, capture_output=True, text=True, timeout=timeout, env=env
    )
