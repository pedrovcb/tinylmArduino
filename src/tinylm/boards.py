"""Board profiles (config/boards/*.yaml) used by export, device and safety."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import paths
from .config import load_yaml


@dataclass
class Board:
    id: str
    name: str
    family: str
    fqbn: str
    mcu: str
    clock_hz: int
    flash_total: int
    flash_bootloader: int
    flash_app_max: int
    sram_total: int
    sram_model_budget: int
    eeprom_total: int
    fpu: bool
    raw: dict[str, Any]

    @property
    def max_uploads(self) -> dict[str, int]:
        return dict(self.raw.get("budget", {}).get("max_uploads_per_run", {}))

    @property
    def signature(self) -> str | None:
        return (self.raw.get("chip") or {}).get("signature")

    @property
    def hardware_tests(self) -> str:
        """`enabled` (default) or `disabled` (compile-only unless explicitly enabled)."""
        return str(self.raw.get("hardware_tests", "enabled")).lower()


def load_board(board_id: str) -> Board:
    path = paths.BOARDS / f"{board_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"unknown board profile: {path}")
    raw = load_yaml(path)
    return Board(
        id=raw["id"],
        name=raw["name"],
        family=raw["family"],
        fqbn=raw["fqbn"],
        mcu=raw["mcu"],
        clock_hz=int(raw["clock_hz"]),
        flash_total=int(raw["flash"]["total"]),
        flash_bootloader=int(raw["flash"].get("bootloader", 0)),
        flash_app_max=int(raw["flash"]["app_max"]),
        sram_total=int(raw["sram"]["total"]),
        sram_model_budget=int(raw["sram"]["model_budget"]),
        eeprom_total=int((raw.get("eeprom") or {}).get("total", 0)),
        fpu=bool(raw.get("fpu", False)),
        raw=raw,
    )


def list_boards() -> list[str]:
    return sorted(p.stem for p in Path(paths.BOARDS).glob("*.yaml"))


def board_id_for_fqbn(fqbn: str | None) -> str | None:
    """Map an FQBN reported by arduino-cli back to our board profile id."""
    if not fqbn:
        return None
    for board_id in list_boards():
        try:
            if load_board(board_id).fqbn.lower() == fqbn.lower():
                return board_id
        except (FileNotFoundError, KeyError):
            continue
    return None
