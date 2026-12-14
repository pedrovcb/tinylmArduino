"""Locate the pinned ``arduino-cli`` installed by setup.sh / setup.ps1.

setup.sh and setup.ps1 never install anything globally: they unpack the pinned
arduino-cli into ``.tools/arduino`` with an isolated configuration. Every place
that shells out to arduino-cli must find it there first, otherwise a fresh clone
would report "not on PATH" even right after setup.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from . import paths

EXECUTABLE = "arduino-cli.exe" if os.name == "nt" else "arduino-cli"
TOOLS_DIR = paths.TOOLS / "arduino"
CONFIG_FILE = TOOLS_DIR / "arduino-cli.yaml"


def pinned_path() -> Path | None:
    candidate = TOOLS_DIR / EXECUTABLE
    return candidate if candidate.exists() else None


def arduino_cli() -> str | None:
    """Absolute path to the pinned binary, falling back to PATH."""
    pinned = pinned_path()
    if pinned is not None:
        return str(pinned)
    return shutil.which("arduino-cli")


def cli_prefix() -> list[str] | None:
    """Command prefix that makes arduino-cli use the isolated data directory."""
    binary = arduino_cli()
    if binary is None:
        return None
    prefix = [binary]
    if CONFIG_FILE.exists():
        prefix += ["--config-file", str(CONFIG_FILE)]
    return prefix


def subprocess_env() -> dict[str, str]:
    """Environment for tools arduino-cli spawns (avrdude, bossac, compilers)."""
    env = dict(os.environ)
    pinned = pinned_path()
    if pinned is not None:
        env["PATH"] = str(pinned.parent) + os.pathsep + env.get("PATH", "")
        env.setdefault("ARDUINO_DIRECTORIES_DATA", str(TOOLS_DIR / "data"))
        env.setdefault("ARDUINO_DIRECTORIES_USER", str(TOOLS_DIR / "user"))
    return env


def describe() -> str:
    binary = arduino_cli()
    if binary is None:
        return "not found"
    origin = "pinned .tools/arduino" if pinned_path() is not None else "PATH"
    return f"{binary} ({origin})"
