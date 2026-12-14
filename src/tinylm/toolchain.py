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
CORE_TOOLS_DIR = TOOLS_DIR / "data" / "packages"


def pinned_path() -> Path | None:
    candidate = TOOLS_DIR / EXECUTABLE
    return candidate if candidate.exists() else None


def core_tool(name: str) -> Path | None:
    """Locate a tool bundled inside the pinned Arduino cores.

    ``arduino-cli`` installs ``avrdude``/``bossac`` under
    ``.tools/arduino/data/packages/<vendor>/tools/<name>/<version>/bin``.  The
    upload path uses arduino-cli itself, but the AVR backup/restore needs the
    avrdude binary explicitly; looking only at PATH would silently disable the
    backup on a machine where everything else is correctly installed.
    """
    executable = f"{name}.exe" if os.name == "nt" else name
    candidates = [
        path
        for pattern in (
            f"*/tools/{name}/*/bin/{executable}",
            f"*/tools/{name}/*/{executable}",
        )
        for path in CORE_TOOLS_DIR.glob(pattern)
        if path.is_file()
    ]
    if candidates:
        return sorted(candidates)[-1]
    found = shutil.which(executable)
    return Path(found) if found else None


def avrdude() -> tuple[Path | None, Path | None]:
    """Return ``(binary, configuration)`` for the pinned/core avrdude."""
    binary = core_tool("avrdude")
    if binary is None:
        return None, None
    configuration = binary.parent.parent / "etc" / "avrdude.conf"
    return binary, configuration if configuration.exists() else None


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
