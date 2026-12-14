"""Virtual device: builds the C kernel into a host binary and drives it."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..paths import FIRMWARE, ROOT


class SimBuildError(RuntimeError):
    pass


def compiler() -> str:
    for candidate in ("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    raise SimBuildError("no C compiler found (need cc/gcc/clang to run the simulator)")


def build_device(headers_dir: str | Path, binary: str | Path | None = None) -> Path:
    """Compile firmware/common + firmware/sim against one model's headers."""
    headers_dir = Path(headers_dir)
    binary = Path(binary) if binary else ROOT / "build" / "sim" / "tinylm_sim"
    binary.parent.mkdir(parents=True, exist_ok=True)
    sources = [
        FIRMWARE / "sim" / "main.c",
        FIRMWARE / "common" / "src" / "tinylm_infer.c",
        FIRMWARE / "common" / "src" / "grammar_mask.c",
    ]
    for source in sources:
        if not source.exists():
            raise SimBuildError(f"missing source {source}")
    if not (headers_dir / "model_data.h").exists():
        raise SimBuildError(f"no generated headers in {headers_dir}")
    cmd = [
        compiler(),
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(FIRMWARE / "common" / "src"),
        "-I",
        str(headers_dir),
        *[str(source) for source in sources],
        "-o",
        str(binary),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SimBuildError(f"compile failed:\n{result.stderr}")
    return binary


@dataclass
class DeviceReply:
    kind: str  # "A", "OK", "INFO", "MEM", "E"
    tokens: list[int]
    fields: dict[str, str]
    raw: str


def parse_reply(line: str) -> DeviceReply:
    line = line.strip()
    if not line:
        return DeviceReply("E", [], {"error": "empty"}, line)
    head = line.split(" | ")[0].strip()
    fields: dict[str, str] = {}
    for chunk in line.replace("|", " ").split():
        if "=" in chunk:
            key, value = chunk.split("=", 1)
            fields[key.strip()] = value.strip()
    parts = head.split()
    kind = parts[0]
    tokens = [int(token) for token in parts[1:] if token.lstrip("-").isdigit()]
    return DeviceReply(kind, tokens, fields, line)


class SimDevice:
    """A subprocess speaking the serial protocol (docs/../bench/serial_protocol.md)."""

    def __init__(self, binary: str | Path) -> None:
        self.binary = Path(binary)
        self.process: subprocess.Popen[str] | None = None

    def open(self) -> SimDevice:
        self.process = subprocess.Popen(
            [str(self.binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self.process.kill()
        self.process = None

    def __enter__(self) -> SimDevice:
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- protocol --------------------------------------------------------
    def command(self, text: str) -> DeviceReply:
        if not self.process or not self.process.stdin or not self.process.stdout:
            raise RuntimeError("device not open")
        self.process.stdin.write(text.rstrip("\n") + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("device closed the connection")
        return parse_reply(line)

    def query(self, ids: list[int]) -> DeviceReply:
        return self.command("Q " + " ".join(str(i) for i in ids))

    def ping(self) -> bool:
        return self.command("PING").kind == "OK"

    def info(self) -> dict[str, str]:
        return self.command("INFO").fields

    def memory(self) -> dict[str, str]:
        return self.command("MEM").fields

    def reset(self) -> bool:
        return self.command("RESET").kind == "OK"
