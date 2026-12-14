"""Protocol reply parsing shared by the serial client and the simulator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeviceReply:
    kind: str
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


class DeviceError(RuntimeError):
    pass
