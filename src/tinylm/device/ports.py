"""Serial port discovery and reconnection.

The Uno R4 uses native USB CDC: after an upload the port disappears and comes
back, sometimes with a different name (COM5 -> COM7 on Windows). The benchmark
therefore waits for the board to reappear instead of assuming the old port.
"""

from __future__ import annotations

import time


def _list_ports():
    try:
        from serial.tools import list_ports
    except ModuleNotFoundError:  # pragma: no cover - bench extra always has pyserial
        return []
    return list(list_ports.comports())


def normalize(value) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return f"{value:04x}"
    return str(value).lower().replace("0x", "")


def matches(port, vid, pid) -> bool:
    vid = normalize(vid)
    pid = normalize(pid)
    if not vid or port.vid is None:
        return False
    if normalize(port.vid) != vid:
        return False
    return not pid or normalize(port.pid) == pid


def find_ports(vid=None, pid=None) -> list[str]:
    return [port.device for port in _list_ports() if matches(port, vid, pid)]


def describe_ports() -> list[dict]:
    return [
        {
            "device": port.device,
            "vid": f"0x{port.vid:04X}" if port.vid else None,
            "pid": f"0x{port.pid:04X}" if port.pid else None,
            "serial": port.serial_number,
            "description": port.description,
        }
        for port in _list_ports()
    ]


def wait_for_port(vid=None, pid=None, timeout: float = 20.0, poll: float = 0.5) -> str | None:
    """Wait until a port matching the USB ids appears; return its device path."""
    deadline = time.monotonic() + timeout
    while True:
        found = find_ports(vid, pid)
        if found:
            return found[0]
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll)


def port_exists(device: str) -> bool:
    return any(port.device == device for port in _list_ports())
