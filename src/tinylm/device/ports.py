"""Serial port discovery and reconnection.

The Uno R4 uses native USB CDC: after an upload the port disappears and comes
back, sometimes with a different name (COM5 -> COM7 on Windows). The benchmark
therefore waits for the board to reappear instead of assuming the old port.
"""

from __future__ import annotations

import os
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


def port_accessible(device: str | None) -> bool:
    """True when the device exists and the current user can open it.

    Order matters: a device that is not enumerated by the OS does not exist
    (wrong cable, missing driver, port number changed), so it must fail before
    any permission check. On POSIX ``os.access`` then honours group membership
    and ACLs, catching the ``uucp``/``dialout`` case before the first upload.
    Windows COM ports are not filesystem paths, so there the only honest test is
    opening the port (which also detects "another program is using it").
    """
    if not device:
        return False
    known = {port.device for port in _list_ports()}
    if device not in known:
        return False
    if os.name != "nt":
        return os.access(device, os.R_OK | os.W_OK)
    try:
        import serial

        handle = serial.Serial(device, timeout=0, write_timeout=0)
        handle.close()
        return True
    except Exception:
        return False


def usb_serial_ports() -> list[dict]:
    """USB serial ports only, ignoring the dozens of legacy ``ttyS*`` nodes."""
    return [port for port in describe_ports() if port["vid"] is not None]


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
