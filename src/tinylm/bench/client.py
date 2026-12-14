"""Serial client with the same surface as the simulator device."""

from __future__ import annotations

from .protocol import DeviceError, DeviceReply, parse_reply


class SerialClient:
    def __init__(self, port: str, baud: int = 115200, timeout: float = 3.0) -> None:
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._serial = None

    def open(self) -> SerialClient:
        import serial

        if self._serial is not None:
            self._serial.close()
        self._serial = serial.Serial(self.port, self.baud, timeout=self.timeout)
        self._serial.reset_input_buffer()
        return self

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self) -> SerialClient:
        return self if self._serial is not None else self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    def command(self, text: str) -> DeviceReply:
        if self._serial is None:
            raise DeviceError("serial port not open")
        self._serial.write((text.rstrip("\n") + "\n").encode("ascii"))
        self._serial.flush()
        line = self._serial.readline().decode("ascii", errors="replace")
        if not line:
            raise DeviceError(f"no reply from {self.port} within {self.timeout}s")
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
