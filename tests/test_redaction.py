"""Serial numbers and MACs never appear in clear text in reports."""

from __future__ import annotations

from tinylm.device.base import DeviceInfo
from tinylm.safety.redact import redact_identifier


def test_redaction_keeps_only_a_prefix_and_the_tail():
    redacted = redact_identifier("AB12CD34EF56")
    assert redacted is not None
    assert "AB12CD34EF56" not in redacted
    assert redacted.endswith("EF56")
    assert "..." in redacted


def test_redaction_handles_missing_values():
    assert redact_identifier(None) is None
    assert redact_identifier("") is None
    assert redact_identifier("123") == "***"


def test_device_info_redacts_the_serial():
    info = DeviceInfo(
        board_id="uno_r3",
        port="/dev/ttyUSB0",
        name="Arduino Uno R3",
        family="avr",
        fqbn="arduino:avr:uno",
        serial_number="SERIAL1234567890",
    )
    redacted = info.redacted()
    assert redacted.serial_number != info.serial_number
    assert "SERIAL1234567890" not in str(redacted.serial_number)
