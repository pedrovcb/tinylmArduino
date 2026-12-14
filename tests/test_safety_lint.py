"""The firmware must never touch EEPROM/NVS or drive pins outside the allowlist."""

from __future__ import annotations

import pytest

from tinylm.safety.lint import lint_firmware


def test_committed_firmware_is_clean(repo_root):
    assert lint_firmware(repo_root) == []


def test_detects_eeprom_access(tmp_path):
    (tmp_path / "firmware" / "common").mkdir(parents=True)
    (tmp_path / "firmware" / "common" / "bad.c").write_text(
        "void f(void) { EEPROM.write(0, 1); }\n", encoding="utf-8"
    )
    rules = {
        "forbidden_patterns": [r"\bEEPROM\."],
        "pin_api_patterns": [],
        "pin_api_allowlist_token": "LED_BUILTIN",
        "scanned_globs": ["firmware/common/*.c"],
    }
    issues = lint_firmware(tmp_path, rules)
    assert len(issues) == 1
    assert "EEPROM" in issues[0].reason


@pytest.mark.parametrize(
    "line,flagged",
    [
        ("  digitalWrite(LED_BUILTIN, HIGH);", False),
        ("  digitalWrite(5, HIGH);", True),
        ("  pinMode(LED_BUILTIN, OUTPUT);", False),
        ("  analogWrite(9, 128);", True),
        ("  tone(8, 440);", True),
    ],
)
def test_pin_allowlist(tmp_path, line, flagged):
    (tmp_path / "firmware" / "sketch_x").mkdir(parents=True)
    (tmp_path / "firmware" / "sketch_x" / "x.ino").write_text(
        "void setup() {\n" + line + "\n}\n", encoding="utf-8"
    )
    rules = {
        "forbidden_patterns": [],
        "pin_api_patterns": [
            r"\bdigitalWrite\s*\(",
            r"\bpinMode\s*\(",
            r"\banalogWrite\s*\(",
            r"\btone\s*\(",
        ],
        "pin_api_allowlist_token": "LED_BUILTIN",
        "scanned_globs": ["firmware/sketch_*/*.ino"],
    }
    issues = lint_firmware(tmp_path, rules)
    assert bool(issues) is flagged
