"""No adapter may ever plan a forbidden operation (fuses, lock bits, chip erase)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tinylm.device import CommandPlan, check_allowed
from tinylm.device.avr import AvrAdapter
from tinylm.device.esp32 import Esp32Adapter
from tinylm.device.renesas import RenesasAdapter

FORBIDDEN_FRAGMENTS = ["lfuse", "hfuse", "efuse", "lock", "erase", "usbasp", "openocd"]


@pytest.mark.parametrize("adapter_cls", [AvrAdapter, RenesasAdapter, Esp32Adapter])
def test_planned_commands_are_allowed(adapter_cls, tmp_path, monkeypatch):
    adapter_cls(
        board_id="uno_r3" if adapter_cls is AvrAdapter else "uno_r4_minima",
        dry_run=True,
        port="/dev/ttyUSB0",
    )
    plan = CommandPlan(["arduino-cli", "upload", "-p", "/dev/ttyUSB0"], "upload")
    check_allowed(plan)  # must not raise


def test_forbidden_plans_are_refused():
    for fragment in ("-U lfuse:w:0xFF:m", "-U lock:w:0x0F:m", "--erase", "erase_flash"):
        with pytest.raises(PermissionError):
            check_allowed(CommandPlan(["avrdude", fragment], "danger"))


def test_adapters_never_expose_isp_or_erase():
    from tinylm.device import avr, esp32, renesas

    for module in (avr, esp32, renesas):
        source = open(module.__file__, encoding="utf-8").read()
        for fragment in ("usbasp", "erase_flash", "lfuse", "write_protect"):
            assert fragment not in source, f"{module.__name__} mentions {fragment}"


def test_upload_uses_the_pinned_arduino_cli(monkeypatch):
    import tinylm.device.bootloader as module
    from tinylm.toolchain import cli_prefix

    prefix = cli_prefix() or ["/fake/arduino-cli", "--config-file", "/fake/config"]
    seen: dict = {}

    def fake_run_plan(plan, *, dry_run, timeout=300, env=None):
        seen["argv"] = list(plan.argv)
        seen["env"] = env
        _ = dry_run, timeout
        return None

    monkeypatch.setattr(module, "cli_prefix", lambda: prefix)
    monkeypatch.setattr(module, "run_plan", fake_run_plan)
    adapter = module.BootloaderAdapter("uno_r4_wifi", dry_run=False, port="/dev/ttyACM0")
    result = adapter.upload(Path("build/uno_r4_wifi/lm-r4-8b-d48-l2"))
    assert result.ok
    assert seen["argv"][0] == prefix[0]
    assert "--config-file" in seen["argv"]
    assert seen["env"] is not None
