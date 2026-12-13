"""AVR (Arduino Uno R3, ATmega328P) adapter.

Only the bootloader path is used: no ISP, no fuses, no lock bits, no chip erase.
Flash read-back through optiboot is not guaranteed, so a failed backup stops the
run unless the owner explicitly passes --no-backup-original-known.
"""

from __future__ import annotations

from .bootloader import BootloaderAdapter


class AvrAdapter(BootloaderAdapter):
    family = "avr"
    programmer = "avrdude"
    mcu = "atmega328p"

    def memory_probe(self) -> str:
        return "stack_painting"

    def safety_checks(self) -> list[str]:
        return super().safety_checks() + [
            "programmer=avrdude via optiboot only (never ISP)",
            "no EEPROM access in the test firmware",
        ]
