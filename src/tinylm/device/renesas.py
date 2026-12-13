"""Renesas RA4M1 (Arduino Uno R4 Minima / WiFi) adapter.

The R4 WiFi carries an ESP32-S3 co-processor; only the RA4M1 application area is
ever written. Recovery is a double tap on the reset button (DFU), which keeps the
bootloader intact.
"""

from __future__ import annotations

from .bootloader import BootloaderAdapter


class RenesasAdapter(BootloaderAdapter):
    family = "renesas"
    programmer = "arduino-cli"
    mcu = "ra4m1"

    def memory_probe(self) -> str:
        return "stack_painting"

    def backup(self, dest):
        # The R4 is written with arduino-cli/bossac; read-back support is still
        # [VERIFICAR]. Refuse rather than pretend the board is safe.
        from pathlib import Path

        from .base import BackupResult

        _ = Path(dest)
        return BackupResult(
            path=None,
            sha256=None,
            coverage="none",
            verified=False,
            note="RA4M1 application read-back is not implemented; pass "
            "--no-backup-original-known only if the owner has the original sketch",
        )

    def restore(self, backup):
        from .base import RestoreResult

        if backup.path is None:
            return RestoreResult(
                ok=False,
                verified=False,
                note="nothing to restore automatically; ask the owner to reflash the "
                "original sketch (recovery: double tap reset to enter DFU)",
            )
        return super().restore(backup)
