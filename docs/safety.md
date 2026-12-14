# Safety of borrowed boards

Goal: give the board back **exactly as it was** — same firmware, same data, same
configuration — and never put the hardware at risk.

**Honest disclaimer.** No software removes 100 % of the risk (a defective USB
cable, ESD, or a fault the board already had). What this repository guarantees is
that, in normal use, **only the application area of the flash and the RAM are
touched, everything is reversible, and every write is audited**.

## 1. Rules and where they are enforced

| # | Rule | Implementation |
|---|---|---|
| S1 | Never touch bootloader, fuses or lock bits; never ISP/SWD/JTAG; never chip erase. Only the board's own bootloader path, application area only. | `config/safety.yaml` `forbidden_operations`; `device/base.py:check_allowed`; `tests/test_commands_allowlist.py` |
| S2 | Never write EEPROM, RA4M1 data flash or ESP32 NVS. The test firmware cannot reference those APIs. | `safety/lint.py`; `tests/test_safety_lint.py` |
| S3 | Only `LED_BUILTIN` and the USB serial are used. Every other pin stays in reset state. | firmware lint with a pin allowlist |
| S4 | USB power only; no shields, wires, sensors or motors during tests. | preflight requires explicit `--confirm` |
| S5 | No watchdog, no clock/prescaler changes, no sleep modes that kill USB, no brown-out changes. | firmware lint |
| S6 | Upload budget per board and per suite, with a persistent counter. | `safety/uploads.py`; `--allow-more-uploads` to override |
| S7 | Backup before the first write and restore at the end, hash-verified. If a backup is impossible, stop unless `--no-backup-original-known`. | `safety/restore.py` |
| S8 | The declared board must be the detected board (VID/PID, signature, name); one board at a time. | `safety/identity.py`; `safety/preflight.py` |
| S9 | `--dry-run` prints every command and writes nothing; compiling without a board is always allowed. | `device/base.py:run_plan`; `scripts/build_and_flash.py` |
| S10 | Ctrl-C or an error triggers the restore; a lockfile marks an unfinished run and the next command suggests `tinylm restore`. | `safety/session.py`; `tests/test_backup_restore_sim.py` |
| S11 | Serial numbers and MACs appear only as a short hash plus the last 4 characters. `backups/` is git-ignored. | `safety/redact.py`; `tests/test_redaction.py` |
| S12 | Every write is recorded (time, command, byte range, hash) in `audit.jsonl` and summarised in the report. | `safety/audit.py`; `bench/runner.py` |

## 2. Backup and restore per family

- **AVR (Uno R3)** — read the application flash through the bootloader with
  `avrdude -c arduino` (the bootloader protocol, not ISP). Reading back through
  optiboot is **not guaranteed**; if it fails the run stops (rule S7) and the
  script tells the owner which sketch must be reflashed. `[VERIFICAR]` on the
  physical board.
- **Renesas (Uno R4)** — application read-back is **not implemented** in this
  release, so the adapter refuses to pretend a backup exists. Use
  `--no-backup-original-known` only when the owner has the original sketch. The
  ESP32-S3 of the R4 WiFi is never touched.
- **ESP32** — the standard upload path is *not* application-only, so a complete
  `read_flash` backup is mandatory and the preflight aborts if secure boot or
  flash encryption is enabled (the backup would not be restorable). eFuse access
  is read-only.
- **Fallback** when no restorable backup exists: flash a neutral sketch, tell the
  owner in clear text that the original firmware must be reflashed by them, and
  record it in the report.

## 3. Recovery if the board stops responding

The bootloader is never modified, so the board stays flashable:

- **R3**: reset through DTR (the uploader does it); in the worst case press reset
  and upload again.
- **R4**: double tap the reset button to enter DFU, then upload again.
- **ESP32**: hold BOOT while resetting.

## 4. Lending checklist

1. Ask the owner what the board runs today and whether a copy of the sketch exists.
2. Photograph the setup; remove shields, wires, sensors and motors.
3. Connect only a good USB cable, directly to the machine, no hub.
4. Close the IDE and any serial monitor; confirm the board identity with
   `tinylm detect`.
5. Run `smoke` first; only then `standard` or `full`.
6. At the end, check "restore verified" in the report and give the owner the
   safety report.

## 5. Flash wear

The ATmega328P flash endures ~10 000 write cycles (datasheet). The counter keeps
the accumulated uploads per board so the budget (S6) can be enforced. Endurance
for the RA4M1 and the ESP32 is `[VERIFICAR]` and the counter is conservative
until it is known.

## 6. Demo builds

Driving LEDs, a buzzer or an external H-bridge is a **separate opt-in build**
(`sketch_*_demo/`), never part of the benchmark on a borrowed board, and never
drives a load directly from a pin — only through an external driver.
