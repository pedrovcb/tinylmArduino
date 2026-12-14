# Running the benchmark on a real board

Applies to the **Uno R3** and the **Uno R4 Minima / WiFi**, on Linux, macOS or
Windows. No board is required to *prepare* anything: setup, compilation and the
golden host test all run without one.

## 0. Before you travel

Run these on the machine that will talk to the board:

```bash
cd tinylmArduino
source .venv/bin/activate
source .tools/env.sh          # optional; only for manual arduino-cli commands
tinylm doctor                 # fix every FAIL; read every WARN
tinylm run --board sim --suite smoke
tinylm verify
tinylm detect                 # says "not connected" until you plug the board
```

- `doctor` must have no `FAIL`; a `WARN` about `serial access`/`serial groups`
  means you need `uucp` (Arch) or `dialout` (Debian/Ubuntu).
- Save the original sketch/project of each board **before** the first upload.
  The R4 and an optiboot R3 cannot be read back, so the repository cannot
  restore them automatically.
- `.venv/` and `.tools/` are local and git-ignored. If you will use a different
  computer, run `./setup.sh` there **with internet** before travelling (or copy
  the whole directory, including `.venv` and `.tools`). `tinylm bundle` is not a
  complete offline environment (it carries tools and artifacts, not the venv).
- Connect **one board at a time**; both Unos share the same USB VID.

## 1. One-time setup

```bash
# Linux / macOS
./setup.sh

# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File .\setup.ps1

# already have the Python env? install/refresh only the toolchain:
./setup.sh --tools-only
```

This creates `.venv`, installs the `[bench]` extra from the hashed lock file, and
unpacks the pinned `arduino-cli` plus the board cores into `.tools/arduino`
(sha256 checked). `tinylm run` uses that pinned binary for the upload too; for
manual `arduino-cli` commands, source the helper once:

```bash
source .tools/env.sh        # Windows: . .\.tools\env.ps1
```

On Linux, the serial device belongs to `uucp` (Arch) or `dialout`
(Debian/Ubuntu). Add your user **before** the first upload:

```bash
sudo usermod -aG uucp "$USER"      # Arch
# sudo usermod -aG dialout "$USER" # Debian/Ubuntu
# log out and back in (or: newgrp uucp)
```

`tinylm doctor` verifies the upload tool, the pinned cores, the bundled
`avrdude`/`bossac`, the USB serial port and this group; a `WARN` about serial
access must be fixed before running.

## 2. Find the board (read-only)

```bash
tinylm detect
# If detect does not name the board but the port exists:
arduino-cli board list          # with .tools/env.sh sourced
```

Detection asks `arduino-cli board list` for the **FQBN** and falls back to the USB
ids from the board profile. The output now prints the detected FQBN and warns if
it differs from the declared profile. Use the profile that matches the board
silkscreen (Minima vs WiFi).

**One board at a time.** Both Unos share the same USB VID; connect only the board
being tested and pass `--port` if more than one serial device is present.

## 3. Run

```bash
# R4 Minima or WiFi: the model defaults to lm-r4-8b-d48-l2
tinylm run --board uno_r4_wifi --suite smoke --confirm        # first contact, ~1 min
tinylm run --board uno_r4_wifi --suite standard --confirm     # numbers for the paper
tinylm run --board uno_r4_minima --suite standard --confirm   # if the board is a Minima

# R3: the R4 default would not fit; always name the B1 model
tinylm run --board uno_r3 --model mlp-r3-8b-d16 --suite standard --confirm

# Optional ablations on the R4
tinylm run --board uno_r4_wifi --model lm-r4-8b-d64-l3 --suite standard --confirm
tinylm run --board uno_r4_wifi --model lm-r4-4b-d48-l2 --suite standard --confirm
```

On a terminal the run asks three confirmations (USB-only power, nothing wired to
the pins, IDE/serial monitor closed). Without a terminal, pass `--confirm`.

If the board cannot be backed up (the R4 and, in practice, an optiboot R3 cannot
be read back), the run stops and asks whether you have the original sketch. That
answer is recorded in `run.json` under `safety` and shown in the report; pass
`--no-backup-original-known` only when you really have the original sketch. The
repository does **not** silently overwrite a board: it stops before the upload.

After the upload the benchmark waits for the port to reappear and sends `PING`
(with retries) before the golden test, so the R4 native-USB reboot does not cause
a spurious failure.

| Suite | Golden | Accuracy | Latency | Purpose |
|---|---|---|---|---|
| `smoke` | 20 sentences | 40 test sentences | 5 reps | does it work at all |
| `standard` | all golden rows | full test + ood | 20 reps | the numbers for the paper |
| `full` | all | full test + ood | 40 reps | extra statistics |

What the run does, in order: preflight → backup → compile → upload → **golden
test** (firmware vs `infer_int`; any divergence invalidates the run) → accuracy →
latency → memory → restore → manifest.

## 4. Where the results are

```
results/raw/<board>/<model>/<run_id>/
    run.json       environment, commit, hashes, board, golden, accuracy, latency
    accuracy.csv   one row per sentence (target vs predicted)
    latency.csv    one row per repetition (total_us, tok_us, peak_stack)
results/build/<board>/<model>/build.json
    flash/SRAM from the compiler, method="compiler-only", board_attached=false
reports/<date>_<board>_<run_id>/
    report.md, figures/, data/, manifest.json
dist/tinylm-<board>-<model>-<run_id>.zip
    the shareable package
```

Nothing is overwritten: every run gets a new timestamped directory.

## 5. Send the result

```bash
tinylm report --latest --zip
```

prints the package path, its sha256 and a one-line summary. Send the `.zip` plus
the summary and the sha256 as text (WhatsApp/e-mail). The recipient verifies with:

```bash
tinylm verify --package tinylm-<board>-<model>-<run_id>.zip
```

That recomputes every hash inside the zip, cross-checks the model/dataset hashes
against the committed manifests, and fails if anything changed. It is
**tamper-evident**, not tamper-proof: sending the sha256 through a different
channel is what makes it strong.

## 6. Which model runs where

| Board | Model | Result |
|---|---|---|
| Uno R4 Minima / WiFi | `lm-r4-8b-d48-l2` (default) | compiles and links; the paper's R4 model |
| Uno R4 Minima / WiFi | `lm-r4-8b-d64-l3` | compiles and links; the R4 ceiling |
| Uno R4 Minima / WiFi | `lm-r4-4b-d48-l2` | 4-bit ablation, compiles and links |
| Uno R3 | `mlp-r3-8b-d16` (B1) | compiles and links (21 794 B flash, 1 307 B SRAM) |
| Uno R3 | `lm-r3-8b-d16-l1` | does **not** link (2 573 B of 2 048 B) — reported as the limit |

The default is per board: `uno_r3` uses `mlp-r3-8b-d16`, the R4 profiles use
`lm-r4-8b-d48-l2`. Passing an R4 model to the R3 (or the reverse) is refused
before compilation. The R3 has no language model that links; that limit is a
result, not a bug.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| board not detected | close the IDE/serial monitor, try another USB cable, check the port in the OS device manager, pass `--port` explicitly |
| permission denied on `/dev/ttyACM*` | add your user to `uucp` (Arch) or `dialout` (Debian/Ubuntu) and log back in; `tinylm doctor` reports this |
| `COMx`/`ttyACMx` changes after upload | expected on the R4 (native USB); the benchmark waits for it and retries `PING` |
| `no reply from ... within 3s` right after an upload | run the same command again (the board is already flashed) or open the serial monitor once and close it |
| declared board/FQBN mismatch | check the silkscreen; `tinylm detect` now prints the detected FQBN |
| compile fails with missing headers | run `scripts/export_c.py`, or use the committed `artifacts/<model>/headers` |
| two models show the same flash/SRAM | rebuild: `scripts/build_and_flash.py` uses `--clean` to avoid the arduino-cli object cache |
| run stops at the backup step | expected without read-back support; confirm you have the original sketch, or pass `--no-backup-original-known` |
| interrupted run leaves `RUN_IN_PROGRESS` | `tinylm restore --board <id>`, then run again |
| `tinylm verify` reports every hash as mismatched | the checkout converted LF to CRLF; re-clone (`.gitattributes` forces LF) — `verify` now says so explicitly |
| `tinylm report --latest` picks the wrong board | pass `--run results/raw/<board>/<model>/<run_id>/run.json` |

`--dry-run` prints the build/upload commands and stops before the serial
benchmark; it does not leave the board half-tested.

## 8. Honest limits

- Metrics that require the board (latency, stack peak, free RAM, device accuracy)
  exist only after a real run; the committed repository has none.
- `arduino-cli compile` numbers are static sizes, not runtime memory.
- Simulated runs are marked `SIMULATED` and never feed the paper's tables.
