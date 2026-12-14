# Running the benchmark on a real board

Applies to the **Uno R3** and the **Uno R4 Minima / WiFi**, on Linux, macOS or
Windows. No board is required to *prepare* anything: setup, compilation and the
golden host test all run without one.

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
(sha256 checked). `tinylm doctor` finds the pinned binary even without sourcing
`.tools/env.sh`.

## 2. Find the board (read-only)

```bash
tinylm detect
```

Detection asks `arduino-cli board list` for the **FQBN** and falls back to the USB
ids from the board profile. The declared board must match the detected FQBN
before anything is written: asking for `uno_r4_minima` while a WiFi board is
plugged aborts in the preflight.

## 3. Run

```bash
tinylm run --board uno_r4_wifi --suite smoke        # first contact, ~1 min
tinylm run --board uno_r4_wifi --suite standard     # numbers for the paper
tinylm run --board uno_r3       --suite standard    # runs the B1 baseline
```

On a terminal the run asks three confirmations (USB-only power, nothing wired to
the pins, IDE/serial monitor closed). Without a terminal, pass `--confirm`.

If the board cannot be backed up (the R4 and, in practice, an optiboot R3 cannot
be read back), the run stops and asks whether you have the original sketch. That
answer is recorded in `run.json` under `safety` and shown in the report.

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
| Uno R3 | `mlp-r3-8b-d16` (B1) | compiles and links (21 796 B flash, 1 307 B SRAM) |
| Uno R3 | `lm-r3-8b-d16-l1` | does **not** link (2 573 B of 2 048 B) — reported as the limit |

`tinylm run --board uno_r3` uses the B1 automatically; to force another model use
`--model <id>`.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| board not detected | close the IDE/serial monitor, try another USB cable, check the port in the OS device manager |
| permission denied on `/dev/tty*` | add your user to `dialout`/`uucp` and log back in |
| `COMx` changes after upload | expected on the R4 (native USB); the benchmark waits for it to reappear |
| compile fails with missing headers | run `scripts/export_c.py`, or use the committed `artifacts/<model>/headers` |
| two models show the same flash/SRAM | rebuild: `scripts/build_and_flash.py` uses `--clean` to avoid the arduino-cli object cache |
| run stops at the backup step | expected without read-back support; confirm you have the original sketch |
| interrupted run leaves `RUN_IN_PROGRESS` | `tinylm restore --board <id>`, then run again |

## 8. Honest limits

- Metrics that require the board (latency, stack peak, free RAM, device accuracy)
  exist only after a real run; the committed repository has none.
- `arduino-cli compile` numbers are static sizes, not runtime memory.
- Simulated runs are marked `SIMULATED` and never feed the paper's tables.
