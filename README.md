**English** | [Português (Brasil)](README.pt-BR.md)

> **Professor (pt-BR):** Windows + Arduino Uno R4 WiFi step-by-step guide: [`GUIA_R4_WIFI_WINDOWS.md`](GUIA_R4_WIFI_WINDOWS.md).

# tinylmArduino

Tiny language models for natural-language command parsing on the **Arduino Uno R3**
(ATmega328P) and **Arduino Uno R4** (Renesas RA4M1).

Given a command such as *"go forward thirty centimeters"*, a model with tens of
thousands of parameters runs **entirely on the microcontroller** — no cloud, no
FPU on the R3 — and emits a short structured command such as `FWD 30`. Every model
of the ladder goes through the same pipeline: dataset generation, training,
integer quantization, C export, firmware, on-device benchmark and a report
generated from the raw results.

This repository accompanies the paper *Tiny Language Models for Entry-Level
Robotics* (CROS 2027) and is the source of every number in it: no result is typed
by hand.

## Quickstart

```bash
git clone https://github.com/pedrovcb/tinylmArduino
cd tinylmArduino
./setup.sh                                        # Windows: .\setup.ps1
source .venv/bin/activate
tinylm doctor                                     # diagnoses the machine
tinylm run --board sim --suite smoke              # first run, no board needed
tinylm detect                                     # read-only board scan (prints the FQBN)
tinylm run --board uno_r4_minima --suite smoke --confirm
tinylm report --latest                            # Markdown report + figures
```

`setup.sh` installs everything locally (`.venv`, `.tools/arduino`), pinned by
sha256, and never uses sudo or touches the Arduino IDE. On Linux the serial
device belongs to `uucp` (Arch) or `dialout` (Debian/Ubuntu); `tinylm doctor`
warns and prints the exact `usermod` command. For manual `arduino-cli` commands,
`source .tools/env.sh` once.

## The ladder

Every column below was collected **without a board attached** (see the table
right after): accuracy from the integer NumPy reference, sizes from the compiler.

| Model | Board | Type | Params | val | test | ood | Budget (1 KB) | Compiler (no board) |
|---|---|---|---|---|---|---|---|---|
| `mlp-r3-8b-d16` | Uno R3 | bag-of-words MLP | 14.7 K | 0.989 | 0.946 | 0.918 | above (1 148 B) | **links** — 21 794 B flash, 1 307 B SRAM |
| `lm-r3-8b-d16-l1` | Uno R3 | 1-layer causal LM | 10.5 K | 0.891 | 0.924 | 0.876 | above (2 364 B) | **does not link** — 2 573 B of 2 048 B |
| `lm-r4-8b-d48-l2` | Uno R4 | 2-layer causal LM | 77.4 K | 0.946 | 0.913 | 0.856 | within | links — 124 156 B flash, 10 136 B SRAM |
| `lm-r4-8b-d64-l3` | Uno R4 | 3-layer causal LM | 177.2 K | 1.000 | 0.978 | 0.897 | within | links — 227 332 B flash, 12 056 B SRAM |
| `lm-r4-4b-d48-l2` | Uno R4 | 4-bit ablation | 77.4 K | 0.696 | 0.511 | 0.557 | within | links — 91 356 B flash, 10 136 B SRAM |

Two different questions are reported separately. **Budget** is the conservative
1 KB model budget of the R3 profile, used by `export_c.py` before compiling.
**Compiler** is the actual link result of `arduino-cli 1.6.0`, stored in
`results/build/<board>/<model>/build.json` with `"method": "compiler-only"` and
`"board_attached": false`.

That is why the R3 pair is interesting rather than simply negative: on a 2 KB
SRAM part at `ctx=12`, the non-generative baseline **links** (741 B still left for
the stack) while the causal LM does not.

## What was collected without a board

| Information | How it was obtained | Board? |
|---|---|---|
| Dataset size and sha256 | `scripts/gen_dataset.py` -> `data/generated/manifest.json` | **no board** |
| Float accuracy (val/test/ood) | training on the host, `scripts/train.py` | **no board** |
| Quantized accuracy | `tinylm.infer_int` (integer NumPy, bit-exact with the C kernel) | **no board** |
| Flash and static SRAM | `arduino-cli compile` (link-time sizes) | **no board** |
| C kernel == integer reference | golden host: gcc compiles the kernel on the PC | **no board** |
| Full pipeline (protocol, CSVs, report) | `tinylm run --board sim`, marked `SIMULATED` | **no board** |
| Latency per token / end to end | `micros()` inside the firmware | **on board** |
| Peak stack and free RAM | the sketch's stack probe (AVR) | **on board** |
| Accuracy on the device | serial benchmark | **on board** |
| Golden test on hardware | comparison on the device | **on board** |
| Verified backup/restore | the board adapter | **on board** |

There is **no on-board measurement in this repository yet**: no latencies, no
stack peaks, no device accuracy. Everything that needs a board is listed as
`[VERIFICAR]` in `docs/reproducibility.md` and is filled in by the first
`tinylm run --suite standard` on each board.

`B0` (keyword rules, no model) is also part of the ladder and is implemented in
Python (`src/tinylm/baselines/rules.py`) for reference accuracy.

## What is in the box

| Folder | Contents |
|---|---|
| `config/` | task grammar, one YAML per model, one per board, safety rules and the toolchain lock |
| `data/` | phrase templates (EN + pt-BR) and the generated train/val/test/ood splits |
| `src/tinylm/` | dataset, models, training, quantization, integer reference, export, device adapters, safety layer, benchmark, report, simulator and CLI |
| `firmware/` | portable C kernel, shared serial protocol and sketches for the R3 and R4 |
| `artifacts/` | quantized models, generated headers, golden set and sha256 manifest |
| `results/` | raw CSVs and build reports (hardware runs only) |
| `tests/` | everything that runs without a board, including the golden host test |
| `docs/` | architecture, task/grammar, ladder, hardware, bench protocol, safety, reproducibility and reproduction |

## Running on a board

```bash
tinylm doctor                              # checks the machine, prints exact fixes
tinylm detect                              # read-only: FQBN + port of the board
tinylm run --board uno_r4_wifi --suite standard --confirm
tinylm run --board uno_r3 --model mlp-r3-8b-d16 --suite standard --confirm
tinylm report --latest --zip               # one shareable .zip + summary + sha256
```

The default model is per board (`uno_r3` → `mlp-r3-8b-d16`, R4 →
`lm-r4-8b-d48-l2`); an R4 model on the R3 is refused before compiling. Connect
one board at a time, or pass `--port` explicitly. The run asks three
confirmations, backs up when possible, compiles, uploads, waits for the port,
sends `PING` with retries, and runs the **golden test first** — if the firmware
does not reproduce the integer reference, the run is invalid. On the R4 (and an
optiboot R3) the original firmware cannot be read back: the run stops and asks
whether you have the original sketch before writing. Results land in:

| Path | Contents |
|---|---|
| `results/raw/<board>/<model>/<run_id>/` | `run.json`, `accuracy.csv`, `latency.csv` |
| `results/build/<board>/<model>/build.json` | flash/SRAM from the compiler (no board needed) |
| `reports/<date>_<board>_<run_id>/` | `report.md`, figures, raw data |
| `dist/tinylm-<board>-<model>-<run>.zip` | the package you send; `tinylm verify --package` re-checks it |

The Uno R4 WiFi (native USB + 12x8 LED matrix) is supported; the matrix is not
used by the benchmark firmware, which only drives `LED_BUILTIN` and the serial
port. Step-by-step guides: [`docs/run_on_board.md`](docs/run_on_board.md)
(English) and [`docs/windows_r4.md`](docs/windows_r4.md) (português, Windows +
R4 WiFi).

## How correctness is enforced

- **One integer contract.** The firmware, the NumPy reference (`infer_int`) and
  the exporter share the same fixed-point scheme. `tests/test_golden_host.py`
  compiles the real C kernel on the PC and compares it token by token with the
  reference (0 divergences on the golden sentences of all five shipped artifacts,
  including the 4-bit and MLP paths).
- **Grammar mask.** Decoding is restricted at every step, so an invalid command
  cannot be emitted (verified by `tests/test_grammar.py`).
- **No leakage.** Splits are assigned per template; a phrasing used in training
  never appears in val/test, and the OOD split is made of unseen phrasings,
  out-of-scope commands and off-grid numbers.
- **Budgets before compilation.** `export_c.py` refuses a model that cannot fit
  the board (with `--allow-overflow` to measure and report the limit).

## Safety on borrowed boards

Only the application area of the flash is written, through the board's own
bootloader. The original firmware is backed up first, restored at the end (also
on Ctrl-C or failure) and every write is recorded in `audit.jsonl`. Bootloaders,
fuses, lock bits, EEPROM/NVS and any pin other than `LED_BUILTIN` are never
touched; the firmware is linted for that before every build. See
[`docs/safety.md`](docs/safety.md).

## Documentation

| Document | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | the repository contract |
| [`docs/task_and_grammar.md`](docs/task_and_grammar.md) | task, intents, output grammar, discretization |
| [`docs/model_ladder.md`](docs/model_ladder.md) | models, integer design decisions, budgets |
| [`docs/hardware_notes.md`](docs/hardware_notes.md) | R3/R4 limits, memory, how to measure |
| [`docs/bench_protocol.md`](docs/bench_protocol.md) | suites, golden test, latency, invalidation |
| [`docs/safety.md`](docs/safety.md) | rules, backup/restore, lending checklist |
| [`docs/reproducibility.md`](docs/reproducibility.md) | seeds, versions, command behind every number |
| [`docs/reproduce.md`](docs/reproduce.md) | end-to-end reproduction |

## Status

- Dataset, training, quantization, integer reference, C kernel, export, safety
  layer, simulator, CLI, benchmark and report generator: **implemented and tested
  without hardware**.
- On-device runs: **not done yet** (no board attached to the machine that built
  this revision). The flash/SRAM numbers are compiler output, not board
  measurements; every on-board metric is listed as `[VERIFICAR]` in
  `docs/reproducibility.md`.
- PT-BR extension: templates and a separate vocabulary are committed; training PT
  models and spelled Portuguese numbers are future work.

## License

MIT — see [`LICENSE`](LICENSE).
