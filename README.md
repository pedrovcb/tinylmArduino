**English** | [Português (Brasil)](README.pt-BR.md)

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
tinylm detect                                     # read-only board scan
tinylm run --board uno_r4_minima --suite smoke --confirm
tinylm report --latest                            # Markdown report + figures
```

`setup.sh` installs everything locally (`.venv`, `.tools/arduino`), pinned by
sha256, and never uses sudo or touches the Arduino IDE.

## The ladder

| Model | Board | Type | Params | val | test | ood | Fits |
|---|---|---|---|---|---|---|---|
| `mlp-r3-8b-d16` | Uno R3 | bag-of-words MLP | 14.7 K | 0.989 | 0.946 | 0.918 | flash yes, **SRAM no** |
| `lm-r3-8b-d16-l1` | Uno R3 | 1-layer causal LM | 10.5 K | 0.891 | 0.924 | 0.876 | flash yes, **SRAM no** |
| `lm-r4-8b-d48-l2` | Uno R4 | 2-layer causal LM | 77.4 K | 0.946 | 0.913 | 0.856 | yes |
| `lm-r4-8b-d64-l3` | Uno R4 | 3-layer causal LM | 177.2 K | 1.000 | 0.978 | 0.897 | yes |
| `lm-r4-4b-d48-l2` | Uno R4 | 4-bit ablation | 77.4 K | 0.696 | 0.511 | 0.557 | yes |

Accuracies are exact match of the full command, measured with the **integer
reference** (`tinylm.infer_int`), which is what the device runs. The R3 rows are
honest negative results: the flash fits, the static SRAM working set does not fit
the 1 KB model budget of a 2 KB SRAM part at `ctx=12`. See
`docs/hardware_notes.md` and `artifacts/README.md`.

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

## How correctness is enforced

- **One integer contract.** The firmware, the NumPy reference (`infer_int`) and
  the exporter share the same fixed-point scheme. `tests/test_golden_host.py`
  compiles the real C kernel on the PC and compares it token by token with the
  reference (0 divergences on the 60 golden sentences of the shipped artifact).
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
  this revision). Everything that requires hardware is listed as `[VERIFICAR]` in
  `docs/reproducibility.md`.
- PT-BR extension: templates and a separate vocabulary are committed; training PT
  models and spelled Portuguese numbers are future work.

## License

MIT — see [`LICENSE`](LICENSE).
