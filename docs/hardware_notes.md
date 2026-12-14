# Hardware notes

## 1. What the two Unos offer

| | Uno R3 | Uno R4 Minima / WiFi |
|---|---|---|
| MCU | ATmega328P, 8 bit, 16 MHz | Renesas RA4M1, Cortex-M4F, 48 MHz |
| SRAM | 2 KB | 32 KB |
| Flash | 32 KB (bootloader ~0.5 KB) | 256 KB |
| Non-volatile data | 1 KB EEPROM (**never written**) | 8 KB data flash (**never written**) |
| FPU | no | single precision |
| Multiplier | 8×8 hardware, no fast 16×16 | hardware 32×32 |
| Recovery | bootloader untouched, reset via DTR | double tap reset -> DFU |

`config/boards/*.yaml` holds these numbers together with the source URL and the
retrieval date; the code reads them, so a wrong profile breaks the build instead
of silently producing wrong budgets.

**Still to verify on the physical boards** (`[VERIFICAR]`): the exact usable
flash window (compiler report), the R4 USB PID, the RA4M1 read-back support, and
the flash endurance figures used to calibrate the upload counter.

## 2. Why the R3 is the hard case

The model budget on the R3 is not "2 KB minus a little":

- the `.data`/`.bss` of the sketch, the serial buffer and the stack share the
  same 2 KB;
- the kernel keeps static buffers (activations, Q/K/V, FFN row, scores, logits)
  and refuses dynamic allocation on purpose;
- weights must stay in `PROGMEM` and every read goes through `pgm_read_*`.

`src/tinylm/export/budget.py` predicts:

```
sram = 6 * ctx * d_model          # x, h, q, k, v, context
     + ctx * d_ff                 # FFN row
     + 4 * ctx                    # scores + exp tables
     + vocab                      # logits
     + 100                        # protocol and grammar pointers
     + 80 * n_layers              # per-layer pointer table
```

For `lm-r3-8b-d16-l1` (`d=16`, `ctx=12`, `d_ff=64`, `vocab=216`) that is
**2 364 B** against the 1 024 B model budget of the profile: the R3 rows of the
ladder are reported as **not fitting**, which is a result, not a bug.

## 3. How flash and SRAM are measured

1. **Static prediction** — `scripts/export_c.py` writes `budget.json` and refuses
   a header that cannot fit (unless `--allow-overflow`, used to measure the
   limit).
2. **Compiler report** — `scripts/build_and_flash.py` parses the `arduino-cli`
   output and stores `flash_bytes`, `flash_max`, `sram_bytes` and `sram_free`
   under `results/build/<board>/<model>/build.json`.
3. **Runtime** — the sketch reports `MEM sram_model=... free_ram=...`; on AVR the
   stack high-water mark is sampled from the stack pointer after every command
   and returned as `peak_stack`. On the R4 it is returned as `0`, which the
   report renders as **not measured**.

Nothing in the report is estimated: a missing number stays missing.

## 4. Measured budgets (committed artifacts)

| Model | Board | Weights | Flash (est.) / max | Work SRAM / budget | Fits |
|---|---|---|---|---|---|
| `mlp-r3-8b-d16` | R3 | 13 824 B | 20 768 / 28 672 | 1 148 / 1 024 | flash yes, SRAM **no** |
| `lm-r3-8b-d16-l1` | R3 | 10 240 B | 16 032 / 28 672 | 2 364 / 1 024 | flash yes, SRAM **no** |
| `lm-r4-8b-d48-l2` | R4 | 77 400 B | 85 664 / 245 760 | 6 284 / 16 384 | yes |
| `lm-r4-8b-d64-l3` | R4 | 177 240 B | 188 768 / 245 760 | 8 284 / 16 384 | yes |
| `lm-r4-4b-d48-l2` | R4 | 38 712 B | 47 168 / 245 760 | 6 284 / 16 384 | yes |

The flash numbers include the weights plus a 4 KB allowance for the kernel; the
compiler report from the board replaces the estimate in the paper's table.

### Compiler output — collected **without a board**

These are link-time sizes printed by `arduino-cli 1.6.0` + `avr-gcc` /
`arm-none-eabi-gcc`; the board does not need to be connected. Every report is
stored in `results/build/<board>/<model>/build.json` with

```json
"method": "compiler-only",
"board_attached": false
```

and the raw compiler lines, so the provenance travels with the numbers. Every
build runs `arduino-cli compile --clean`: the CLI cache is keyed by sketch + FQBN,
not by the generated headers, so without it a second model would silently reuse
the first model's objects.

| Model | Board | Flash used / max | SRAM used / max | Result |
|---|---|---|---|---|
| `mlp-r3-8b-d16` | Uno R3 | 21 796 / 32 256 B (68 %) | 1 307 / 2 048 B (64 %), 741 B left for the stack | **links** |
| `lm-r3-8b-d16-l1` | Uno R3 | 19 144 B before linking | 2 573 / 2 048 B (125 %) | **does not link**: `data section exceeds available space` |
| `lm-r4-8b-d48-l2` | Uno R4 Minima | 124 156 / 262 144 B (47 %) | 10 136 / 32 768 B (31 %) | **links** |
| `lm-r4-8b-d48-l2` | Uno R4 WiFi | 136 996 / 262 144 B (52 %) | 12 936 / 32 768 B (39 %) | **links** |
| `lm-r4-8b-d64-l3` | Uno R4 | 227 332 / 262 144 B (87 %) | 12 056 / 32 768 B (37 %) | **links** |
| `lm-r4-4b-d48-l2` | Uno R4 | 85 684 / 262 144 B (33 %) | 10 136 / 32 768 B (31 %) | **links** |

This answers "does the firmware fit", not "how fast does it run". The R3 is not a
dead end: the non-generative baseline links with 741 B to spare, while the causal
LM at `ctx=12` does not. The 1 024 B `model_budget` of the profile is a
conservative design target, which is why `export_c.py` still flags the MLP as
"over budget" even though the compiler proves it links.

### Provenance: collected without a board vs on the board

| Information | How it was obtained | Board? |
|---|---|---|
| Dataset size and sha256 | `scripts/gen_dataset.py` -> `data/generated/manifest.json` | **no board** |
| Float accuracy (val/test/ood) | training on the host, `scripts/train.py` | **no board** |
| Quantized accuracy | `tinylm.infer_int` (integer NumPy, bit-exact with the C kernel) | **no board** |
| Flash and static SRAM | `arduino-cli compile` (link-time sizes, table above) | **no board** |
| C kernel == integer reference | golden host: gcc compiles the kernel on the PC | **no board** |
| Full pipeline (protocol, CSVs, report) | `tinylm run --board sim`, marked `SIMULATED` | **no board** |
| Latency per token / end to end | `micros()` inside the firmware | **on board** |
| Peak stack and free RAM | the sketch's stack probe (AVR) | **on board** |
| Accuracy on the device | serial benchmark | **on board** |
| Golden test on hardware | comparison on the device | **on board** |
| Verified backup/restore | the board adapter | **on board** |

No row marked "on board" has been collected yet: no latency, no stack peak and no
device accuracy exist in this repository.

## 5. Serial

- 115200 baud on both boards.
- The R3 goes through the ATmega16U2; the R4 uses native USB CDC.
- The host waits for one reply line with a 3 s timeout, so a stuck device never
  hangs the benchmark.
- On Linux the user must be in `dialout` (Ubuntu/Fedora) or `uucp` (Arch);
  `tinylm doctor` prints the exact command and does not run it.
