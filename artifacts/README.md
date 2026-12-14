# Artifacts

Everything needed to run the benchmark **without training and without PyTorch**:
`tinylm run --board sim` (or a real board) works straight from this directory.

One folder per model of the ladder, each containing:

| File | Contents |
|---|---|
| `model_q.npz` | quantized weights, per-tensor scales, requant multipliers, int32 biases |
| `headers/model_data.h` | the same weights as C arrays (`PROGMEM` on AVR) |
| `headers/model_config.h` | dimensions, requant constants, grammar tables, softmax LUT |
| `headers/budget.json` | predicted flash/SRAM and whether the model fits the board |
| `metrics.json` | float training metrics (val/test/ood, history) |
| `quant.json` | quantized metrics, measured with `infer_int` — the device reference |
| `spec.json` | architecture and training hyperparameters |
| `vocab.json` | the model's vocabulary |
| `golden.json` | fixed sentences used by the golden test on hardware |

`manifest.json` records the size and sha256 of every file; `tinylm verify`
recomputes them and fails if anything changed.

## Accuracy — `infer_int` (no board)

`infer_int` is the integer NumPy reference the firmware must reproduce bit for
bit. These are its numbers, not device measurements.

| Model | Board | val | test | ood | Budget (1 KB) |
|---|---|---|---|---|---|
| `mlp-r3-8b-d16` | Uno R3 | 0.989 | 0.946 | 0.918 | above (1 148 B) |
| `lm-r3-8b-d16-l1` | Uno R3 | 0.891 | 0.924 | 0.876 | above (2 364 B) |
| `lm-r4-8b-d48-l2` | Uno R4 | 0.946 | 0.913 | 0.856 | within |
| `lm-r4-8b-d64-l3` | Uno R4 | 1.000 | 0.978 | 0.897 | within |
| `lm-r4-4b-d48-l2` | Uno R4 | 0.696 | 0.511 | 0.557 | within (4-bit ablation) |

## Compiler — no board

Link-time sizes from `arduino-cli 1.6.0`; reports in `results/build/` with
`"method": "compiler-only"` and `"board_attached": false`.

| Model | Flash used / max | SRAM used / max | Result |
|---|---|---|---|
| `mlp-r3-8b-d16` | 21 796 / 32 256 B | 1 307 / 2 048 B (741 B for the stack) | **links** |
| `lm-r3-8b-d16-l1` | 19 144 B before linking | 2 573 / 2 048 B | **does not link** |
| `lm-r4-8b-d48-l2` | 124 156 / 262 144 B | 10 136 / 32 768 B | links |
| `lm-r4-8b-d64-l3` | 227 332 / 262 144 B | 12 056 / 32 768 B | links |
| `lm-r4-4b-d48-l2` | 85 684 / 262 144 B | 10 136 / 32 768 B | links |

The budget is a conservative design target used before compiling; the compiler is
the fact. On a 2 KB SRAM part at `ctx=12` the non-generative baseline links and
the causal LM does not — that is the limit the paper discusses.

**Nothing here was measured on a board.** Latency, stack peak, free RAM and
device accuracy require hardware and do not exist in this release.

Accuracy of the quantized models was measured with `tinylm.infer_int` (NumPy,
integer only), not with the float model. The golden host test checks that the C
kernel reproduces those outputs bit for bit on the host.

## Regenerating

```bash
python scripts/gen_dataset.py --language en
python scripts/train.py --model config/models/<id>.yaml
python scripts/quantize.py --model config/models/<id>.yaml
python scripts/export_c.py --model config/models/<id>.yaml
python scripts/pack_artifacts.py
```

Needs the `[train]` extra (PyTorch). The committed artifacts were produced with
the seeds in `config/models/*.yaml` and are deterministic.
