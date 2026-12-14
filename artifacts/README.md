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

## Measured results (quantized, integer reference)

| Model | Board | val | test | ood | Fits |
|---|---|---|---|---|---|
| `mlp-r3-8b-d16` | Uno R3 | 0.989 | 0.946 | 0.918 | flash yes, **SRAM no** |
| `lm-r3-8b-d16-l1` | Uno R3 | 0.891 | 0.924 | 0.876 | flash yes, **SRAM no** |
| `lm-r4-8b-d48-l2` | Uno R4 | 0.946 | 0.913 | 0.856 | yes |
| `lm-r4-8b-d64-l3` | Uno R4 | 1.000 | 0.978 | 0.897 | yes |
| `lm-r4-4b-d48-l2` | Uno R4 | 0.696 | 0.511 | 0.557 | yes (4-bit ablation) |

Two different questions are reported for the R3:

- **Budget (prediction):** both rows exceed the conservative 1 024 B model budget,
  so `export_c.py` refuses the header unless `--allow-overflow` is passed and
  `budget.json` stays `"fits": false`.
- **Compiler (measurement):** with arduino-cli 1.6.0 the MLP **links**
  (21 796 B flash / 1 307 B SRAM, 741 B left for the stack) while `lm-r3-8b-d16-l1`
  **does not link** (`data section exceeds available space`). The reports are in
  `results/build/uno_r3/`.

That is the honest limit the paper discusses: on a 2 KB SRAM part, at `ctx=12`,
the non-generative baseline fits and the causal LM does not.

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
