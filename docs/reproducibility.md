# Reproducibility

## 1. Seeds and versions

| Item | Value |
|---|---|
| Task/dataset seed | `20261212` (`config/task.yaml`) |
| Model seeds | 1201–1205 (`config/models/*.yaml`) |
| Python | 3.10–3.13 (developed on 3.12.16) |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.5 |
| pandas / matplotlib | 3.1.2 / 3.11.2 |
| arduino-cli | 1.6.0 (sha256 pinned in `config/toolchain.lock.yaml`) |
| Cores | `arduino:avr@1.8.8`, `arduino:renesas_uno@1.6.0` |
| C compiler (golden host) | any C11 compiler (`cc`/`gcc`/`clang`) |

`requirements.lock` pins every [bench] dependency **with sha256 hashes** for
CPython 3.12 on Linux. `setup.sh` tries the hashed install first and falls back to
`requirements.txt` on other platforms; the fallback is announced, never silent.

## 2. Command behind every number

| Number in the paper | Command |
|---|---|
| dataset sizes and hashes | `python scripts/gen_dataset.py --language en` -> `data/generated/manifest.json` |
| float accuracy | `python scripts/train.py --model config/models/<id>.yaml` -> `runs/<id>/metrics.json` |
| quantized accuracy (device reference) | `python scripts/quantize.py --model config/models/<id>.yaml` -> `runs/<id>/quant.json` |
| flash/SRAM prediction | `python scripts/export_c.py --model config/models/<id>.yaml` -> `artifacts/<id>/headers/budget.json` |
| compiler flash/SRAM | `python scripts/build_and_flash.py --board <board> --model <id>` -> `results/build/<board>/<id>/build.json` |
| on-device accuracy, latency, memory | `tinylm run --board <board> --suite standard` -> `results/raw/<board>/<id>/<run>/` |
| tables and figures | `tinylm report --latest` (or `python scripts/make_report.py --latest`) |
| artifact integrity | `tinylm verify` |

## 3. Determinism

- The dataset generator is seeded; regenerating produces byte-identical files and
  the manifest records each split's sha256.
- Training uses fixed seeds plus `torch.manual_seed`; the best epoch (by
  validation exact match) is restored before saving.
- Quantization is deterministic: scales and requant multipliers are integer
  data derived from a calibration pass over the training split.
- The exported headers are byte-identical for the same `model_q.npz` and task
  (`tests/test_golden_host.py::test_headers_are_deterministic`).
- Every run manifest stores the model, header and dataset hashes, the git commit
  and the environment.

## 4. What is verified and what is not

**Collected without a board** (`no board`):

- the integer NumPy reference and the C kernel agree **bit for bit** on the
  golden sentences of **all five shipped artifacts** (8-bit, 4-bit and the MLP
  classifier), built by the host test;
- the shipped artifacts reproduce the accuracies in `artifacts/README.md`
  (test 0.924 / ood 0.876 for `lm-r3-8b-d16-l1`);
- flash and static SRAM from `arduino-cli compile` for all five models
  (`results/build/`, `"method": "compiler-only"`, `"board_attached": false`);
- `pytest` passes without a board and without PyTorch (except the tests marked
  `needs_torch`, which are skipped automatically);
- the simulator runs the same kernel through the same serial protocol (marked
  `SIMULATED`).

**Requires a board — not collected yet** (`on board`):

- latency per token and end to end, measured with `micros()` on the device;
- peak stack and free RAM at runtime;
- accuracy and golden test executed on the device;
- a verified backup/restore on a real board, plus the R3/R4 read-back support
  and the R4 USB PID;
- everything listed as `[VERIFICAR]` in `docs/hardware_notes.md` and
  `docs/architecture.md` §17.

No number in this repository was typed by hand.

## 5. Reproducing a table

```bash
git checkout <commit>            # the commit recorded in the run manifest
python scripts/gen_dataset.py --language en
python scripts/train.py --model config/models/lm-r4-8b-d48-l2.yaml
python scripts/quantize.py --model config/models/lm-r4-8b-d48-l2.yaml
python scripts/export_c.py --model config/models/lm-r4-8b-d48-l2.yaml
tinylm run --board uno_r4_minima --suite standard --confirm
# R3 (the only model that links there):
tinylm run --board uno_r3 --model mlp-r3-8b-d16 --suite standard --confirm --no-backup-original-known
tinylm report --latest
tinylm verify
```

`tinylm report` rebuilds the tables and figures from `results/raw` only; deleting
`reports/` and regenerating produces the same content (except the generation
timestamp).
