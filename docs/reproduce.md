# Reproduce this repository from scratch

## 1. Clone and set up (no root, nothing global)

```bash
git clone https://github.com/pedrovcb/tinylmArduino
cd tinylmArduino
./setup.sh                 # Windows: .\setup.ps1
source .venv/bin/activate
```

`setup.sh` creates a local `.venv`, installs the `[bench]` extra from the hashed
lock file, downloads the pinned `arduino-cli` into `.tools/arduino` (sha256
checked) and installs the pinned board cores there. It never touches the Arduino
IDE or a globally installed `arduino-cli`, and it never asks for sudo.

`./setup.sh --tools-only` skips the venv and installs only the pinned toolchain
(it needs PyYAML for the Python that reads `config/toolchain.lock.yaml`). That is
the exact path the CI uses for the compile-only job, so CI and users install the
same bytes from the same lock file — no third-party GitHub Action in between.

## 2. First run without a board

```bash
tinylm doctor                              # diagnoses the machine, prints exact fixes
tinylm run --board sim --suite smoke       # virtual device, same C kernel
tinylm report --latest                     # Markdown report + figures
tinylm verify                              # recompute artifact hashes
```

The simulated report is watermarked **SIMULATED**: the timings are host timings
and never become paper data.

## 3. With a borrowed board

```bash
tinylm detect                              # read-only scan
tinylm run --board uno_r4_minima --suite smoke --confirm
tinylm run --board uno_r4_minima --suite standard --confirm
tinylm report --latest
```

Preflight checklist (also in `docs/safety.md`):

1. ask the owner what the board runs and whether they have the original sketch;
2. remove shields, wires, sensors and motors;
3. USB cable only, straight into the machine;
4. close the IDE and the serial monitor;
5. confirm the detected board matches the requested profile;
6. run `smoke` first, then `standard`;
7. when done, check "restore verified" and hand the report to the owner.

If the process is interrupted, `tinylm restore --board <id>` puts the backup back.

## 4. Retraining the ladder (needs the [train] extra)

```bash
pip install -e ".[train]"
python scripts/gen_dataset.py --language en
for m in mlp-r3-8b-d16 lm-r3-8b-d16-l1 lm-r4-8b-d48-l2 lm-r4-8b-d64-l3 lm-r4-4b-d48-l2; do
  python scripts/train.py   --model config/models/$m.yaml
  python scripts/quantize.py --model config/models/$m.yaml
  python scripts/export_c.py --model config/models/$m.yaml
done
python scripts/pack_artifacts.py
```

Training the whole ladder takes minutes on a laptop CPU (no GPU needed).

## 5. What each stage proves

| Stage | Proves | Board? |
|---|---|---|
| `pytest` | dataset has no leakage, quantization error is bounded, the integer reference is exact, the C kernel matches it on the host, the safety lint passes | **no board** |
| `tinylm verify` | the committed artifacts were not altered and match model/headers/metrics | **no board** |
| `scripts/build_and_flash.py` | the firmware fits: flash and static SRAM from the compiler/linker | **no board** |
| `tinylm run --board sim` | the whole pipeline works end to end (not the hardware numbers) | **no board** |
| `tinylm run --board <uno>` | on-device accuracy, latency, memory, and the restore | **on board** |
| `tinylm report` | every number in the report came from `results/raw` | **no board** |

## 6. Timing expectations

Measured on the development machine (x86_64 laptop, CPU only, Python 3.12):

- full test suite: under a minute;
- training one model: ~1–6 minutes depending on size (M-R4b is the slowest);
- quantization + export: seconds;
- `smoke` on the simulator: seconds.

Time for `standard` on real hardware must be measured and recorded here once the
boards are available (`[VERIFICAR]`).
