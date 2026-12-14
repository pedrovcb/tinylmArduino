# Benchmark protocol

Everything the benchmark does is defined here so a run can be audited later.
The implementation is `src/tinylm/bench/runner.py`.

## 1. Order of operations

```
doctor -> detect (read-only) -> preflight -> backup -> build -> upload
       -> golden test -> accuracy -> latency -> memory -> restore -> report
```

The restore is registered on the run session, so it also executes on failure,
Ctrl-C or SIGTERM. A lockfile (`RUN_IN_PROGRESS`) prevents a second run from
starting on top of an unfinished one.

## 2. Suites

| Suite | Golden | Accuracy | Latency reps | Warm-up | Purpose |
|---|---|---|---|---|---|
| `smoke` | 20 | 40 test sentences | 5 | 2 | first contact, "does it work at all" |
| `standard` | all committed golden rows | full test + ood | 20 | 3 | the numbers for the paper |
| `full` | all | full test + ood | 40 | 5 | extra repetitions for the statistics |

Upload limits (`config/safety.yaml`, `smoke 4 / standard 20 / full 60`) are
enforced by the upload counter, which persists per board between runs.

## 3. Golden test (must pass first)

The device is asked every sentence of `artifacts/<model>/golden.json` and its
tokens are compared with `tinylm.infer_int`, the integer NumPy reference. **One
divergence invalidates the whole run**: the firmware would not be running the
model the article describes. `run.json` records `golden.passed` and the rows.

## 4. Accuracy

Every sentence of the split is sent in order, no sampling, no shuffling. A
command is correct only if the full token sequence matches the target
(exact match). Rejection of out-of-scope input counts as correct when the target
is `UNKNOWN`. Invalid commands emitted are counted separately and must stay at
zero thanks to the grammar mask.

## 5. Latency

- The sentences used for latency are the fixed list in
  `bench/test_sentences/latency_en.txt` (20 sentences, all intents).
- Warm-up passes are executed first and discarded.
- Each repetition sends every sentence once; the device measures with
  `micros()` around the inference call and reports `t_us` (end to end) and
  `tok_us` (per emitted token).
- Statistics: mean, standard deviation, min, max, p50 and p95 over all
  repetitions. The number of repetitions is recorded (`reps`, `warmup`).

## 6. Memory

- Static model SRAM: reported by the firmware (`MEM`), computed by the kernel.
- Free RAM: reported by the firmware (AVR only).
- Peak stack: sampled stack pointer after each command (AVR only). On boards
  where it cannot be measured the value is `0` and the report says
  **not measured**.
- Compiler numbers: `results/build/<board>/<model>/build.json`.

## 7. What invalidates a measurement

- Any golden-test divergence.
- A run without a verified restore at the end (the board may be left changed).
- Latency measured through the simulator (marked `SIMULATED`, never paper data).
- A serial retry or timeout: the affected sample is dropped and the anomaly is
  recorded in `run.json`.
- Changing the dataset, the model or the headers between accuracy and latency
  measurements — the manifest hashes catch that.

## 8. Result files

```
results/raw/<board>/<model>/<run_id>/
    run.json        manifest: environment, hashes, device, golden, accuracy, latency
    accuracy.csv    split, text, target, predicted, correct
    latency.csv     repetition, text, tokens, total_us, tok_us, peak_stack
```

Simulated runs live under `results/raw/sim/`, which is git-ignored: they are
useful for development and never become evidence.
