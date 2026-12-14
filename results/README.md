# Results (local only)

`results/` is **not versioned**. Every run, compiler report, table, figure and
summary is generated locally on the machine that executed the tests:

```
results/
├── raw/<board>/<model_id>/<run_id>/   # run.json, accuracy.csv, latency.csv
├── build/<board>/<model_id>/build.json # arduino-cli flash/SRAM report
├── tables/                            # optional LaTeX tables
├── figures/                           # optional generated figures
└── SUMMARY.md                         # one row per run
```

Nothing here is edited by hand. `tinylm report --latest --zip` builds the full
report and the shareable `.zip` under `reports/` and `dist/`.

The pre-trained models and golden sets needed to run the tests without training
are versioned under `artifacts/`; they are inputs, not test results.
