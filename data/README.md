# Data

## Layout

```
data/templates/en.yaml       English phrase templates (the corpus that is trained)
data/templates/pt-br.yaml    Brazilian Portuguese extension templates
data/generated/              EN splits + vocab.json + manifest.json (committed)
data/generated/pt-br/        PT splits (committed, extension)
```

## Line format

Each `*.jsonl` line is a complete training example:

```json
{
  "text": "go forward thirty centimeters",
  "tokens": ["go", "forward", "30", "centimeters"],
  "target": ["FWD", "D30"],
  "template_id": "fwd_train_01",
  "split": "train",
  "language": "en",
  "input_ids": [1, 44, 23, 5, 2],
  "target_ids": [7, 31, 2]
}
```

`tokens` is the normalized word list, `input_ids` the encoded context
(`<bos> ... <eos>`), `target_ids` the command tokens followed by `<eos>`.

## Regenerating

```bash
.venv/bin/python scripts/gen_dataset.py --language en
.venv/bin/python scripts/gen_dataset.py --language pt-br
```

The generator is deterministic: same config, templates and seed produce
byte-identical files, and `manifest.json` records the sha256 of every split plus
the seed and the vocabulary size. Regenerating with a different seed changes only
the surface noise (typos/casing), never the values or the templates.

## Split rules

- Splits are assigned **per template**, so a phrasing used in `train` is never
  seen in `val`/`test`.
- `ood` contains templates that appear nowhere else, out-of-scope commands
  (target `UNKNOWN`) and in-scope intents with **off-grid** numbers (e.g.
  `go forward 47 centimeters` -> `UNKNOWN`).
- `tests/test_dataset.py` fails if a sentence, a template or a token sequence
  leaks across splits.

## Vocabulary

216 tokens: 4 specials, 42 output tokens (11 intents + 31 argument tokens) and
170 input words/numbers. Spelled numbers are normalized to digits before
tokenizing, so `thirty` and `30` are the same token. The ceiling in
`config/task.yaml` is 224 tokens; exceeding it fails generation.

## Portuguese extension

The PT-BR templates reuse the same task and firmware, with their own vocabulary
and their own models (`pt` prefix in the model ids). Numbers are digits only:
spelled Portuguese numbers are not canonicalized yet, which is listed as future
work in the paper.
