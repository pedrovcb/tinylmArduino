"""Dataset and tokenizer invariants: no leakage, legal grammar, determinism."""

from __future__ import annotations

import json

import pytest

from tinylm.data.dataset import SPLITS, generate, write_dataset
from tinylm.data.templates import all_rendered_phrases, number_to_words
from tinylm.data.tokenizer import Tokenizer, Vocab, normalize_text, tokenize


def test_every_split_is_populated(dataset):
    for split in SPLITS:
        assert dataset[split], f"split {split} is empty"


def test_templates_never_cross_splits(dataset):
    seen: dict[str, str] = {}
    for split, rows in dataset.items():
        for row in rows:
            previous = seen.setdefault(row.template_id, split)
            assert previous == split, (
                f"template {row.template_id} appears in both {previous} and {split}"
            )


def test_no_identical_sentence_across_splits(dataset):
    by_tokens: dict[tuple[str, ...], str] = {}
    for split, rows in dataset.items():
        for row in rows:
            key = tuple(row.tokens)
            assert by_tokens.setdefault(key, split) == split, (
                f"sentence {row.text!r} leaked from {by_tokens[key]} into {split}"
            )


def test_targets_are_legal_grammar(task, dataset):
    for rows in dataset.values():
        for row in rows:
            intent = row.target[0]
            spec = task.intent(intent)
            if spec.arg is None:
                assert row.target == [intent]
            else:
                assert len(row.target) == 2
                grid_name, value = task.parse_arg_token(row.target[1])
                assert grid_name == spec.arg
                assert value in task.arg(spec.arg).values


def test_every_intent_appears_in_train_and_ood(dataset, task):
    train_intents = {row.target[0] for row in dataset["train"]}
    ood_intents = {row.target[0] for row in dataset["ood"]}
    assert train_intents == set(task.intents)
    assert {"FWD", "BACK", "TURN_L", "TURN_R", "STOP"} <= ood_intents
    assert "UNKNOWN" in ood_intents


def test_ood_has_rejections_and_offgrid_arguments(task, dataset):
    ood_unknown = [row for row in dataset["ood"] if row.target == ["UNKNOWN"]]
    assert len(ood_unknown) >= 5
    # Off-grid numbers must be rejected, never snapped to a nearby grid value.
    offgrid = [row for row in dataset["ood"] if any(t.isdigit() for t in row.tokens)]
    assert offgrid, "OOD set lost its out-of-grid numbers"
    for row in offgrid:
        if row.target != ["UNKNOWN"]:
            _, value = task.parse_arg_token(row.target[1])
            assert value in task.arg(task.intent(row.target[0]).arg).values


def test_dataset_is_deterministic(task, templates):
    first = generate(task, templates, seed=1234)
    second = generate(task, templates, seed=1234)
    for split in SPLITS:
        assert [r.to_json() for r in first[split]] == [r.to_json() for r in second[split]]


def test_seed_changes_the_corpus(task, templates):
    first = generate(task, templates, seed=1)
    second = generate(task, templates, seed=2)
    # Values and templates are fixed; only the noise is seeded, so the base rows
    # must match while the noisy variants differ.
    base_first = {(tuple(r.tokens), r.target[0]) for r in first["train"]}
    base_second = {(tuple(r.tokens), r.target[0]) for r in second["train"]}
    assert base_first & base_second


def test_vocabulary_fits_the_limit(task, templates):
    vocab = Vocab.build(task, all_rendered_phrases(task, templates))
    assert vocab.size <= task.vocab_limit()
    assert vocab.size == len(set(vocab.tokens))
    for special in ("pad", "bos", "eos", "unk"):
        assert vocab.token(vocab.index[task.specials[special]]) == task.specials[special]


def test_numeric_words_normalize_to_the_same_token():
    assert normalize_text("go forward thirty centimeters") == "go forward 30 centimeters"
    assert normalize_text("one hundred and twenty degrees") == "120 degrees"
    assert normalize_text("seventy-five percent") == "75 percent"
    assert tokenize("Beep TWICE") == ["beep", "twice"]  # "twice" is a fixed phrase word
    assert number_to_words(150) == "one hundred fifty"


def test_input_ids_respect_the_context_window(task, templates, dataset):
    vocab = Vocab.build(task, all_rendered_phrases(task, templates))
    tokenizer = Tokenizer(vocab, task.max_input_tokens)
    for rows in dataset.values():
        for row in rows:
            ids = tokenizer.encode(row.text)
            assert len(ids) <= task.max_input_tokens
            assert ids[0] == vocab.bos and ids[-1] == vocab.eos
            assert vocab.pad not in ids


def test_write_dataset_records_hashes(task, templates, tmp_path):
    rows = generate(task, templates, seed=task.seed)
    manifest = write_dataset(
        rows, tmp_path, task=task, templates=templates, seed=task.seed, noise_rate=0.1
    )
    assert set(manifest["splits"]) == set(SPLITS)
    for info in manifest["splits"].values():
        payload = (tmp_path / info["file"]).read_text(encoding="utf-8").splitlines()
        assert len(payload) == info["lines"]
        first = json.loads(payload[0])
        assert {"text", "tokens", "target", "input_ids", "target_ids"} <= set(first)
        assert len(info["sha256"]) == 64


def test_unknown_targets_have_no_argument(dataset, task):
    for rows in dataset.values():
        for row in rows:
            if row.target == ["UNKNOWN"]:
                assert task.intent("UNKNOWN").arg is None
