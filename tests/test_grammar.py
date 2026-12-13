"""The mask must make every dataset target decodable and every invalid command illegal."""

from __future__ import annotations

import pytest

from tinylm.grammar import Grammar


@pytest.fixture(scope="module")
def grammar(task):
    from tinylm.data.tokenizer import Vocab

    return Grammar(task, Vocab.load(task.source.parents[1] / "data" / "generated" / "vocab.json"))


def test_every_dataset_target_is_legal(grammar, dataset):
    for rows in dataset.values():
        for row in rows:
            assert grammar.is_legal_command(row.target), row.target


def test_missing_argument_is_illegal(grammar):
    assert not grammar.is_legal_command(["FWD"])
    assert grammar.is_legal_command(["FWD", "D30"])
    assert grammar.is_legal_command(["STOP"])
    assert not grammar.is_legal_command(["STOP", "D10"])


def test_off_grid_argument_is_illegal(grammar):
    assert not grammar.is_legal_command(["FWD", "D47"])
    assert not grammar.is_legal_command(["TURN_L", "A100"])


def test_unknown_never_takes_an_argument(grammar):
    assert grammar.is_legal_command(["UNKNOWN"])
    assert not grammar.is_legal_command(["UNKNOWN", "D10"])


def test_table_matches_the_task(grammar, task):
    table = grammar.table()
    assert table["eos"] == grammar.eos
    assert [entry["name"] for entry in table["intents"]] == list(task.intents)
    for entry in table["intents"]:
        assert len(entry["args"]) == len(grammar.arg_ids[entry["name"]])
