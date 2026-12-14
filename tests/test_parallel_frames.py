"""Parallel dataset helpers: frame_id, directory templates, PT-BR tokenizer."""

from __future__ import annotations

from tinylm.data.templates import load_templates
from tinylm.data.tokenizer import normalize_text, tokenize


def test_pt_br_spelled_numbers_normalize():
    assert normalize_text("vá para frente trinta centímetros") == "va para frente 30 centimetros"
    assert normalize_text("gire à direita cento e oitenta graus") == "gire a direita 180 graus"
    assert normalize_text("noventa e nove por cento") == "99 por cento"


def test_diacritics_can_be_preserved_for_ablation():
    assert tokenize("três bipes", strip_diacritics=True) == ["3", "bipes"]
    assert tokenize("três bipes", strip_diacritics=False) == ["3", "bipes"]
    assert tokenize("centímetros", strip_diacritics=False) == ["centímetros"]


def test_templates_directory_and_frame_id(tmp_path):
    (tmp_path / "a.yaml").write_text(
        "language: en\ntemplates:\n  - id: a\n    intent: STOP\n    split: train\n"
        "    frame_id: stop_01\n    phrases: ['stop now']\n",
        encoding="utf-8",
    )
    (tmp_path / "b.yaml").write_text(
        "language: pt-br\ntemplates:\n  - id: b\n    intent: STOP\n    split: train\n"
        "    frame_id: stop_01\n    phrases: ['pare agora']\n",
        encoding="utf-8",
    )
    loaded = load_templates(tmp_path)
    assert [t.frame_id for t in loaded] == ["stop_01", "stop_01"]


def test_generated_rows_have_frame_id(dataset):
    for rows in dataset.values():
        assert all(row.frame_id for row in rows)
