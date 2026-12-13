"""Word-level tokenizer and vocabulary.

The vocabulary is small on purpose: input words plus the closed set of output
tokens (11 intents and 27 argument tokens) must stay under 128 entries, which is
the R3 target in docs/hardware_notes.md. To get there, spelled numbers are
normalized to digits before tokenization, so "thirty" and "30" become the same
input token.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Task

_WORD_RE = re.compile(r"[a-z]+|\d+")

_ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_HUNDRED = "hundred"
_NUMBER_WORDS = set(_ONES) | {_HUNDRED}


def _is_number_token(token: str) -> bool:
    return token.isdigit() or token in _NUMBER_WORDS


def normalize_text(text: str) -> str:
    """NFKC, lowercase, spelled numbers to digits, punctuation removed."""
    text = unicodedata.normalize("NFKC", text).lower()
    raw = _WORD_RE.findall(text)
    out: list[str] = []
    i = 0
    while i < len(raw):
        token = raw[i]
        if not _is_number_token(token):
            out.append(token)
            i += 1
            continue
        # Accumulate a number-word run ("one hundred twenty" -> 120).
        value = 0
        current = 0
        consumed = 0
        while i + consumed < len(raw):
            tok = raw[i + consumed]
            if tok == "and" and current >= 100 and i + consumed + 1 < len(raw):
                nxt = raw[i + consumed + 1]
                if _is_number_token(nxt):
                    consumed += 1
                    continue
            if tok.isdigit():
                current += int(tok)
            elif tok == _HUNDRED:
                current = (current or 1) * 100
            elif tok in _ONES:
                current += _ONES[tok]
            else:
                break
            consumed += 1
        if consumed == 0:  # pragma: no cover - defensive
            out.append(token)
            i += 1
            continue
        value = current
        out.append(str(value))
        i += consumed
    return " ".join(out)


def tokenize(text: str) -> list[str]:
    """Normalized word list, e.g. "Go forward thirty cm!" -> [go, forward, 30, cm]."""
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


@dataclass
class Vocab:
    """Token -> id mapping. ids 0..3 are the specials, then output tokens."""

    tokens: list[str]
    specials: dict[str, str]
    index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.index = {token: i for i, token in enumerate(self.tokens)}
        if len(self.index) != len(self.tokens):
            raise ValueError("duplicate token in vocabulary")

    # -- ids -------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def pad(self) -> int:
        return self.index[self.specials["pad"]]

    @property
    def bos(self) -> int:
        return self.index[self.specials["bos"]]

    @property
    def eos(self) -> int:
        return self.index[self.specials["eos"]]

    @property
    def unk(self) -> int:
        return self.index[self.specials["unk"]]

    def id(self, token: str) -> int:
        return self.index.get(token, self.unk)

    def token(self, idx: int) -> str:
        return self.tokens[idx]

    # -- construction ----------------------------------------------------
    @classmethod
    def build(cls, task: Task, phrases: Iterable[str] = ()) -> Vocab:
        specials = dict(task.specials)
        tokens = [specials[name] for name in ("pad", "bos", "eos", "unk")]
        for token in task.output_tokens:
            if token not in tokens:
                tokens.append(token)
        words: set[str] = set()
        for phrase in phrases:
            for word in tokenize(phrase):
                if word not in tokens:
                    words.add(word)
        for grid in task.args.values():
            for value in grid.values:
                words.add(str(value))
        tokens.extend(sorted(words))
        vocab = cls(tokens=tokens, specials=specials)
        if vocab.size > task.vocab_limit():
            raise ValueError(
                f"vocabulary has {vocab.size} tokens, above the {task.vocab_limit()} limit; "
                "reduce template variety or the argument grids"
            )
        return vocab

    # -- io --------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": 1, "specials": self.specials, "tokens": self.tokens}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", "utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tokens=list(raw["tokens"]), specials=dict(raw["specials"]))


class Tokenizer:
    """Encodes text into the fixed-width context the models consume."""

    def __init__(self, vocab: Vocab, max_input_tokens: int = 12) -> None:
        self.vocab = vocab
        self.max_input_tokens = max_input_tokens

    def encode(self, text: str, *, add_specials: bool = True) -> list[int]:
        words = tokenize(text)
        ids = [self.vocab.id(word) for word in words]
        if not add_specials:
            return ids[: self.max_input_tokens]
        budget = self.max_input_tokens - 2
        return [self.vocab.bos, *ids[:budget], self.vocab.eos]

    def decode(self, ids: Iterable[int]) -> list[str]:
        specials = set(self.vocab.specials.values())
        return [self.vocab.token(i) for i in ids if self.vocab.token(i) not in specials]

    def encode_target(self, tokens: list[str]) -> list[int]:
        return [self.vocab.id(t) for t in tokens] + [self.vocab.eos]

    @classmethod
    def from_task(cls, task: Task, phrases: Iterable[str] = ()) -> Tokenizer:
        vocab = Vocab.build(task, phrases)
        return cls(vocab, task.max_input_tokens)
