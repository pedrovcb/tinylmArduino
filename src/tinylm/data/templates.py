"""Phrase templates: loading, number rendering and expansion over the grids."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Task, load_yaml

_ONES_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS_WORDS = {
    20: "twenty",
    30: "thirty",
    40: "forty",
    50: "fifty",
    60: "sixty",
    70: "seventy",
    80: "eighty",
    90: "ninety",
}


def number_to_words(value: int) -> str:
    """Render 0..999 in English words ("150" -> "one hundred fifty")."""
    if value < 0:
        raise ValueError("negative numbers are not part of the task")
    if value < 20:
        return _ONES_WORDS[value]
    if value < 100:
        tens, rest = divmod(value, 10)
        text = _TENS_WORDS[tens * 10]
        return f"{text} {_ONES_WORDS[rest]}" if rest else text
    hundreds, rest = divmod(value, 100)
    text = f"{_ONES_WORDS[hundreds]} hundred"
    if rest == 0:
        return text
    rest_words = number_to_words(rest)
    return f"{text} {rest_words}"


@dataclass
class Template:
    id: str
    intent: str
    split: str
    phrases: list[str] = field(default_factory=list)
    arg: str | None = None
    values: list[int] | None = None
    fixed_phrases: list[dict[str, Any]] = field(default_factory=list)
    number_style: str = "mixed"  # digits | words | mixed
    language: str = "en"
    frame_id: str | None = None
    source: Path | None = None

    def grid_values(self, task: Task) -> list[int]:
        if self.values is not None:
            return list(self.values)
        if self.arg is None:
            return []
        return list(task.arg(self.arg).values)

    def expand(self, task: Task) -> list[tuple[str, int | None]]:
        """All (text, argument value) pairs this template produces."""
        out: list[tuple[str, int | None]] = []
        values = self.grid_values(task)
        for phrase in self.phrases:
            if "{arg}" not in phrase:
                if values:
                    raise ValueError(
                        f"template {self.id!r}: phrase without {{arg}} needs a single value"
                    )
                out.append((phrase, None))
                continue
            if not values:
                raise ValueError(f"template {self.id!r}: {{arg}} without an argument grid")
            for index, value in enumerate(values):
                style = self.number_style
                if style == "mixed":
                    style = "digits" if index % 2 == 0 else "words"
                rendered = str(value) if style == "digits" else number_to_words(value)
                out.append((phrase.format(arg=rendered), value))
        for fixed in self.fixed_phrases:
            out.append((str(fixed["text"]), int(fixed["value"])))
        return out


def _load_template_file(path: Path, language: str | None) -> list[Template]:
    raw = load_yaml(path)
    lang = language or raw.get("language", "en")
    templates: list[Template] = []
    for entry in raw["templates"]:
        templates.append(
            Template(
                id=entry["id"],
                intent=entry["intent"],
                split=entry.get("split", "train"),
                phrases=list(entry.get("phrases", [])),
                arg=entry.get("arg"),
                values=entry.get("values"),
                fixed_phrases=list(entry.get("fixed_phrases", [])),
                number_style=entry.get("number_style", "mixed"),
                language=entry.get("language", lang),
                frame_id=entry.get("frame_id"),
                source=path,
            )
        )
    return templates


def load_templates(path: str | Path, language: str | None = None) -> list[Template]:
    """Load templates from a YAML file or a directory of YAML files (sorted)."""
    path = Path(path)
    files = sorted(path.glob("*.yaml")) if path.is_dir() else [path]
    templates: list[Template] = []
    seen: set[str] = set()
    for file in files:
        for template in _load_template_file(file, language):
            if template.id in seen:
                raise ValueError(f"duplicate template id {template.id!r} in {file}")
            seen.add(template.id)
            templates.append(template)
    return templates


def all_rendered_phrases(task: Task, templates: list[Template]) -> list[str]:
    """Flattened text corpus, used to build the vocabulary."""
    phrases: list[str] = []
    for template in templates:
        phrases.extend(text for text, _ in template.expand(task))
    return phrases
