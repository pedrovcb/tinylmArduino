"""Typed access to the repository configuration files.

`config/task.yaml` is the contract for the task (intents, argument grids,
limits, seed). Every other module reads it through :class:`Task`, never by
re-parsing YAML on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import paths


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass(frozen=True)
class Intent:
    name: str
    arg: str | None
    reject: bool = False

    @property
    def token(self) -> str:
        return self.name


@dataclass(frozen=True)
class ArgGrid:
    name: str
    unit: str
    prefix: str
    values: tuple[int, ...]

    def token(self, value: int) -> str:
        if value not in self.values:
            raise ValueError(f"{value} is not in the {self.name} grid {self.values}")
        return f"{self.prefix}{value}"


@dataclass
class Task:
    raw: dict[str, Any]
    intents: dict[str, Intent]
    args: dict[str, ArgGrid]
    specials: dict[str, str]
    max_input_tokens: int
    max_output_tokens: int
    seed: int
    default_language: str = "en"
    languages: list[str] = field(default_factory=lambda: ["en"])
    source: Path | None = None

    # -- lookups ---------------------------------------------------------
    def intent(self, name: str) -> Intent:
        try:
            return self.intents[name]
        except KeyError as exc:  # pragma: no cover - config error path
            raise KeyError(f"unknown intent {name!r}") from exc

    def arg(self, name: str) -> ArgGrid:
        return self.args[name]

    def arg_token(self, arg_name: str, value: int) -> str:
        return self.args[arg_name].token(value)

    def parse_arg_token(self, token: str) -> tuple[str, int]:
        for grid in self.args.values():
            if token.startswith(grid.prefix) and token[len(grid.prefix) :].isdigit():
                return grid.name, int(token[len(grid.prefix) :])
        raise ValueError(f"not an argument token: {token!r}")

    def target_tokens(self, intent: str, value: int | None = None) -> list[str]:
        spec = self.intent(intent)
        if spec.arg is None:
            return [intent]
        if value is None:
            raise ValueError(f"intent {intent} requires a value")
        return [intent, self.arg_token(spec.arg, value)]

    def parse_target(self, tokens: list[str]) -> tuple[str, int | None]:
        if not tokens:
            raise ValueError("empty target")
        intent = tokens[0]
        spec = self.intent(intent)
        if spec.arg is None:
            return intent, None
        if len(tokens) < 2:
            raise ValueError(f"intent {intent} requires an argument token")
        _, value = self.parse_arg_token(tokens[1])
        return intent, value

    @property
    def output_tokens(self) -> list[str]:
        """All legal output tokens, in a stable order (intents, then args)."""
        tokens = [name for name in self.intents]
        for grid in self.args.values():
            tokens.extend(grid.token(value) for value in grid.values)
        return tokens

    @property
    def intent_tokens(self) -> list[str]:
        return list(self.intents)

    @property
    def arg_tokens(self) -> list[str]:
        out: list[str] = []
        for grid in self.args.values():
            out.extend(grid.token(value) for value in grid.values)
        return out

    def vocab_limit(self) -> int:
        """Hard vocabulary ceiling (R3 target from docs/hardware_notes.md)."""
        return int(self.raw.get("limits", {}).get("max_vocab_tokens", 128))


def load_task(path: str | Path | None = None) -> Task:
    path = Path(path) if path is not None else paths.CONFIG / "task.yaml"
    raw = load_yaml(path)
    intents = {
        name: Intent(name=name, arg=spec.get("arg"), reject=bool(spec.get("reject", False)))
        for name, spec in raw["intents"].items()
    }
    args = {
        name: ArgGrid(
            name=name,
            unit=spec.get("unit", ""),
            prefix=spec["prefix"],
            values=tuple(int(v) for v in spec["values"]),
        )
        for name, spec in raw["args"].items()
    }
    limits = raw.get("limits", {})
    return Task(
        raw=raw,
        intents=intents,
        args=args,
        specials=dict(raw["specials"]),
        max_input_tokens=int(limits.get("max_input_tokens", 12)),
        max_output_tokens=int(limits.get("max_output_tokens", 3)),
        seed=int(raw.get("seed", 0)),
        default_language=raw.get("default_language", "en"),
        languages=list(raw.get("languages", ["en"])),
        source=path,
    )
