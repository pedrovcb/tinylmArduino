"""The output grammar as a set of per-step masks.

Step 0 is always an intent. Step 1 is the argument grid of the chosen intent, or
``<eos>`` when the intent takes none. Step 2 only accepts ``<eos>`` after an
argument. Nothing else is legal, so the decoder cannot emit an invalid command —
the property the paper reports as "0 % invalid commands".
"""

from __future__ import annotations

from ..config import Task
from ..data.tokenizer import Vocab


class Grammar:
    def __init__(self, task: Task, vocab: Vocab) -> None:
        self.task = task
        self.vocab = vocab
        self.eos = vocab.id(task.specials["eos"])
        self.intent_ids = [vocab.id(token) for token in task.intent_tokens]
        self.arg_ids: dict[str, list[int]] = {}
        for name, intent in task.intents.items():
            if intent.arg is None:
                self.arg_ids[name] = []
            else:
                grid = task.arg(intent.arg)
                self.arg_ids[name] = [vocab.id(grid.token(value)) for value in grid.values]

    def mask(self, step: int, intent_token: str | None = None) -> list[int]:
        if step == 0:
            return list(self.intent_ids)
        if step == 1:
            if intent_token is None:
                raise ValueError("step 1 needs the intent already chosen")
            args = self.arg_ids[intent_token]
            return args if args else [self.eos]
        if step == 2:
            args = self.arg_ids.get(intent_token or "", [])
            return [self.eos] if args else []
        return []

    def is_legal(self, token_ids: list[int]) -> bool:
        """True when the token sequence is a complete, valid command."""
        intent_token: str | None = None
        for step, token in enumerate(token_ids):
            if token == self.eos:
                return step > 0 and self.eos in self.mask(step, intent_token)
            allowed = self.mask(step, intent_token)
            if token not in allowed:
                return False
            if step == 0:
                intent_token = self.vocab.token(token)
        # A legal command must be closed with <eos>.
        return False

    def is_legal_command(self, tokens: list[str]) -> bool:
        ids = [self.vocab.id(token) for token in tokens]
        return self.is_legal(ids + [self.eos])

    def parse(self, token_ids: list[int]) -> list[str]:
        """Token strings for a legal sequence, without specials."""
        return [self.vocab.token(i) for i in token_ids if i != self.eos]

    def table(self) -> dict:
        """Compact description used by the C exporter (model_config.h)."""
        return {
            "eos": self.eos,
            "intents": [
                {"id": self.vocab.id(name), "args": self.arg_ids[name], "name": name}
                for name in self.task.intents
            ],
        }

    @property
    def max_steps(self) -> int:
        return int(self.task.max_output_tokens)
