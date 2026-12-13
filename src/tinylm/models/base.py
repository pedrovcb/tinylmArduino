"""Shared model utilities: grammar mask, greedy decoding, helpers.

The grammar mask is duplicated here (instead of living in a dedicated module)
because both training-time evaluation and the integer reference need it before
export exists; `tinylm.grammar` re-exports it and is the public entry point.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import Task
from ..data.tokenizer import Vocab


class Grammar:
    """Valid next tokens at each decoding step (docs/task_and_grammar.md §2)."""

    def __init__(self, task: Task, vocab: Vocab) -> None:
        self.task = task
        self.vocab = vocab
        self.eos = vocab.id(task.specials["eos"])
        self.intent_ids = [vocab.id(t) for t in task.intent_tokens]
        self.arg_ids: dict[str, list[int]] = {}
        for name, intent in task.intents.items():
            if intent.arg is None:
                self.arg_ids[name] = []
            else:
                grid = task.arg(intent.arg)
                self.arg_ids[name] = [vocab.id(grid.token(v)) for v in grid.values]

    def mask(self, step: int, intent_token: str | None = None) -> list[int]:
        """Allowed token ids at position `step` (0-based) for a prefix."""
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

    def apply(self, logits: torch.Tensor, allowed: list[int]) -> torch.Tensor:
        """Set every non-allowed logit to -inf (works on a 1-D tensor)."""
        masked = torch.full_like(logits, float("-inf"))
        if allowed:
            idx = torch.tensor(allowed, dtype=torch.long)
            masked[idx] = logits[idx]
        return masked


@torch.no_grad()
def greedy_decode_ar(
    model: nn.Module,
    input_ids: list[int],
    grammar: Grammar,
    ctx: int,
    max_tokens: int = 3,
) -> list[str]:
    """Autoregressive decoding for the transformer prefix-LM."""
    prompt = list(input_ids)
    out_ids: list[int] = []
    intent_token: str | None = None
    for step in range(max_tokens):
        allowed = grammar.mask(step, intent_token)
        if not allowed:
            break
        logits = model(torch.tensor([prompt[-ctx:]], dtype=torch.long))[0, -1]
        chosen = int(torch.argmax(grammar.apply(logits, allowed)).item())
        token = grammar.vocab.token(chosen)
        if chosen == grammar.eos:
            break
        out_ids.append(chosen)
        if step == 0:
            intent_token = token
        prompt.append(chosen)
    return [grammar.vocab.token(i) for i in out_ids]


@torch.no_grad()
def decode_heads(
    logits: torch.Tensor,
    grammar: Grammar,
    max_tokens: int = 3,
) -> list[str]:
    """Decoding for the three fixed output heads (MLP / GRU)."""
    out: list[str] = []
    intent_token: str | None = None
    for step in range(max_tokens):
        allowed = grammar.mask(step, intent_token)
        if not allowed:
            break
        chosen = int(torch.argmax(grammar.apply(logits[step], allowed)).item())
        token = grammar.vocab.token(chosen)
        if chosen == grammar.eos:
            break
        out.append(token)
        if step == 0:
            intent_token = token
    return out
