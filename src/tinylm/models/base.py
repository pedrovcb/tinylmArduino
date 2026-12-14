"""Shared model utilities: grammar mask, greedy decoding, helpers.

The grammar mask is duplicated here (instead of living in a dedicated module)
because both training-time evaluation and the integer reference need it before
export exists; `tinylm.grammar` re-exports it and is the public entry point.
"""

from __future__ import annotations

import torch
from torch import nn

from ..grammar import Grammar

__all__ = ["Grammar", "greedy_decode_ar", "decode_heads"]


def _mask_logits(logits: torch.Tensor, allowed: list[int]) -> torch.Tensor:
    """Set every non-allowed logit to -inf (works on a 1-D tensor)."""
    masked = torch.full_like(logits, float("-inf"))
    if allowed:
        index = torch.tensor(allowed, dtype=torch.long)
        masked[index] = logits[index]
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
        chosen = int(torch.argmax(_mask_logits(logits, allowed)).item())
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
        chosen = int(torch.argmax(_mask_logits(logits[step], allowed)).item())
        token = grammar.vocab.token(chosen)
        if chosen == grammar.eos:
            break
        out.append(token)
        if step == 0:
            intent_token = token
    return out
