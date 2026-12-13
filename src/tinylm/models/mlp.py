"""B1: bag-of-words MLP with three output heads (non-generative baseline)."""

from __future__ import annotations

import torch
from torch import nn

from .spec import ModelSpec


class BagOfWordsMLP(nn.Module):
    """Mean of token embeddings -> three linear heads (intent, arg, eos).

    The three heads make the baseline emit the same three-token command format
    as the language models, so quantization and export are shared.
    """

    def __init__(self, spec: ModelSpec, vocab_size: int) -> None:
        super().__init__()
        self.spec = spec
        d = spec.d_model
        self.tok = nn.Embedding(vocab_size, d, padding_idx=0)
        self.heads = nn.ModuleList([nn.Linear(d, vocab_size) for _ in range(3)])
        self.dropout = nn.Dropout(spec.dropout)
        nn.init.normal_(self.tok.weight, std=0.1)
        with torch.no_grad():
            self.tok.weight[0].zero_()
        for head in self.heads:
            nn.init.normal_(head.weight, std=0.05)
            nn.init.zeros_(head.bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """[B, T] ids -> [B, 3, V] logits."""
        embedded = self.tok(ids)                        # [B, T, d]
        mask = (ids != 0).unsqueeze(-1).to(embedded.dtype)
        total = (embedded * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1.0)
        pooled = total / count                          # [B, d]
        pooled = self.dropout(pooled)
        return torch.stack([head(pooled) for head in self.heads], dim=1)

    def param_count(self, vocab_size: int) -> int:
        return self.spec.param_count(vocab_size)
