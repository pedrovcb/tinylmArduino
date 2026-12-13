"""Minimal causal transformer (prefix LM) used by M-R3, M-R4a and M-R4b.

Integer-friendly choices (see docs/model_ladder.md):
  * no LayerNorm/RMSNorm: residual branches are scaled by a fixed gain;
  * ReLU FFN;
  * fixed attention scale folded into the query weights at export time.
Nothing here is data-dependent, so the integer kernel reproduces it exactly.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .spec import ModelSpec


class Block(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        d, d_ff = spec.d_model, spec.d_ff
        self.n_heads = spec.n_heads
        self.d_head = spec.d_head
        self.gain = 0.5
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.proj = nn.Linear(d, d)
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)
        self.dropout = nn.Dropout(spec.dropout)
        for layer in (self.q, self.k, self.v, self.proj, self.fc1, self.fc2):
            nn.init.normal_(layer.weight, std=0.06)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, d = x.shape
        shape = (batch, seq, self.n_heads, self.d_head)
        q = self.q(x).view(shape).transpose(1, 2)     # [B, H, T, dh]
        k = self.k(x).view(shape).transpose(1, 2)
        v = self.v(x).view(shape).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = (weights @ v).transpose(1, 2).reshape(batch, seq, d)
        x = x + self.gain * self.proj(context)
        hidden = torch.relu(self.fc1(x))
        x = x + self.gain * self.fc2(self.dropout(hidden))
        return x

    def fold_constants(self) -> None:
        """Fold the branch gain and the 1/sqrt(d_head) attention scale into weights.

        Called once before quantization so the integer kernel needs neither a
        float gain nor a square root.
        """
        with torch.no_grad():
            self.proj.weight.mul_(self.gain)
            self.proj.bias.mul_(self.gain)
            self.fc2.weight.mul_(self.gain)
            self.fc2.bias.mul_(self.gain)
            scale = 1.0 / math.sqrt(self.d_head)
            self.q.weight.mul_(scale)
            self.q.bias.mul_(scale)
            self.gain = 1.0


class TinyTransformer(nn.Module):
    def __init__(self, spec: ModelSpec, vocab_size: int) -> None:
        super().__init__()
        self.spec = spec
        self.tok = nn.Embedding(vocab_size, spec.d_model, padding_idx=0)
        self.pos = nn.Embedding(spec.ctx, spec.d_model)
        self.blocks = nn.ModuleList([Block(spec) for _ in range(spec.n_layers)])
        self.head = nn.Linear(spec.d_model, vocab_size)
        nn.init.normal_(self.tok.weight, std=0.1)
        nn.init.normal_(self.pos.weight, std=0.01)
        nn.init.normal_(self.head.weight, std=0.06)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.tok.weight[0].zero_()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """[B, T] ids -> [B, T, V] logits (causal)."""
        positions = torch.arange(ids.shape[1], device=ids.device).clamp(max=self.spec.ctx - 1)
        x = self.tok(ids) + self.pos(positions).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

    def fold_constants(self) -> None:
        for block in self.blocks:
            block.fold_constants()
