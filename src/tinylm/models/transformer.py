"""Minimal causal transformer (prefix LM) used by M-R3, M-R4a and M-R4b.

Integer-friendly design (see docs/model_ladder.md):

* every sublayer is followed by an RMSNorm, so the residual stream is always
  renormalized to the fixed int8 scale ``S_NORM = 2/127``. This is what makes a
  single-scale int8 pipeline work at all: an unnormalized residual grows two
  orders of magnitude above the embeddings and would be quantized to a couple of
  levels;
* the learned gain uses ``S_GAMMA = 4/127``, so the integer kernel computes
  ``y = 2 * gamma_q * x_q / rms`` with no floats;
* ReLU FFN, and the residual branch gains plus the 1/sqrt(d_head) attention
  scale are folded into the following weights at export time.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .spec import ModelSpec

S_NORM = 2.0 / 127.0
S_GAMMA = 4.0 / 127.0
NORM_FACTOR = int(round(S_GAMMA / S_NORM))  # 2


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


class Block(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        d, d_ff = spec.d_model, spec.d_ff
        self.n_heads = spec.n_heads
        self.d_head = spec.d_head
        self.gain = 0.5
        self._folded = False
        self.norm1 = RMSNorm(d)   # attention input
        self.norm2 = RMSNorm(d)   # FFN input
        self.post1 = RMSNorm(d)   # after the attention residual add
        self.post2 = RMSNorm(d)   # after the FFN residual add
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

    def attention(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, seq, d = hidden.shape
        shape = (batch, seq, self.n_heads, self.d_head)
        q = self.q(hidden).view(shape).transpose(1, 2)   # [B, H, T, dh]
        k = self.k(hidden).view(shape).transpose(1, 2)
        v = self.v(hidden).view(shape).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=hidden.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return (weights @ v).transpose(1, 2).reshape(batch, seq, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.post1(x + self.gain * self.proj(self.attention(self.norm1(x))))
        hidden = torch.relu(self.fc1(self.norm2(x)))
        return self.post2(x + self.gain * self.fc2(self.dropout(hidden)))

    def fold_constants(self) -> None:
        """Fold the branch gain and the 1/sqrt(d_head) attention scale into weights."""
        if self._folded:
            return
        with torch.no_grad():
            self.proj.weight.mul_(self.gain)
            self.proj.bias.mul_(self.gain)
            self.fc2.weight.mul_(self.gain)
            self.fc2.bias.mul_(self.gain)
            scale = 1.0 / math.sqrt(self.d_head)
            self.q.weight.mul_(scale)
            self.q.bias.mul_(scale)
            self.gain = 1.0
            self._folded = True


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
