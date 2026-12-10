# hashed embeddings -> dilated conv blocks -> per-token logits, with one
# whole-file mean mixed in halfway. src/cpu.ts has the same thing in js, keep
# them in sync.

from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    hash_buckets: int = 2048
    shape_count: int = 400
    labels: int = 11
    dim: int = 32
    dilations: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    global_at: int = 3  # add the file mean after this block
    eps: float = 1e-5

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):  # x: [B, T, D]
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, dim: int, dilation: int, eps: float):
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, dilation=dilation, padding=dilation)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)  # start as identity
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, mask):  # x: [B, T, D], mask: [B, T, 1]
        h = self.norm(x) * mask
        h = F.relu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        return x + self.proj(h)


class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.emb_a = nn.Embedding(cfg.hash_buckets, d)
        self.emb_b = nn.Embedding(cfg.hash_buckets, d)
        self.emb_s = nn.Embedding(cfg.shape_count, d)
        for e in (self.emb_a, self.emb_b, self.emb_s):
            nn.init.normal_(e.weight, std=0.5)
        self.blocks = nn.ModuleList(Block(d, dl, cfg.eps) for dl in cfg.dilations)
        self.glob = nn.Linear(d, d)
        nn.init.zeros_(self.glob.weight)
        nn.init.zeros_(self.glob.bias)
        self.norm = RMSNorm(d, cfg.eps)
        self.head = nn.Linear(d, cfg.labels)

    def forward(self, hash_a, hash_b, shape, mask):
        m = mask.unsqueeze(-1).to(torch.float32)
        x = (self.emb_a(hash_a) + self.emb_b(hash_b) + self.emb_s(shape)) * m
        for i, blk in enumerate(self.blocks):
            x = blk(x, m) * m
            if i == self.cfg.global_at:
                mean = x.sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
                x = (x + self.glob(mean)) * m
        return self.head(self.norm(x))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
