"""Condition embeddings and FiLM.

* ion       -> learned embedding (unknown ions share an '<other>' row)
* voltage   -> Gaussian RBF embedding
* capacity  -> Gaussian RBF embedding on log1p(capacity)
* e_hull    -> Gaussian RBF embedding   (hidden condition, ~0 at sampling)
* delta_vol -> Gaussian RBF embedding   (hidden condition, small at sampling)
* source    -> learned embedding (only if energy_check asked for a source token)
Absent / dropped conditions use a learned per-field NULL vector (classifier-free guidance).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.model.symmcd.dataset import COND_FIELDS


class GaussianRBF(nn.Module):
    def __init__(self, lo: float, hi: float, n: int):
        super().__init__()
        self.register_buffer("centers", torch.linspace(lo, hi, n))
        self.width = (hi - lo) / max(n - 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * ((x[..., None] - self.centers) / self.width) ** 2)


class SinusoidalTime(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        a = 1000.0 * t[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class ConditionEncoder(nn.Module):
    def __init__(self, dim: int, n_ions: int, ccfg):
        super().__init__()
        self.ion = nn.Embedding(n_ions, dim)
        self.source = nn.Embedding(2, dim)
        self.rbfs = nn.ModuleDict({
            "voltage": GaussianRBF(*ccfg.voltage_range, ccfg.n_rbf),
            "capacity": GaussianRBF(*ccfg.log_capacity_range, ccfg.n_rbf),
            "e_hull": GaussianRBF(*ccfg.e_hull_range, ccfg.n_rbf),
            "delta_vol": GaussianRBF(*ccfg.delta_vol_range, ccfg.n_rbf),
        })
        self.proj = nn.ModuleDict({k: nn.Linear(ccfg.n_rbf, dim) for k in self.rbfs})
        self.null = nn.Parameter(torch.zeros(len(COND_FIELDS), dim))
        nn.init.normal_(self.null, std=0.02)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        embs = []
        for i, f in enumerate(COND_FIELDS):
            v = values[:, i]
            if f == "ion":
                e = self.ion(v.long().clamp(min=0, max=self.ion.num_embeddings - 1))
            elif f == "source":
                e = self.source(v.long().clamp(0, 1))
            else:
                x = torch.log1p(v.clamp(min=0)) if f == "capacity" else v
                e = self.proj[f](self.rbfs[f](x))
            embs.append(torch.where(present[:, i : i + 1], e, self.null[i].expand_as(e)))
        return self.out(torch.stack(embs, 0).sum(0))


class FiLM(nn.Module):
    """h -> h * (1 + gamma(c)) + beta(c); zero-initialized so training starts at identity."""

    def __init__(self, cond_dim: int, hidden: int):
        super().__init__()
        self.lin = nn.Linear(cond_dim, 2 * hidden)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g, b = self.lin(c).chunk(2, dim=-1)
        return h * (1 + g) + b
