"""Noise schedules.

* Fractional coordinates: variance-exploding wrapped-normal diffusion on the torus
  (score matching, as in DiffCSP / SymmCD), sigma(t) = s_min^(1-t) * s_max^t.
* Lattice (standardized natural params): DDPM with cosine alpha_bar(t).
* Species / Wyckoff tokens: absorbing-state (masked) discrete diffusion, P(mask) = t.
"""
from __future__ import annotations

import math

import torch


class CoordSchedule:
    def __init__(self, sigma_min: float, sigma_max: float, n_wrap: int = 3):
        self.smin, self.smax, self.n_wrap = sigma_min, sigma_max, n_wrap

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.smin ** (1 - t) * self.smax ** t

    def eps_target(self, d: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """-sigma * score of the wrapped normal at displacement d (≈ d/sigma for small sigma)."""
        k = torch.arange(-self.n_wrap, self.n_wrap + 1, device=d.device, dtype=d.dtype)
        dk = d[..., None] + k
        s = sigma[..., None]
        logw = -(dk ** 2) / (2 * s ** 2)
        w = torch.softmax(logw, dim=-1)
        return (w * dk).sum(-1) / sigma


class LatticeSchedule:
    def __init__(self, s: float = 0.008):
        self.s = s

    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        f = lambda u: torch.cos((u + self.s) / (1 + self.s) * math.pi / 2) ** 2  # noqa: E731
        return (f(t) / f(torch.zeros_like(t))).clamp(1e-5, 1.0)


def wrap01(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x, 1.0)


def wrap_half(d: torch.Tensor) -> torch.Tensor:
    return d - torch.round(d)
