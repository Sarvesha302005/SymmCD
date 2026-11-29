"""Noise schedules.

* Fractional coordinates: variance-exploding wrapped-normal diffusion on the torus
  (score matching, as in DiffCSP / SymmCD), sigma(t) = s_min^(1-t) * s_max^t. The network
  predicts the eps target divided by its RMS at that sigma (``eps_norm``).
* Lattice (standardized k-vector, see geometry.py): DDPM with cosine alpha_bar(t).
* Species / Wyckoff tokens: absorbing-state (masked) discrete diffusion. A token is masked with
  probability ``mask_prob(t)``, which reaches 0 at ``unmask_end_t`` so every site is decided while
  coordinates still have noise left to settle.
"""
from __future__ import annotations

import math

import torch


class CoordSchedule:
    def __init__(self, sigma_min: float, sigma_max: float, n_wrap: int = 3, n_grid: int = 256, n_quad: int = 4001):
        self.smin, self.smax, self.n_wrap = sigma_min, sigma_max, n_wrap
        self._log_s, self._norm = self._norm_table(n_grid, n_quad)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.smin ** (1 - t) * self.smax ** t

    def _norm_table(self, n_grid: int, n_quad: int) -> tuple[torch.Tensor, torch.Tensor]:
        """RMS of the eps target under q(d | sigma) on a log-sigma grid (quadrature, float64).

        The raw target -sigma * score shrinks toward 0 as the wrapped normal approaches the uniform
        distribution (std 0.03 at sigma = 0.5). Dividing by this RMS gives every noise level unit
        scale, as DiffCSP's ``sigma_norm`` does.
        """
        log_s = torch.linspace(math.log(self.smin), math.log(self.smax), n_grid, dtype=torch.float64)
        d = torch.linspace(-0.5, 0.5, n_quad, dtype=torch.float64)[:-1] + 0.5 / (n_quad - 1)
        k = torch.arange(-self.n_wrap, self.n_wrap + 1, dtype=torch.float64)
        norms = []
        for s in log_s.exp():
            dens = torch.exp(-((d[:, None] + k) ** 2) / (2 * s ** 2)).sum(-1)
            dens = dens / dens.sum()
            tgt = self.eps_target(d, torch.full_like(d, float(s)))
            norms.append(torch.sqrt((dens * tgt ** 2).sum()))
        return log_s, torch.stack(norms)

    def eps_norm(self, sigma: torch.Tensor) -> torch.Tensor:
        """RMS of the raw eps target at ``sigma`` (linear interpolation in log sigma)."""
        ls = self._log_s.to(sigma.device, torch.float64)
        nv = self._norm.to(sigma.device, torch.float64)
        x = torch.log(sigma.to(torch.float64)).clamp(ls[0], ls[-1])
        idx = torch.searchsorted(ls, x.contiguous()).clamp(1, len(ls) - 1)
        w = (x - ls[idx - 1]) / (ls[idx] - ls[idx - 1])
        return (nv[idx - 1] * (1 - w) + nv[idx] * w).to(sigma.dtype)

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


def mask_prob(t: torch.Tensor, end_t: float) -> torch.Tensor:
    """Probability that a token is still masked at time t: 1 at t = 1, 0 for t <= end_t, linear between."""
    return ((t - end_t) / (1.0 - end_t)).clamp(0.0, 1.0)


def wrap01(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x, 1.0)


def wrap_half(d: torch.Tensor) -> torch.Tensor:
    return d - torch.round(d)
