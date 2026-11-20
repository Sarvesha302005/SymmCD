"""Torch lattice geometry + crystal-system constraint tables."""
from __future__ import annotations

import numpy as np
import torch

from src.model.symmcd.symmetry import LATTICE_TIES, N_SPACEGROUPS, crystal_system


def constraint_tables() -> dict[str, np.ndarray]:
    """Per-space-group tables in natural lattice space [ln a, ln b, ln c, alpha, beta, gamma]."""
    n = N_SPACEGROUPS + 1
    tie_b = np.zeros(n, dtype=bool)
    tie_c = np.zeros(n, dtype=bool)
    fixed = np.zeros((n, 3), dtype=bool)
    fixed_val = np.full((n, 3), 90.0, dtype=np.float32)
    free = np.zeros((n, 6), dtype=np.float32)
    for sg in range(n):
        rule = LATTICE_TIES[crystal_system(max(sg, 1))]
        tie_b[sg] = rule["tie"].get(1) == 0
        tie_c[sg] = rule["tie"].get(2) == 0
        for i, v in rule["fixed"].items():
            fixed[sg, i - 3] = True
            fixed_val[sg, i - 3] = v
        free[sg, rule["free"]] = 1.0
    return {"tie_b": tie_b, "tie_c": tie_c, "fixed": fixed, "fixed_val": fixed_val, "free": free}


def constrain_natural(nat: torch.Tensor, sg: torch.Tensor, tabs: dict[str, torch.Tensor]) -> torch.Tensor:
    ln_a, ln_b, ln_c = nat[:, 0], nat[:, 1], nat[:, 2]
    ln_b = torch.where(tabs["tie_b"][sg], ln_a, ln_b)
    ln_c = torch.where(tabs["tie_c"][sg], ln_a, ln_c)
    ang = torch.where(tabs["fixed"][sg], tabs["fixed_val"][sg], nat[:, 3:])
    return torch.cat([torch.stack([ln_a, ln_b, ln_c], -1), ang], -1)


def z_to_natural(z, mean, std):
    return z * std + mean


def natural_to_z(nat, mean, std):
    return (nat - mean) / std


def project_z(z: torch.Tensor, sg: torch.Tensor, mean, std, tabs) -> torch.Tensor:
    return natural_to_z(constrain_natural(z_to_natural(z, mean, std), sg, tabs), mean, std)


def natural_to_params(nat: torch.Tensor, min_angle: float = 20.0, max_angle: float = 160.0,
                      max_ln_len: float = 4.5) -> torch.Tensor:
    lengths = torch.exp(nat[:, :3].clamp(-1.0, max_ln_len))
    angles = nat[:, 3:].clamp(min_angle, max_angle)
    return torch.cat([lengths, angles], -1)


def lattice_matrix(params: torch.Tensor) -> torch.Tensor:
    """[a,b,c,alpha,beta,gamma] (Å, deg) -> row-vector lattice matrices (B,3,3)."""
    a, b, c = params[:, 0], params[:, 1], params[:, 2]
    al, be, ga = torch.deg2rad(params[:, 3]), torch.deg2rad(params[:, 4]), torch.deg2rad(params[:, 5])
    ca, cb, cg, sg_ = torch.cos(al), torch.cos(be), torch.cos(ga), torch.sin(ga)
    zero = torch.zeros_like(a)
    v1 = torch.stack([a, zero, zero], -1)
    v2 = torch.stack([b * cg, b * sg_, zero], -1)
    cx = c * cb
    cy = c * (ca - cb * cg) / sg_.clamp(min=1e-3)
    cz = torch.sqrt((c ** 2 - cx ** 2 - cy ** 2).clamp(min=1e-2))
    v3 = torch.stack([cx, cy, cz], -1)
    return torch.stack([v1, v2, v3], 1)
