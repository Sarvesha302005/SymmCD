"""Lattice representation: the k-vector (as in SymmCD / DiffCSP++).

A lattice is stored as 6 numbers k with L = expm(sum_i k_i B_i), where B_i are fixed symmetric
basis matrices. The matrix exponential of a symmetric matrix is symmetric positive definite, so
EVERY k gives a valid, non-flat, right-handed cell. Six independent angles/lengths cannot promise
that (some triclinic angle triples form no box).

For a real cell with row-vector matrix L0, k comes from the symmetric square root of the metric
G = L0 L0^T: P = sqrtm(G) has the same lengths and angles as L0 (same crystal, rotated), and
k_i = <log P, B_i> / <B_i, B_i>. Fractional coordinates are unchanged.

Crystal-system constraints are masks on k in the standard settings used by featurize
(monoclinic unique axis b, trigonal/hexagonal on hexagonal axes): constrained components are
fixed (0, or -ln(3)/4 for the 120 degree hexagonal metric), free ones are diffused.

The SAME conversion (k -> L, k -> lengths/angles) is used by the network and by the CIF writer.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from src.model.symmcd.symmetry import N_SPACEGROUPS, crystal_system

B_MATRICES = np.zeros((6, 3, 3))
B_MATRICES[0, 0, 1] = B_MATRICES[0, 1, 0] = 1.0
B_MATRICES[1, 0, 2] = B_MATRICES[1, 2, 0] = 1.0
B_MATRICES[2, 1, 2] = B_MATRICES[2, 2, 1] = 1.0
B_MATRICES[3] = np.diag([1.0, -1.0, 0.0])
B_MATRICES[4] = np.diag([1.0, 1.0, -2.0])
B_MATRICES[5] = np.eye(3)
_B_NORM = np.einsum("kij,kij->k", B_MATRICES, B_MATRICES)

HEX_K0 = -math.log(3.0) / 4.0
# free k components and fixed values of the others, per crystal system
K_RULES = {
    "triclinic": dict(free=[0, 1, 2, 3, 4, 5], fixed={}),
    "monoclinic": dict(free=[1, 3, 4, 5], fixed={0: 0.0, 2: 0.0}),
    "orthorhombic": dict(free=[3, 4, 5], fixed={0: 0.0, 1: 0.0, 2: 0.0}),
    "tetragonal": dict(free=[4, 5], fixed={0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}),
    "trigonal": dict(free=[4, 5], fixed={0: HEX_K0, 1: 0.0, 2: 0.0, 3: 0.0}),
    "hexagonal": dict(free=[4, 5], fixed={0: HEX_K0, 1: 0.0, 2: 0.0, 3: 0.0}),
    "cubic": dict(free=[5], fixed={0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}),
}


# --------------------------------------------------------------------------- numpy (data side)
def params_to_k(params) -> np.ndarray:
    """[a, b, c, alpha, beta, gamma] (Å, deg) -> k (6,)."""
    from pymatgen.core import Lattice

    return matrix_to_k(Lattice.from_parameters(*[float(v) for v in params]).matrix)


def matrix_to_k(L: np.ndarray) -> np.ndarray:
    G = np.asarray(L, dtype=np.float64) @ np.asarray(L, dtype=np.float64).T
    w, V = np.linalg.eigh(G)
    log_p = (V * (0.5 * np.log(np.clip(w, 1e-12, None)))) @ V.T          # log(sqrtm(G))
    return np.einsum("ij,kij->k", log_p, B_MATRICES) / _B_NORM


def constraint_tables() -> dict[str, np.ndarray]:
    """Per-space-group free mask (231,6) and fixed values (231,6) for k."""
    n = N_SPACEGROUPS + 1
    free = np.zeros((n, 6), dtype=np.float32)
    fixed_val = np.zeros((n, 6), dtype=np.float32)
    for sg in range(n):
        rule = K_RULES[crystal_system(max(sg, 1))]
        free[sg, rule["free"]] = 1.0
        for i, v in rule["fixed"].items():
            fixed_val[sg, i] = v
    return {"free": free, "fixed_val": fixed_val}


# --------------------------------------------------------------------------- torch (model side)
def k_to_matrix(k: torch.Tensor) -> torch.Tensor:
    """k (B,6) -> lattice matrix (B,3,3), always symmetric positive definite."""
    B = torch.as_tensor(B_MATRICES, dtype=k.dtype, device=k.device)
    return torch.linalg.matrix_exp(torch.einsum("bk,kij->bij", k, B))


def matrix_to_params(L: torch.Tensor) -> torch.Tensor:
    """Row-vector lattice matrices (B,3,3) -> [a, b, c, alpha, beta, gamma] (Å, deg)."""
    a, b, c = L[:, 0], L[:, 1], L[:, 2]
    la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)

    def ang(u, v, lu, lv):
        return torch.rad2deg(torch.arccos(((u * v).sum(-1) / (lu * lv)).clamp(-1.0, 1.0)))

    return torch.stack([la, lb, lc, ang(b, c, lb, lc), ang(a, c, la, lc), ang(a, b, la, lb)], -1)


def project_k(k: torch.Tensor, sg: torch.Tensor, tabs: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.where(tabs["free"][sg] > 0, k, tabs["fixed_val"][sg])


def z_to_k(z, mean, std):
    return z * std + mean


def k_to_z(k, mean, std):
    return (k - mean) / std


def project_z(z: torch.Tensor, sg: torch.Tensor, mean, std, tabs) -> torch.Tensor:
    return k_to_z(project_k(z_to_k(z, mean, std), sg, tabs), mean, std)
