"""Ion-migration path dimensionality from a bond-valence-sum (BVS) mismatch map.

A lightweight, dependency-free approximation of a softBV path analysis:

1. The working ion's BVS against all anions (every periodic image within ``rcut``,
   Brese & O'Keeffe R0, b = 0.37) is evaluated on a real-space grid -> mismatch |BVS - z|.
2. The reference level is the mismatch at the ion's own sites (max over sites), so that
   systematically over/under-bonded structures are treated consistently.
3. Voxels with mismatch <= site_level + ``barrier`` that are not too close to other atoms
   are accessible; the dimensionality (0-3) of their periodic percolating network is returned.

With barrier = 0.6 v.u. this reproduces the known dimensionalities of LiCoO2 / LiNiO2 /
NaCoO2 (2D), LiFePO4 / NaFePO4 (1D) and LiMn2O4 / MgMn2O4 (3D); the window 0.55-0.65 is
correct for all of them (tests/test_infer.py). For production, confirm finalists with softBV.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import ndimage


def _grid(lattice: np.ndarray, spacing: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    n = tuple(max(4, int(np.ceil(np.linalg.norm(v) / spacing))) for v in lattice)
    axes = [np.arange(k) / k for k in n]
    f = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return f, n


def _images(lattice: np.ndarray, rcut: float) -> np.ndarray:
    """Integer image offsets covering a sphere of radius rcut around any point of the cell."""
    vol = abs(np.linalg.det(lattice))
    widths = [vol / np.linalg.norm(np.cross(lattice[(i + 1) % 3], lattice[(i + 2) % 3])) for i in range(3)]
    n = [int(math.ceil(rcut / w)) + 1 for w in widths]
    return np.array(list(itertools.product(*[range(-k, k + 1) for k in n])), dtype=float)


def bvs_map(structure, ion: str, z_ion: int, scfg) -> tuple[np.ndarray, np.ndarray, tuple]:
    """(mismatch (N,), blocked (N,) bool, grid shape)."""
    lat = structure.lattice.matrix
    f, shape = _grid(lat, scfg.grid_spacing)
    cart = f @ lat
    r0 = dict(scfg.r0)
    imgs = _images(lat, scfg.rcut)
    bvs = np.zeros(len(f))
    blocked = np.zeros(len(f), dtype=bool)
    step = max(1, 2_000_000 // max(len(imgs), 1))
    for site in structure:
        sym = site.specie.symbol
        key = f"{ion}-{sym}"
        is_anion = sym in scfg.anions and key in r0
        if not is_anion and sym == ion:
            continue
        pos = (site.frac_coords[None, :] + imgs) @ lat
        for a in range(0, len(cart), step):
            d = np.linalg.norm(cart[a : a + step, None, :] - pos[None], axis=-1)   # (chunk, images)
            if is_anion:
                bvs[a : a + step] += np.where(d < scfg.rcut, np.exp((r0[key] - d) / scfg.b), 0.0).sum(1)
                blocked[a : a + step] |= d.min(1) < scfg.anion_rmin
            else:
                blocked[a : a + step] |= d.min(1) < scfg.cation_rmin
    return np.abs(bvs - z_ion), blocked, shape


def site_level(structure, ion: str, mismatch: np.ndarray, shape: tuple) -> float | None:
    """Max mismatch at the grid voxels of the ion's own sites."""
    m = mismatch.reshape(shape)
    vals = [m[tuple(int(round(f * n)) % n for f, n in zip(np.mod(s.frac_coords, 1.0), shape))]
            for s in structure if s.specie.symbol == ion]
    return float(max(vals)) if vals else None


def percolation_dimension(mask: np.ndarray) -> int:
    """Dimensionality (0-3) of the periodic network formed by True voxels of a 3D grid."""
    if not mask.any():
        return 0
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0
    # inter-component links across periodic faces, with lattice offsets
    edges = []
    for ax in range(3):
        a = np.take(lab, -1, axis=ax)
        b = np.take(lab, 0, axis=ax)
        both = (a > 0) & (b > 0)
        off = np.zeros(3, dtype=int)
        off[ax] = 1
        for u, v in set(zip(a[both].tolist(), b[both].tolist())):
            edges.append((u, v, off))
    adj: dict[int, list] = {}
    for u, v, off in edges:
        adj.setdefault(u, []).append((v, off))
        adj.setdefault(v, []).append((u, -off))
    pos: dict[int, np.ndarray] = {}
    best = 0
    for start in adj:
        if start in pos:
            continue
        pos[start] = np.zeros(3, dtype=int)
        stack, cycles = [start], []
        while stack:
            u = stack.pop()
            for v, off in adj[u]:
                p = pos[u] + off
                if v not in pos:
                    pos[v] = p
                    stack.append(v)
                elif not np.array_equal(pos[v], p):
                    cycles.append(p - pos[v])
        if cycles:
            best = max(best, int(np.linalg.matrix_rank(np.array(cycles, dtype=float))))
    return best


def path_dimension(structure, ion: str, z_ion: int, scfg) -> int:
    mism, blocked, shape = bvs_map(structure, ion, z_ion, scfg)
    lvl = site_level(structure, ion, mism, shape)
    if lvl is None:
        return 0
    acc = (mism <= lvl + scfg.barrier) & ~blocked
    return percolation_dimension(acc.reshape(shape))
