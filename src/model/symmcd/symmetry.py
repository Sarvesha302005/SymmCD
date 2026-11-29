"""Space-group / Wyckoff utilities for the SymmCD crystal representation.

A crystal is represented as
    (space group, lattice parameters, asymmetric unit = [(Z, frac_xyz, wyckoff_token)])
where every asymmetric-unit site carries a *Wyckoff token*. A token identifies a
specific Wyckoff position of a specific space group and stores the affine
projection onto that position's fixed subspace, so that

    expand(project(x)) == orbit of the site under the space group.

Conventions
-----------
* Cells are spglib-standardized *conventional* cells in the default Hall setting
  of each space group (``hall_number`` = first setting, e.g. origin choice 1
  for Fd-3m, hexagonal axes for R groups).
* Symmetry operations come from ``spglib.get_symmetry_from_database`` and include
  centering translations, so expanding an asymmetric unit yields the full
  conventional cell.
* The canonical representative of a Wyckoff orbit is the orbit member whose
  (stabilizer op indices, integer offsets) tuple is lexicographically smallest.
  This makes the token's projection independent of which atom spglib listed first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import spglib

N_SPACEGROUPS = 230
MAX_OPS = 192


# --------------------------------------------------------------------------- groups
@lru_cache(maxsize=None)
def default_hall_numbers() -> dict[int, int]:
    """Space-group number -> default (first) Hall number."""
    out: dict[int, int] = {}
    for hall in range(1, 531):
        num = spglib.get_spacegroup_type(hall).number
        out.setdefault(num, hall)
    return out


@lru_cache(maxsize=None)
def sg_ops(sg: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotations (n,3,3 int) and translations (n,3 float) for the default setting."""
    sym = spglib.get_symmetry_from_database(default_hall_numbers()[sg])
    return np.asarray(sym["rotations"], dtype=np.int64), np.asarray(sym["translations"], dtype=np.float64)


def crystal_system(sg: int) -> str:
    if sg <= 2:
        return "triclinic"
    if sg <= 15:
        return "monoclinic"
    if sg <= 74:
        return "orthorhombic"
    if sg <= 142:
        return "tetragonal"
    if sg <= 167:
        return "trigonal"
    if sg <= 194:
        return "hexagonal"
    return "cubic"


def all_ops_tensor() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Padded op tables for every space group: R (231,MAX_OPS,3,3), t (231,MAX_OPS,3), n (231,)."""
    R = np.zeros((N_SPACEGROUPS + 1, MAX_OPS, 3, 3), dtype=np.float32)
    T = np.zeros((N_SPACEGROUPS + 1, MAX_OPS, 3), dtype=np.float32)
    n = np.zeros(N_SPACEGROUPS + 1, dtype=np.int64)
    R[0, 0] = np.eye(3)
    n[0] = 1
    for sg in range(1, N_SPACEGROUPS + 1):
        r, t = sg_ops(sg)
        R[sg, : len(r)] = r
        T[sg, : len(r)] = t
        n[sg] = len(r)
    return R, T, n


# --------------------------------------------------------------------------- orbits
def _wrap_diff(d: np.ndarray) -> np.ndarray:
    return d - np.round(d)


def orbit(x: np.ndarray, sg: int, tol: float = 1e-3) -> np.ndarray:
    """Unique images of fractional point ``x`` under the space group (mod 1)."""
    R, t = sg_ops(sg)
    imgs = np.mod(np.einsum("nij,j->ni", R, x) + t, 1.0)
    same = np.all(np.abs(_wrap_diff(imgs[:, None, :] - imgs[None, :, :])) < tol, axis=-1)
    # keep image i iff no earlier image j<i coincides with it
    first = ~np.any(np.tril(same, k=-1), axis=1)
    return imgs[first]


def stabilizer(x: np.ndarray, sg: int, tol: float = 1e-3) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Indices of ops fixing ``x`` (mod 1) and their integer offsets n_s = g(x) - x."""
    R, t = sg_ops(sg)
    imgs = np.einsum("nij,j->ni", R, x) + t
    diff = imgs - x
    offs = np.round(diff)
    ok = np.all(np.abs(diff - offs) < tol, axis=1)
    idx = tuple(int(i) for i in np.nonzero(ok)[0])
    off = tuple(int(v) for i in idx for v in offs[i])
    return idx, off


def projection_from(idx: tuple[int, ...], off: tuple[int, ...], sg: int) -> tuple[np.ndarray, np.ndarray]:
    """Affine projection x -> P x + p onto the fixed set of the stabilizer.

    With integer offsets the ops s'(x) = R_s x + t_s - n_s form a genuine finite
    group of affine maps on R^3, and their average is a projection onto its fixed
    affine subspace.
    """
    R, t = sg_ops(sg)
    offs = np.asarray(off, dtype=np.float64).reshape(-1, 3)
    P = R[list(idx)].mean(axis=0)
    p = (t[list(idx)] - offs).mean(axis=0)
    return P.astype(np.float64), p.astype(np.float64)


@dataclass(frozen=True)
class WyckoffKey:
    sg: int
    letter: str
    stab: tuple[int, ...]
    offsets: tuple[int, ...]

    @property
    def token_key(self) -> str:
        return f"{self.sg}:{self.letter}:{','.join(map(str, self.stab))}:{','.join(map(str, self.offsets))}"


def canonical_site(x: np.ndarray, sg: int, tol: float = 1e-3) -> tuple[np.ndarray, tuple, tuple]:
    """Pick the canonical orbit member (lexicographically smallest stabilizer/offsets)."""
    best = None
    for p in orbit(x, sg, tol):
        idx, off = stabilizer(p, sg, tol)
        key = (idx, off)
        if best is None or key < best[0]:
            best = (key, p)
    (idx, off), p = best
    return p, idx, off


# --------------------------------------------------------------------------- lattice
LATTICE_TIES = {
    # (free length indices, tied map, fixed angles) in natural params [a,b,c,alpha,beta,gamma]
    "triclinic": dict(free=[0, 1, 2, 3, 4, 5], tie={}, fixed={}),
    "monoclinic": dict(free=[0, 1, 2, 4], tie={}, fixed={3: 90.0, 5: 90.0}),
    "orthorhombic": dict(free=[0, 1, 2], tie={}, fixed={3: 90.0, 4: 90.0, 5: 90.0}),
    "tetragonal": dict(free=[0, 2], tie={1: 0}, fixed={3: 90.0, 4: 90.0, 5: 90.0}),
    "trigonal": dict(free=[0, 2], tie={1: 0}, fixed={3: 90.0, 4: 90.0, 5: 120.0}),
    "hexagonal": dict(free=[0, 2], tie={1: 0}, fixed={3: 90.0, 4: 90.0, 5: 120.0}),
    "cubic": dict(free=[0], tie={1: 0, 2: 0}, fixed={3: 90.0, 4: 90.0, 5: 90.0}),
}


def free_mask(sg: int) -> np.ndarray:
    m = np.zeros(6, dtype=np.float32)
    m[LATTICE_TIES[crystal_system(sg)]["free"]] = 1.0
    return m


def constrain_params(params: np.ndarray, sg: int) -> np.ndarray:
    """Apply crystal-system constraints to natural params [a,b,c,alpha,beta,gamma]."""
    rule = LATTICE_TIES[crystal_system(sg)]
    p = np.array(params, dtype=np.float64)
    for dst, src in rule["tie"].items():
        p[dst] = p[src]
    for i, v in rule["fixed"].items():
        p[i] = v
    return p


def params_to_matrix(params: np.ndarray) -> np.ndarray:
    from pymatgen.core import Lattice

    a, b, c, al, be, ga = params
    return Lattice.from_parameters(a, b, c, al, be, ga).matrix


# --------------------------------------------------------------------------- featurize
@dataclass
class SymmetricCrystal:
    sg: int
    params: np.ndarray                    # (6,) a,b,c [Å], alpha,beta,gamma [deg]
    species: np.ndarray                   # (K,) atomic numbers
    frac: np.ndarray                      # (K,3) canonical representatives
    wyckoff: list[WyckoffKey] = field(default_factory=list)
    n_conv_sites: int = 0


def featurize(lattice: np.ndarray, frac: np.ndarray, numbers: np.ndarray,
              symprec: float = 0.1, tol: float = 1e-3) -> SymmetricCrystal | None:
    """Structure -> SymmetricCrystal. Returns None if symmetry analysis is inconsistent."""
    return featurize_with_reason(lattice, frac, numbers, symprec, tol)[0]


def featurize_with_reason(lattice: np.ndarray, frac: np.ndarray, numbers: np.ndarray,
                          symprec: float = 0.1, tol: float = 1e-3) -> tuple[SymmetricCrystal | None, str]:
    """Like ``featurize`` but also returns why a structure was rejected ("ok" on success)."""
    cell = (np.asarray(lattice, float), np.asarray(frac, float), np.asarray(numbers, int))
    std = spglib.standardize_cell(cell, to_primitive=False, no_idealize=False, symprec=symprec)
    if std is None:
        return None, "spglib_standardize_failed"
    s_lat, s_frac, s_num = std
    ds = spglib.get_symmetry_dataset((s_lat, s_frac, s_num), symprec=1e-3)
    if ds is None:
        return None, "symmetry_not_confirmed"
    sg = int(ds.number)
    if int(ds.hall_number) != default_hall_numbers()[sg]:
        return None, "non_default_setting"
    from pymatgen.core import Lattice

    params = np.array(Lattice(s_lat).parameters, dtype=np.float64)
    params = constrain_params(params, sg)
    reps = sorted(set(int(i) for i in ds.equivalent_atoms))
    species, coords, keys = [], [], []
    total = 0
    for r in reps:
        x = np.mod(np.asarray(s_frac[r], float), 1.0)
        p, idx, off = canonical_site(x, sg, tol)
        mult = len(orbit(p, sg, tol))
        if mult != int(np.sum(ds.equivalent_atoms == r)):
            return None, "orbit_size_mismatch"
        total += mult
        species.append(int(s_num[r]))
        coords.append(p)
        keys.append(WyckoffKey(sg, str(ds.wyckoffs[r]), idx, off))
    if total != len(s_num):
        return None, "orbits_do_not_rebuild_cell"
    return SymmetricCrystal(sg=sg, params=params, species=np.array(species), frac=np.array(coords),
                            wyckoff=keys, n_conv_sites=total), "ok"


@lru_cache(maxsize=None)
def centering_count(sg: int) -> int:
    """Lattice points per conventional cell (1 P, 2 C/I, 3 R on hexagonal axes, 4 F) = conv / primitive atoms."""
    R, _ = sg_ops(sg)
    return int(sum(np.array_equal(r, np.eye(3, dtype=r.dtype)) for r in R))


def expand(sg: int, params: np.ndarray, species, frac, tol: float = 1e-3):
    """Asymmetric unit -> (lattice matrix, frac coords, atomic numbers) of the full cell."""
    lat = params_to_matrix(constrain_params(params, sg))
    all_f, all_z = [], []
    for z, x in zip(species, frac):
        for p in orbit(np.mod(np.asarray(x, float), 1.0), sg, tol):
            all_f.append(p)
            all_z.append(int(z))
    return lat, np.array(all_f).reshape(-1, 3), np.array(all_z, dtype=int)


def to_structure(sg: int, params, species, frac, tol: float = 1e-3):
    from pymatgen.core import Lattice, Structure

    lat, f, z = expand(sg, params, species, frac, tol)
    return Structure(Lattice(lat), z.tolist(), f)
