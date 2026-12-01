"""Screening pipeline (§7): tier 1 -> unique -> novel -> MLIP relax -> E_hull -> delithiate -> usable.

Every candidate becomes a dict with the measured numbers and boolean flags so that the
evaluation stage can compute validity / S.U.N. / pass-all rates from the same records.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.data.io import read_columns, read_table
from src.infer.delith import ewald_orderings, redox_accessible_count
from src.infer.hull import HullReference
from src.infer.mlip import get_calculator, ion_metal_energy_per_atom, relax_checked
from src.infer.rank import physical_voltage
from src.infer.rank import acceptance_flags
from src.infer.softbv import path_dimension
from src.utils.chem import (average_voltage, gravimetric_capacity, is_charge_balanced, min_interatomic_distance,
                            structure_from_row, volume_change)
from src.utils.logging import get_logger

log = get_logger("screen")


def lattice_check(s, lcfg) -> tuple[bool, str]:
    """Reject cells that are possible but absurd: wrong density, nearly flat, or needle-like."""
    if s is None:
        return False, "undecodable"
    # density first: the volume does not depend on the basis, and Niggli reduction of a degenerate
    # cell (e.g. 48 atoms in 1 Å^3) can exhaust memory inside pymatgen's lattice search
    vpa = abs(s.lattice.volume) / len(s)
    if not lcfg.min_vol_per_atom <= vpa <= lcfg.max_vol_per_atom:
        return False, "lattice_density"
    # pymatgen's Niggli search enumerates every lattice point within the longest edge; on a skewed
    # cell that is millions of points and can crash at C level (not catchable). LLL first shortens
    # the edges (cheap, always terminates); then bound the search size before running Niggli.
    try:
        lll = s.lattice.get_lll_reduced_lattice()
        r = max(lll.abc) * 1.2
        if 4.0 / 3.0 * np.pi * r ** 3 / abs(lll.volume) > lcfg.max_search_points:
            return False, "lattice_degenerate"
        red = lll.get_niggli_reduced_lattice()
    except (MemoryError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        return False, "lattice_degenerate"
    L = red.matrix
    heights = [red.volume / np.linalg.norm(np.cross(L[(i + 1) % 3], L[(i + 2) % 3])) for i in range(3)]
    if min(heights) < lcfg.min_height:
        return False, "lattice_flat"
    if max(red.abc) / min(heights) > lcfg.max_aspect:
        return False, "lattice_aspect"
    return True, "ok"


def tier1(s, ion: str | None, scfg, decode_reason: str | None = None) -> tuple[bool, str]:
    if s is None:
        return False, f"undecodable:{decode_reason}" if decode_reason else "undecodable"
    if scfg.lattice.check:
        ok, why = lattice_check(s, scfg.lattice)
        if not ok:
            return False, why
    if min_interatomic_distance(s) < scfg.min_dist:
        return False, "sites_too_close"
    if scfg.check_charge_balance and not is_charge_balanced(s.composition, scfg.use_smact):
        return False, "not_charge_balanced"
    if ion is not None and scfg.require_ion and ion not in {e.symbol for e in s.composition.elements}:
        return False, "ion_absent"
    return True, "ok"


def unique_mask(structs: list, matcher) -> list[bool]:
    """True for the first member of every StructureMatcher-equivalence class (None -> False)."""
    keep = [False] * len(structs)
    seen: dict[str, list] = {}
    for i, s in enumerate(structs):
        if s is None:
            continue
        f = s.composition.reduced_formula
        group = seen.setdefault(f, [])
        if any(matcher.fit(s, t) for t in group):
            continue
        group.append(s)
        keep[i] = True
    return keep


class NoveltyIndex:
    """Reference set = all master rows (LeMat + Energy-GNoME), looked up by reduced formula."""

    def __init__(self, master_path, matcher):
        self.path = master_path
        self.matcher = matcher
        self.formulas = set(read_columns(master_path, ["formula"])["formula"])

    @lru_cache(maxsize=4096)
    def _refs(self, formula: str):
        t = read_table(self.path, columns=["lattice", "frac_coords", "atomic_numbers"],
                       filters=[("formula", "==", formula)])
        return [structure_from_row(r) for r in t.to_pylist()]

    def is_novel(self, s) -> bool:
        f = s.composition.reduced_formula
        if f not in self.formulas:
            return True
        return not any(self.matcher.fit(s, r) for r in self._refs(f))


class Screener:
    def __init__(self, cfg, paths, mlip_name: str):
        from pymatgen.analysis.structure_matcher import StructureMatcher

        self.cfg = cfg
        self.icfg = cfg.infer
        self.scfg = cfg.infer.screen
        m = self.scfg.matcher
        self.matcher = StructureMatcher(ltol=m.ltol, stol=m.stol, angle_tol=m.angle_tol)
        self.novelty = NoveltyIndex(paths.master, self.matcher)
        self.hull = HullReference(paths.master, self.scfg.energy_col, self.scfg.apply_mp2020_correction)
        self.mlip_name = mlip_name
        self.ions = dict(cfg.data.ions)
        self._calc = None
        self._mu: dict[str, float] = {}

    @property
    def calc(self):
        if self._calc is None:
            self._calc = get_calculator(self.mlip_name, self.icfg.mlip.device, self.icfg.mlip.model_id,
                                        str(self.icfg.mlip.get("dtype", "float64")))
        return self._calc

    def mu(self, ion: str) -> float:
        if ion not in self._mu:
            self._mu[ion] = ion_metal_energy_per_atom(ion, self.calc, self.icfg)
        return self._mu[ion]

    def _hull(self, s, e):
        h = self.hull.e_above_hull(s, e)
        if h is None and self.scfg.missing_hull_policy == "zero":
            return 0.0
        return h

    # ------------------------------------------------------------------ main entry
    def screen(self, structures: list, ion: str, request: dict, run_mlip: bool = True,
               decode_reasons: list[str] | None = None) -> list[dict]:
        z = int(self.ions.get(ion, 1))
        recs = []
        for i, s in enumerate(structures):
            ok, why = tier1(s, ion, self.scfg, decode_reasons[i] if decode_reasons else None)
            recs.append({"idx": i, "structure": s, "formula": s.composition.reduced_formula if s is not None else None,
                         "nsites": len(s) if s is not None else 0, "valid": ok, "tier1_reason": why,
                         "unique": False, "novel": False, "stable": False, "charged_stable": False, "usable": False,
                         "e_hull": None, "e_hull_charged": None, "voltage": None, "capacity": None,
                         "delta_vol": None, "path_dim": None, "n_removed": 0, "unphysical": False})
        valid = [r["structure"] if r["valid"] else None for r in recs]
        for r, u in zip(recs, unique_mask(valid, self.matcher)):
            r["unique"] = bool(u)
        for r in recs:
            if r["unique"]:
                r["novel"] = self.novelty.is_novel(r["structure"])
        if not run_mlip:
            return recs
        todo = [r for r in recs if r["valid"] and r["unique"] and r["novel"]][: int(self.scfg.max_relax)]
        for r in todo:
            try:
                self._relax_and_measure(r, ion, z, request)
            except Exception as e:  # never let one candidate kill a request
                log.warning("candidate %d failed: %s", r["idx"], e)
        return recs

    def _relax_and_measure(self, r: dict, ion: str, z: int, request: dict) -> None:
        rcfg = self.icfg.relax
        s_d, e_d, _, why = relax_checked(r["structure"], self.calc, rcfg)
        if s_d is None:
            r["tier1_reason"] = why
            r["unphysical"] = why != "relax_failed"
            return
        r["relaxed"] = s_d
        r["e_hull"] = self._hull(s_d, e_d)
        r.update(acceptance_flags(r, request, self.scfg))
        if not r["stable"] and self.scfg.stop_if_unstable:
            return
        k = redox_accessible_count(s_d, ion, z, dict(self.icfg.delith.redox_max_ox))
        r["n_removed"] = k
        if k <= 0:
            return
        best = None
        for s_c in ewald_orderings(s_d, ion, k, z, dict(self.icfg.delith.redox_max_ox),
                                   int(self.scfg.n_orderings), int(self.scfg.max_enum_orderings), int(self.cfg.seed)):
            rs, e, _, _why = relax_checked(s_c, self.calc, rcfg)
            if rs is not None and (best is None or e < best[1]):
                best = (rs, e)
        if best is None:
            return
        s_c, e_c = best
        r["charged"] = s_c
        r["e_hull_charged"] = self._hull(s_c, e_c)
        r["voltage"] = average_voltage(e_d, e_c, k, self.mu(ion), z)
        if not physical_voltage(r["voltage"], self.scfg):
            r["tier1_reason"] = "voltage_unphysical"
            r["unphysical"] = True
        r["capacity"] = gravimetric_capacity(k, z, s_d.composition.weight)
        r["delta_vol"] = volume_change(s_d.volume, s_c.volume)
        r["path_dim"] = path_dimension(s_d, ion, z, self.icfg.softbv)
        r.update(acceptance_flags(r, request, self.scfg))


def records_table(recs: list[dict]):
    import pandas as pd

    cols = ["idx", "formula", "nsites", "valid", "tier1_reason", "unique", "novel", "stable", "charged_stable",
            "usable", "e_hull", "e_hull_charged", "voltage", "capacity", "delta_vol", "path_dim", "n_removed",
            "unphysical"]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in recs], columns=cols)


def sun_flags(recs: list[dict]) -> np.ndarray:
    return np.array([bool(r["valid"] and r["unique"] and r["novel"] and r["stable"]) for r in recs])
