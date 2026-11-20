"""Place MLIP energies on the LeMat DFT convex hull.

The MLIP total energy gets MP2020-style corrections (configurable) and is compared to
a PhaseDiagram built from LeMat DFT entries of every sub-system of the candidate's
chemical system. Stability always means E_hull, never formation energy.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.data.io import read_columns
from src.data.schema import SOURCE_LEMAT
from src.utils.chem import subsystems, u_setting
from src.utils.logging import get_logger

log = get_logger("hull")


class HullReference:
    def __init__(self, master_path, energy_col: str = "energy_per_atom", apply_correction: bool = True):
        df = read_columns(master_path, ["id", "source", "formula", "chemsys", energy_col])
        df = df[(df["source"] == SOURCE_LEMAT) & df[energy_col].notna()]
        self.by_chemsys = {k: g[["id", "formula", energy_col]].to_numpy() for k, g in df.groupby("chemsys")}
        self.energy_col = energy_col
        self.apply_correction = apply_correction

    def entries_for(self, cs: str):
        from pymatgen.core import Composition
        from pymatgen.entries.computed_entries import ComputedEntry

        out = []
        for sub in subsystems(cs):
            for rid, f, epa in self.by_chemsys.get(sub, []):
                c = Composition(f)
                out.append(ComputedEntry(c, float(epa) * c.num_atoms, entry_id=str(rid)))
        return out

    def correct(self, structure, energy: float):
        """Wrap a MLIP energy in a ComputedStructureEntry and apply MP2020 corrections if enabled."""
        from pymatgen.entries.computed_entries import ComputedStructureEntry

        els = [e.symbol for e in structure.composition.elements]
        rt = u_setting(els)
        entry = ComputedStructureEntry(structure, energy, parameters={"run_type": rt, "hubbards": {}})
        if not self.apply_correction:
            return entry
        try:
            from pymatgen.entries.compatibility import MaterialsProject2020Compatibility

            compat = MaterialsProject2020Compatibility(check_potcar=False)
            ok = compat.process_entries([entry], clean=True, inplace=False)
            return ok[0] if ok else entry
        except Exception as e:
            log.debug("MP2020 correction skipped: %s", e)
            return entry

    def e_above_hull(self, structure, energy: float) -> float | None:
        from pymatgen.analysis.phase_diagram import PhaseDiagram

        entry = self.correct(structure, energy)
        cs = "-".join(sorted({e.symbol for e in structure.composition.elements}))
        refs = self.entries_for(cs)
        els = {e.symbol for e in structure.composition.elements}
        have = {e.symbol for r in refs for e in r.composition.elements if r.composition.is_element}
        if not els <= have:
            return None  # missing elemental references -> hull undefined
        try:
            pd_ = PhaseDiagram(refs + [entry])
            return float(pd_.get_e_above_hull(entry, allow_negative=True))
        except Exception as e:
            log.debug("hull failed for %s: %s", cs, e)
            return None
