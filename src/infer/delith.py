"""Charged-state construction: remove the redox-accessible working ions.

* ``redox_accessible_count``: how many ions can be removed before the redox-active
  cations reach their maximum oxidation state (from oxidation-state guesses).
* ``ewald_orderings``: enumerate (or sample) which ion sites to remove and keep the
  ``n`` lowest Ewald-energy orderings (fractional charges are spread uniformly over
  the redox-active cations to keep the cell neutral).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from src.utils.logging import get_logger

log = get_logger("delith")


def oxidation_guess(composition) -> dict[str, float] | None:
    try:
        g = composition.oxi_state_guesses(max_sites=-50)
    except Exception:
        return None
    return dict(g[0]) if g else None


def redox_accessible_count(structure, ion: str, z_ion: int, redox_max_ox: dict) -> int:
    """Max number of ``ion`` sites removable given the redox headroom of the other cations."""
    comp = structure.composition
    ox = oxidation_guess(comp)
    n_ion = int(round(comp[ion])) if ion in [e.symbol for e in comp.elements] else 0
    if ox is None or n_ion == 0:
        return 0
    electrons = 0.0
    for el, amt in comp.items():
        sym = el.symbol
        if sym == ion or sym not in redox_max_ox:
            continue
        electrons += max(0.0, float(redox_max_ox[sym]) - float(ox.get(sym, 0.0))) * amt
    return int(min(n_ion, math.floor(electrons / z_ion + 1e-9)))


def _decorate(structure, ion: str, removed: int, z_ion: int, ox: dict, redox_max_ox: dict) -> list[float]:
    """Per-site charges for the charged cell (uniform hole spreading over redox cations)."""
    comp = structure.composition
    redox = [s for s in ox if s != ion and s in redox_max_ox]
    n_redox = sum(comp[s] for s in redox) or 1.0
    extra = removed * z_ion / n_redox
    return [float(ox.get(site.specie.symbol, 0.0)) + (extra if site.specie.symbol in redox else 0.0) for site in structure]


def ewald_orderings(structure, ion: str, k: int, z_ion: int, redox_max_ox: dict, n_keep: int,
                    max_enum: int, seed: int = 0) -> list:
    """Return up to ``n_keep`` charged structures (k ions removed), lowest Ewald energy first."""
    from pymatgen.analysis.ewald import EwaldSummation

    ox = oxidation_guess(structure.composition)
    idx = [i for i, s in enumerate(structure) if s.specie.symbol == ion]
    if ox is None or k <= 0 or k > len(idx):
        return []
    total = math.comb(len(idx), k)
    rng = np.random.default_rng(seed)
    if total <= max_enum:
        combos = list(itertools.combinations(idx, k))
    else:
        combos = {tuple(sorted(rng.choice(idx, size=k, replace=False).tolist())) for _ in range(max_enum)}
        combos = list(combos)
    scored = []
    for rm in combos:
        s = structure.copy()
        s.remove_sites(list(rm))
        if len(s) == 0:
            continue
        charges = _decorate(s, ion, k, z_ion, ox, redox_max_ox)
        try:
            sd = s.copy()
            sd.add_oxidation_state_by_site(charges)
            e = EwaldSummation(sd).total_energy
        except Exception:
            e = float("inf")
        scored.append((e, s))
    scored.sort(key=lambda t: t[0])
    return [s for _, s in scored[:n_keep]]
