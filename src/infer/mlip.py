"""One MLIP for all relaxations. Choice comes from energy_check (lowest hull error vs dft_hull).

Backends are imported lazily; install only the one you use:
  mace_mp / mace_omat     -> pip install mace-torch
  orb_conserv_inf / orb_direct_20 -> pip install orb-models
  uma                     -> pip install fairchem-core   (needs HF access to facebook/UMA)
  toy                     -> built-in Morse pair potential, smoke tests only (NOT physical)
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from src.utils.logging import get_logger

log = get_logger("mlip")


def resolve_mlip_name(icfg, paths) -> str:
    if icfg.mlip.name != "auto":
        return icfg.mlip.name
    try:
        return json.loads(paths.energy_check_json.read_text())["decisions"]["mlip_choice"]
    except Exception:
        log.warning("energy_check.json not found; falling back to %s", icfg.mlip.fallback)
        return icfg.mlip.fallback


@lru_cache(maxsize=4)
def get_calculator(name: str, device: str = "cpu", model_id: str | None = None):
    if name == "mace_mp":
        from mace.calculators import mace_mp

        return mace_mp(model=model_id or "medium", device=device, default_dtype="float64")
    if name == "mace_omat":
        from mace.calculators import mace_mp

        return mace_mp(model=model_id or "medium-omat-0", device=device, default_dtype="float64")
    if name in ("orb_conserv_inf", "orb_direct_20"):
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator

        loader = {"orb_conserv_inf": "orb_v3_conservative_inf_omat", "orb_direct_20": "orb_v3_direct_20_omat"}[name]
        return ORBCalculator(getattr(pretrained, model_id or loader)(device=device), device=device)
    if name == "uma":
        from fairchem.core import FAIRChemCalculator, pretrained_mlip

        return FAIRChemCalculator(pretrained_mlip.get_predict_unit(model_id or "uma-s-1", device=device), task_name="omat")
    if name == "toy":
        from ase.calculators.morse import MorsePotential

        return MorsePotential(epsilon=0.3, r0=2.2, rho0=4.0, rcut1=4.0, rcut2=5.0)
    raise ValueError(f"unknown MLIP backend {name}")


def relax(structure, calc, fmax: float, steps: int, relax_cell: bool = True):
    """Relax with FIRE (+ FrechetCellFilter). Returns (relaxed Structure, total energy eV, converged)."""
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    obj = FrechetCellFilter(atoms) if relax_cell else atoms
    opt = FIRE(obj, logfile=None)
    try:
        converged = bool(opt.run(fmax=fmax, steps=steps))
    except Exception as e:
        log.debug("relaxation failed: %s", e)
        return None, None, False
    e = float(atoms.get_potential_energy())
    if not np.isfinite(e):
        return None, None, False
    return AseAtomsAdaptor.get_structure(atoms), e, converged


def ion_metal_energy_per_atom(ion: str, calc, icfg) -> float:
    """Relax the elemental ion reference (bcc Li etc.) with the same MLIP."""
    from ase.build import bulk
    from pymatgen.io.ase import AseAtomsAdaptor

    ref = dict(icfg.ion_metal_refs).get(ion)
    if ref is None:
        atoms = bulk(ion)
    else:
        atoms = bulk(ion, ref.crystal, a=ref.a, **({"c": ref.c} if ref.get("c") else {}))
    s = AseAtomsAdaptor.get_structure(atoms)
    rs, e, _ = relax(s, calc, icfg.relax.fmax, icfg.relax.steps)
    if rs is None:
        raise RuntimeError(f"could not relax {ion} metal reference")
    return e / len(rs)
