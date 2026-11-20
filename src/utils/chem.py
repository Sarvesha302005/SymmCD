"""Pure chemistry / structure helpers (no I/O). Unit-tested in tests/test_chem.py."""
from __future__ import annotations

import itertools
import json
import random

import numpy as np

FARADAY_MAH_PER_MOL = 26801.4805  # F / 3.6  (C/mol -> mAh/mol)

NOBLE_GASES = {"He", "Ne", "Ar", "Kr", "Xe", "Rn", "Og"}
# lanthanides + actinides (La and Ac included: they start the f-block series)
F_BLOCK = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
}
# MP2020 GGA+U elements (applied when the compound contains O or F)
U_ELEMENTS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}
U_ANIONS = {"O", "F"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


# --------------------------------------------------------------------------- structures
def structure_from_arrays(lattice, frac, numbers):
    from pymatgen.core import Lattice, Structure

    lat = np.asarray(lattice, dtype=float).reshape(3, 3)
    fr = np.asarray(frac, dtype=float).reshape(-1, 3)
    return Structure(Lattice(lat), [int(z) for z in numbers], fr)


def structure_to_arrays(s) -> dict:
    return {
        "lattice": s.lattice.matrix.reshape(-1).astype(float).tolist(),
        "frac_coords": s.frac_coords.reshape(-1).astype(float).tolist(),
        "atomic_numbers": [int(z) for z in s.atomic_numbers],
    }


def structure_from_row(row) -> "Structure":  # noqa: F821
    return structure_from_arrays(row["lattice"], row["frac_coords"], row["atomic_numbers"])


def structure_json(s) -> str:
    return json.dumps(s.as_dict())


def min_interatomic_distance(s) -> float:
    if len(s) < 2:
        # single-site cell: distance to own periodic image
        return float(min(s.lattice.abc))
    dm = s.distance_matrix
    np.fill_diagonal(dm, np.inf)
    m = float(dm.min())
    # also self-images for tiny cells
    return min(m, float(min(s.lattice.abc)))


def chemsys(elements) -> str:
    return "-".join(sorted(set(str(e) for e in elements)))


def framework_chemsys(elements, ions) -> str:
    """Chemical system with working ions removed (used for leakage-free splitting)."""
    rest = sorted(set(str(e) for e in elements) - set(ions))
    return "-".join(rest) if rest else chemsys(elements)


def subsystems(cs: str) -> list[str]:
    els = cs.split("-")
    out = []
    for r in range(1, len(els) + 1):
        out.extend("-".join(sorted(c)) for c in itertools.combinations(els, r))
    return out


def u_setting(elements) -> str:
    """MP2020 convention: GGA+U iff compound has a U element and O or F."""
    els = set(str(e) for e in elements)
    return "GGA+U" if (els & U_ELEMENTS and els & U_ANIONS) else "GGA"


def has_forbidden_elements(elements, noble=True, f_block=True, extra=()) -> bool:
    els = set(str(e) for e in elements)
    if noble and els & NOBLE_GASES:
        return True
    if f_block and els & F_BLOCK:
        return True
    return bool(els & set(extra))


# --------------------------------------------------------------------------- electrochemistry
def average_voltage(e_discharged: float, e_charged: float, dx: float, mu_ion: float, z_ion: int = 1) -> float:
    """V = -[E(Ion_x Host) - E(Host) - x * E(Ion_metal)] / (z * x).

    Energies are totals (eV) for the same amount of host framework; ``dx`` is the
    number of inserted ions per that framework amount; ``mu_ion`` is the ion-metal
    energy per atom (eV). Result in V vs the ion's own metal.
    """
    if dx <= 0:
        raise ValueError("dx must be > 0")
    return -(e_discharged - e_charged - dx * mu_ion) / (z_ion * dx)


def gravimetric_capacity(n_ions: float, z_ion: int, molar_mass_g: float) -> float:
    """Capacity in mAh/g for ``n_ions`` exchanged per formula of mass ``molar_mass_g``."""
    if molar_mass_g <= 0:
        raise ValueError("molar mass must be > 0")
    return n_ions * z_ion * FARADAY_MAH_PER_MOL / molar_mass_g


def volume_change(v_discharged: float, v_charged: float) -> float:
    """Relative volume change |V_d - V_c| / min(V_d, V_c) (ratio, not %)."""
    return abs(v_discharged - v_charged) / min(v_discharged, v_charged)


def is_charge_balanced(composition, use_smact: bool = True) -> bool:
    """SMACT charge-neutrality test; falls back to pymatgen oxidation-state guesses."""
    from pymatgen.core import Composition

    comp = Composition(composition) if not hasattr(composition, "elements") else composition
    if len(comp.elements) == 1:
        return True  # elemental (metal) phases are trivially neutral
    if use_smact:
        try:
            from smact.screening import smact_validity

            return bool(smact_validity(comp.reduced_formula))
        except ImportError:
            pass
        except Exception:
            return False
    try:
        return len(comp.oxi_state_guesses(max_sites=-50)) > 0
    except Exception:
        return False
