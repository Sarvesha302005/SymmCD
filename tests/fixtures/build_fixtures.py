"""Builds the synthetic smoke/test fixtures (deterministic, no network).

    python tests/fixtures/build_fixtures.py

Writes (all small, committed to the repo):
  lemat_bulk.jsonl     LeMat-Bulk-like records (OPTIMADE fields)
  lemat_hull.csv       LeMat-Bulk-DFT-Hull-All-like rows (joined on immutable_id)
  egnome/cathode.csv   Energy-GNoME-like cathode table (real header)
  egnome/data/final/cathodes/insertion/<Ion>/cif/<id>.cif

Structures are hand-specified (lattice + Wyckoff representatives, expanded with
pymatgen). Energies are SYNTHETIC: chosen so that mined voltages reproduce the
§5 sanity values (LiCoO2 3.95 V, LiFePO4 3.45 V, LiMn2O4 4.05 V, ...).
They are not physical data.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from src.data.voltage_mining import framework_info  # noqa: E402

IONS = {"Li": 1, "Na": 1, "K": 1, "Mg": 2, "Ca": 2}
MU = {"Li": -1.90, "Na": -1.31, "K": -1.10, "Mg": -1.60, "Ca": -1.99}   # synthetic eV/atom


def sg(symbol, lat, species, coords):
    return Structure.from_spacegroup(symbol, lat, species, coords)


def layered(a, c, ion, tm, z=0.24):
    # O z chosen for realistic M-O (~1.92 A) and ion-O (Li 2.09, Na ~2.35, K ~2.7 A) bonds
    sp = ([ion] if ion else []) + [tm, "O"]
    co = ([[0, 0, 0]] if ion else []) + [[0, 0, 0.5], [0, 0, z]]
    return sg("R-3m", Lattice.hexagonal(a, c), sp, co)


def olivine(a, b, c, ion):
    sp = ([ion] if ion else []) + ["Fe", "P", "O", "O", "O"]
    co = ([[0, 0, 0]] if ion else []) + [[.2822, .25, .9747], [.0950, .25, .4182], [.0968, .25, .7428],
                                        [.4573, .25, .2067], [.1658, .0464, .2848]]
    return sg("Pnma", Lattice.orthorhombic(a, b, c), sp, co)


def spinel(a, a_site, b_site="Mn", x=0.388):
    # Fd-3m origin choice 1 (pymatgen default): 8a (0,0,0), 16d (5/8,5/8,5/8), 32e (x,x,x)
    sp = ([a_site] if a_site else []) + [b_site, "O"]
    co = ([[0, 0, 0]] if a_site else []) + [[5 / 8, 5 / 8, 5 / 8], [x, x, x]]
    return sg("Fd-3m", Lattice.cubic(a), sp, co)


def rocksalt(a, A, B):
    return sg("Fm-3m", Lattice.cubic(a), [A, B], [[0, 0, 0], [0.5, 0.5, 0.5]])


def bcc(a, el):
    return sg("Im-3m", Lattice.cubic(a), [el], [[0, 0, 0]])


def fcc(a, el):
    return sg("Fm-3m", Lattice.cubic(a), [el], [[0, 0, 0]])


def hcp(a, c, el):
    return sg("P6_3/mmc", Lattice.hexagonal(a, c), [el], [[1 / 3, 2 / 3, 0.25]])


# --------------------------------------------------------------------------- LeMat entries
# (id, structure, energy_per_atom or None (-> from pair), dft_hull, extra)
def lemat_entries():
    E = []
    add = lambda i, s, epa, hull=0.0, **kw: E.append({"id": i, "s": s, "epa": epa, "hull": hull, **kw})  # noqa: E731
    # elemental references
    add("mp-135", bcc(3.44, "Li"), MU["Li"])
    add("mp-127", bcc(4.23, "Na"), MU["Na"])
    add("mp-58", bcc(5.23, "K"), MU["K"])
    add("mp-153", hcp(3.21, 5.21, "Mg"), MU["Mg"])
    add("mp-132", fcc(5.58, "Ca"), MU["Ca"])
    add("mp-54", hcp(2.51, 4.07, "Co"), -7.11)
    add("mp-13", bcc(2.87, "Fe"), -8.47)
    add("mp-35", bcc(2.89, "Mn"), -9.16)
    add("mp-23", fcc(3.52, "Ni"), -5.78)
    add("mp-12957", Structure(Lattice.cubic(5.0), ["O", "O"], [[0, 0, 0], [0.242, 0, 0]]), -4.95)
    add("mp-157", sg("Pm-3m", Lattice.cubic(2.4), ["P"], [[0, 0, 0]]), -5.41)
    add("mp-72", hcp(2.95, 4.68, "Ti"), -7.89)
    add("mp-79", hcp(2.66, 4.95, "Zn"), -1.26)
    add("mp-134", fcc(4.05, "Al"), -3.75)
    # hosts (charged ends)
    add("mp-1001", layered(2.82, 13.6, None, "Co"), -6.10, 0.02)            # CoO2
    add("mp-1002", layered(2.81, 13.4, None, "Ni"), -5.60, 0.03)            # NiO2
    add("oqmd-2001", olivine(9.82, 5.79, 4.79, None), -6.95, 0.01)          # FePO4 (cross-database)
    add("agm0003001", spinel(8.03, None), -6.55, 0.04)                      # lambda-MnO2
    # discharged ends: energy from target voltage
    add("mp-2002", layered(2.82, 14.05, "Li", "Co"), None, 0.0, pair=("mp-1001", "Li", 3.95))   # LiCoO2
    add("mp-2003", layered(2.88, 14.2, "Li", "Ni"), None, 0.0, pair=("mp-1002", "Li", 3.85))    # LiNiO2
    add("mp-2004", olivine(10.33, 6.01, 4.69, "Li"), None, 0.0, pair=("oqmd-2001", "Li", 3.45))  # LiFePO4
    add("mp-2005", spinel(8.24, "Li"), None, 0.0, pair=("agm0003001", "Li", 4.05))             # LiMn2O4
    add("mp-2006", layered(2.89, 15.6, "Na", "Co", 0.227), None, 0.01, pair=("mp-1001", "Na", 3.00))  # NaCoO2
    add("mp-2007", olivine(10.41, 6.22, 4.95, "Na"), None, 0.02, pair=("oqmd-2001", "Na", 2.90))    # NaFePO4
    # misc stable compounds (Regime A geometry)
    add("mp-1265", rocksalt(4.21, "Mg", "O"), -5.99)
    add("mp-2605", rocksalt(4.81, "Ca", "O"), -6.44)
    add("mp-1960", sg("Fm-3m", Lattice.cubic(4.61), ["Li", "O"], [[.25, .25, .25], [0, 0, 0]]), -4.76)  # Li2O
    add("mp-2657", sg("P4_2/mnm", Lattice.tetragonal(4.594, 2.959), ["Ti", "O"], [[0, 0, 0], [.305, .305, 0]]), -8.85)
    add("mp-2133", sg("P6_3mc", Lattice.hexagonal(3.25, 5.21), ["Zn", "O"], [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, .382]]), -4.55)
    add("mp-1143", sg("R-3c", Lattice.hexagonal(4.76, 13.0), ["Al", "O"], [[0, 0, .352], [.306, 0, .25]]), -7.48)
    add("mp-4019", sg("Pm-3m", Lattice.cubic(3.84), ["Ca", "Ti", "O"], [[0, 0, 0], [.5, .5, .5], [.5, .5, 0]]), -7.97)
    add("agm0004001", spinel(8.08, "Mg", "Al", 0.387), -7.05, 0.0)          # MgAl2O4
    # rows that cleaning / merging must remove
    add("mp-23154", fcc(5.26, "Ar"), -0.06)                                 # noble gas
    add("mp-2511", rocksalt(5.30, "La", "N"), -8.0)                         # f-block
    add("mp-9001", Structure(Lattice.cubic(4.0), ["Li", "Li", "O"], [[0, 0, 0], [0.05, 0, 0], [.5, .5, .5]]), -3.0)  # too close
    add("mp-9002", rocksalt(4.20, "Mg", "O"), -5.0, 3.0)                    # hull outlier
    add("mp-9003", rocksalt(4.22, "Mg", "O"), -5.98, 0.004, fp="fp-mp-1265")  # duplicate fingerprint of MgO
    add("mp-9004", sg("P6_3mc", Lattice.hexagonal(3.25, 5.21), ["Zn", "O"], [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, .382]]),
        -4.55, 0.0, ndim=2)                                                 # not 3D
    return E


def resolve_energies(E):
    by_id = {e["id"]: e for e in E}
    for e in E:
        if e["epa"] is not None:
            continue
        host_id, ion, v = e["pair"]
        h = by_id[host_id]
        fw_d, x_d, atoms_d, _ = framework_info(e["s"].composition.reduced_formula, ion)
        fw_c, x_c, atoms_c, _ = framework_info(h["s"].composition.reduced_formula, ion)
        assert fw_d == fw_c, (fw_d, fw_c)
        dx = x_d - x_c
        e_c = h["epa"] * atoms_c
        e_d = e_c + dx * MU[ion] - IONS[ion] * dx * v
        e["epa"] = e_d / atoms_d


def write_lemat(E):
    rng = np.random.default_rng(0)
    bulk, hull = [], []
    for e in E:
        s: Structure = e["s"]
        n = len(s)
        energy = e["epa"] * n
        bulk.append({
            "immutable_id": e["id"],
            "lattice_vectors": s.lattice.matrix.round(6).tolist(),
            "cartesian_site_positions": s.cart_coords.round(6).tolist(),
            "species_at_sites": [sp.symbol for sp in s.species],
            "elements": sorted({sp.symbol for sp in s.species}),
            "nsites": n,
            "chemical_formula_reduced": s.composition.reduced_formula,
            "energy": round(energy, 6),
            "functional": "pbe",
            "cross_compatibility": True,
            "entalpic_fingerprint": e.get("fp", f"fp-{e['id']}"),
            "dimension_types": [1, 1, 1] if e.get("ndim", 3) == 3 else [1, 1, 0],
            "nperiodic_dimensions": e.get("ndim", 3),
        })
        h = e["hull"]
        hull.append({
            "immutable_id": e["id"], "nsites": n, "dft_hull": h,
            "true_energy": round(energy - 0.01 * n, 6),          # emulates a correction term
            "mace_mp_hull": round(max(0.0, h + rng.normal(0, 0.04)), 4),
            "mace_omat_hull": round(max(0.0, h + rng.normal(0, 0.03)), 4),
            "orb_conserv_inf_hull": round(max(0.0, h + rng.normal(0, 0.005)), 4),
            "orb_direct_20_hull": round(max(0.0, h + rng.normal(0, 0.02)), 4),
            "uma_hull": round(max(0.0, h + rng.normal(0, 0.01)), 4),
        })
    (ROOT / "lemat_bulk.jsonl").write_text("\n".join(json.dumps(b) for b in bulk) + "\n")
    with open(ROOT / "lemat_hull.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hull[0]))
        w.writeheader()
        w.writerows(hull)


# --------------------------------------------------------------------------- Energy-GNoME
EG_HEADER = ["Material Id", "Composition", "Crystal System", "Formation Energy (eV/atom)", "Formula",
             "Average Voltage (V)", "Average Voltage (deviation) (V)", "AI-experts confidence (-)",
             "AI-experts confidence (deviation) (-)", "Max Volume expansion (-)", "Max Volume expansion (deviation) (-)",
             "Stability charge (eV/atom)", "Stability charge (deviation) (eV/atom)", "Stability discharge (eV/atom)",
             "Stability discharge (deviation) (eV/atom)", "Volumetric capacity (mAh/L)", "Gravimetric capacity (mAh/g)",
             "Volumetric energy (Wh/L)", "Gravimetric energy (Wh/kg)", "Cathode Type", "Working Ion", "Ranking", "File",
             "_folder_path", "Note"]


def egnome_entries():
    # (id, structure, ion, V, Q, conf, stab_charge, stab_discharge, dvol)
    return [
        ("a1b2c3d401", layered(2.82, 14.05, "Li", "Co"), "Li", 3.80, 140.0, 0.95, 0.03, 0.01, 0.02),  # overlap w/ LeMat
        ("a1b2c3d402", layered(2.80, 14.4, "Li", "Mn"), "Li", 3.20, 160.0, 0.90, 0.05, 0.02, 0.04),
        ("a1b2c3d403", layered(2.86, 15.9, "Na", "Mn", 0.229), "Na", 2.80, 120.0, 0.88, 0.04, 0.02, 0.05),
        ("a1b2c3d404", layered(2.92, 17.2, "K", "Co", 0.211), "K", 2.50, 90.0, 0.85, 0.06, 0.03, 0.06),
        ("a1b2c3d405", spinel(8.30, "Mg"), "Mg", 2.90, 200.0, 0.83, 0.07, 0.02, 0.03),
        ("a1b2c3d406", spinel(8.45, "Ca"), "Ca", 2.70, 180.0, 0.80, 0.08, 0.04, 0.04),
        ("a1b2c3d407", layered(2.95, 14.6, "Li", "Ti"), "Li", 1.50, 120.0, 0.78, 0.02, 0.01, 0.01),
        ("a1b2c3d408", layered(2.96, 14.4, "Li", "Fe"), "Li", 2.90, 150.0, 0.86, 0.05, 0.02, 0.03),
        ("a1b2c3d409", layered(3.00, 16.0, "Na", "Fe", 0.229), "Na", 3.00, 110.0, 0.82, 0.04, 0.03, 0.04),
        ("a1b2c3d410", layered(2.97, 15.8, "Na", "Ni", 0.228), "Na", 3.10, 120.0, 0.52, 0.04, 0.02, 0.03),  # low confidence
        ("a1b2c3d411", layered(2.90, 14.4, "Li", "Cr"), "Li", 3.60, 130.0, 0.92, 0.30, 0.02, 0.03),  # charge unstable
        ("a1b2c3d412", rocksalt(4.40, "Mg", "Ni"), "Mg", 1.20, 300.0, 0.55, 0.05, 0.05, 0.08),       # low confidence
    ]


def write_egnome():
    out_csv = ROOT / "egnome" / "cathode.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for mid, s, ion, v, q, conf, sc, sd, dv in egnome_entries():
        folder = f"data/final/cathodes/insertion/{ion}/cif"
        cdir = ROOT / "egnome" / folder
        cdir.mkdir(parents=True, exist_ok=True)
        CifWriter(s).write_file(cdir / f"{mid}.cif")
        comp = s.composition
        rows.append([mid, "".join(f"{e}{int(a)}" for e, a in comp.items()), "trigonal", -1.5,
                     comp.reduced_formula, v, 0.1 * v / 3, conf, 0.05, dv, 0.005, sc, 0.01, sd, 0.002,
                     q * 4.0, q, q * v * 4.0, q * v, "insertion", ion, 0.5, mid, folder, ""])
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EG_HEADER)
        w.writerows(rows)


def main():
    E = lemat_entries()
    resolve_energies(E)
    write_lemat(E)
    write_egnome()
    n = len(E) + len(egnome_entries())
    assert n <= 50, n
    print(f"wrote {len(E)} LeMat + {len(egnome_entries())} Energy-GNoME fixture structures ({n} total)")


if __name__ == "__main__":
    main()
