"""Column schemas for the interim / processed tables.

Structures are stored as three list columns (``lattice`` 9 floats in Å, row-major
lattice vectors; ``frac_coords`` 3n floats; ``atomic_numbers`` n ints) — an exact,
compact equivalent of pymatgen JSON. Use ``src.utils.chem.structure_from_row``.
"""
from __future__ import annotations

import pyarrow as pa

SOURCE_LEMAT = "lemat_dft"
SOURCE_EGNOME = "egnome_ml"
SOURCES = (SOURCE_LEMAT, SOURCE_EGNOME)

STRUCTURE_FIELDS = [
    pa.field("lattice", pa.list_(pa.float64())),
    pa.field("frac_coords", pa.list_(pa.float64())),
    pa.field("atomic_numbers", pa.list_(pa.int16())),
]

# rows coming out of clean.py (both sources)
CLEAN_SCHEMA = pa.schema([
    pa.field("id", pa.string()),
    pa.field("source", pa.string()),
    pa.field("formula", pa.string()),            # reduced formula
    pa.field("elements", pa.list_(pa.string())),
    pa.field("chemsys", pa.string()),
    pa.field("nsites", pa.int32()),              # primitive Niggli cell
    pa.field("spacegroup", pa.int32()),
    pa.field("volume_per_atom", pa.float64()),
    pa.field("u_setting", pa.string()),
    pa.field("fingerprint", pa.string()),
    # LeMat energetics (null for egnome rows)
    pa.field("energy_per_atom", pa.float64()),
    pa.field("true_energy_per_atom", pa.float64()),
    pa.field("dft_hull", pa.float64()),
    pa.field("mace_mp_hull", pa.float64()),
    pa.field("mace_omat_hull", pa.float64()),
    pa.field("orb_conserv_inf_hull", pa.float64()),
    pa.field("orb_direct_20_hull", pa.float64()),
    pa.field("uma_hull", pa.float64()),
    # Energy-GNoME labels (null for LeMat rows unless an overlap was annotated)
    pa.field("eg_material_id", pa.string()),
    pa.field("eg_working_ion", pa.string()),
    pa.field("eg_voltage", pa.float64()),
    pa.field("eg_voltage_std", pa.float64()),
    pa.field("eg_capacity", pa.float64()),
    pa.field("eg_stability_discharge", pa.float64()),
    pa.field("eg_stability_discharge_std", pa.float64()),
    pa.field("eg_stability_charge", pa.float64()),
    pa.field("eg_stability_charge_std", pa.float64()),
    pa.field("eg_volume_expansion", pa.float64()),
    pa.field("eg_volume_expansion_std", pa.float64()),
    pa.field("eg_confidence", pa.float64()),
    pa.field("eg_confidence_std", pa.float64()),
    pa.field("eg_formation_energy", pa.float64()),
    pa.field("eg_crystal_system", pa.string()),
    pa.field("eg_cathode_type", pa.string()),
    *STRUCTURE_FIELDS,
])

MLIP_HULL_COLS = ["mace_mp_hull", "mace_omat_hull", "orb_conserv_inf_hull", "orb_direct_20_hull", "uma_hull"]
EG_COLS = [f.name for f in CLEAN_SCHEMA if f.name.startswith("eg_")]
LIST_COLS = ["lattice", "frac_coords", "atomic_numbers", "elements"]

PAIRS_SCHEMA = pa.schema([
    pa.field("discharged_id", pa.string()),
    pa.field("charged_id", pa.string()),
    pa.field("working_ion", pa.string()),
    pa.field("framework", pa.string()),
    pa.field("x_discharged", pa.float64()),
    pa.field("x_charged", pa.float64()),
    pa.field("voltage", pa.float64()),
    pa.field("voltage_formula", pa.float64()),
    pa.field("capacity", pa.float64()),
    pa.field("delta_vol", pa.float64()),
    pa.field("e_hull_discharged", pa.float64()),
    pa.field("e_hull_charged", pa.float64()),
    pa.field("cross_source", pa.bool_()),
    pa.field("needs_inspection", pa.bool_()),
    pa.field("u_setting", pa.string()),
    pa.field("best_for_discharged", pa.bool_()),
])

# master.parquet (§3 of CLAUDE.md) + bookkeeping columns
MASTER_REQUIRED = [
    "id", "source", "formula", "elements", "chemsys", "framework_chemsys", "nsites", "spacegroup",
    "crystal_system", "working_ion", "voltage", "capacity", "e_hull", "e_hull_charged", "delta_vol",
    "label_source", "weight", "is_cathode", "cross_source", "split", "energy_per_atom",
    "lattice", "frac_coords", "atomic_numbers",
]


def validate_master_columns(columns) -> list[str]:
    """Return the list of missing required master columns (empty == valid)."""
    cols = set(columns)
    return [c for c in MASTER_REQUIRED if c not in cols]
