"""LeMat raw-record helpers shared by energy_check / clean."""
from __future__ import annotations

import numpy as np

from src.data.io import iter_batches, read_columns


def raw_to_structure(rec: dict):
    """LeMat OPTIMADE record -> pymatgen Structure (cartesian positions in Å)."""
    from pymatgen.core import Lattice, Structure

    lat = np.asarray([list(v) for v in rec["lattice_vectors"]], dtype=float)
    pos = np.asarray([list(v) for v in rec["cartesian_site_positions"]], dtype=float)
    return Structure(Lattice(lat), list(rec["species_at_sites"]), pos, coords_are_cartesian=True)


def normalize_formula(f: str) -> str:
    from pymatgen.core import Composition

    try:
        return Composition(f).reduced_formula
    except Exception:
        return f


def load_hull_table(hull_dir, columns: list[str]):
    """Hull-All scalar columns indexed by immutable_id."""
    df = read_columns(hull_dir, ["immutable_id", *columns])
    return df.drop_duplicates("immutable_id").set_index("immutable_id")


def scan_bulk(bulk_dir, columns: list[str], batch_size: int = 100_000):
    """Yield pandas chunks of selected (scalar) LeMat-Bulk columns."""
    for b in iter_batches(bulk_dir, columns, batch_size):
        yield b.to_pandas()
