"""Stage 4 (merge): stack both sources, deduplicate -> data/interim/merged.parquet.

* Within LeMat: one row per ``entalpic_fingerprint`` (lowest dft_hull kept); optionally
  restrict to a LeMat-BulkUnique id list.
* Within Energy-GNoME: one row per (material id, working ion).
* Across sources: StructureMatcher on same reduced formula. Overlaps keep ONE row with
  the LeMat DFT values; the Energy-GNoME values are attached as ``eg_*`` columns (tagged)
  and logged to reports/overlaps.csv for error analysis.
"""
from __future__ import annotations

from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from src.data.io import read_table, write_table
from src.data.schema import CLEAN_SCHEMA, EG_COLS, SOURCE_EGNOME, SOURCE_LEMAT
from src.utils.chem import structure_from_arrays
from src.utils.logging import get_logger

log = get_logger("merge")
STRUCT_COLS = ["lattice", "frac_coords", "atomic_numbers"]


def dedup_fingerprint(df: pd.DataFrame) -> pd.Series:
    """Boolean keep-mask: lowest-hull row per non-null fingerprint; null fingerprints kept."""
    keep = pd.Series(True, index=df.index)
    has = df["fingerprint"].notna() & (df["fingerprint"].astype(str) != "")
    sub = df[has].sort_values(["dft_hull", "id"])
    dup = sub.duplicated("fingerprint", keep="first")
    keep.loc[dup[dup].index] = False
    return keep


def assemble(df: pd.DataFrame, struct_table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Rebuild an Arrow table from scalar pandas columns + aligned structure list columns."""
    cols = {}
    for f in schema:
        if f.name in STRUCT_COLS:
            cols[f.name] = struct_table.column(f.name)
        elif f.name in df.columns:
            vals = df[f.name].tolist()
            vals = [None if (isinstance(v, float) and np.isnan(v)) else v for v in vals]
            cols[f.name] = pa.array(vals, type=f.type)
        else:
            cols[f.name] = pa.nulls(len(df), type=f.type)
    return pa.table(cols, schema=schema)


def _match_group(job, mcfg):
    """job = (eg_items, lemat_items); items = (row_idx, lattice, frac, numbers). Returns [(eg_idx, lemat_idx)]."""
    from pymatgen.analysis.structure_matcher import StructureMatcher

    sm = StructureMatcher(ltol=mcfg.ltol, stol=mcfg.stol, angle_tol=mcfg.angle_tol)
    eg_items, le_items = job
    le_structs = [(i, structure_from_arrays(l, f, z)) for i, l, f, z in le_items]
    out = []
    for i, l, f, z in eg_items:
        s = structure_from_arrays(l, f, z)
        for j, t in le_structs:
            try:
                if sm.fit(s, t):
                    out.append((i, j))
                    break
            except Exception:
                continue
    return out


def run(cfg, paths, rep) -> None:
    mcfg = cfg.data.merge
    table = read_table(paths.clean)
    df = table.drop_columns(STRUCT_COLS).to_pandas()
    rep.count("clean_rows", len(df))
    is_le = df["source"] == SOURCE_LEMAT
    is_eg = df["source"] == SOURCE_EGNOME
    keep = pd.Series(True, index=df.index)

    # ---------------------------------------------------------------- within LeMat
    if mcfg.unique_ids_path and Path(mcfg.unique_ids_path).exists():
        uniq = set(pd.read_csv(mcfg.unique_ids_path).iloc[:, 0].astype(str))
        before = int((keep & is_le).sum())
        keep &= ~is_le | df["id"].isin(uniq)
        rep.filt("lemat_bulk_unique_ids", before, int((keep & is_le).sum()))
    before = int((keep & is_le).sum())
    fp_keep = dedup_fingerprint(df[keep & is_le])
    keep.loc[fp_keep.index] &= fp_keep
    rep.filt("lemat_fingerprint_dedup", before, int((keep & is_le).sum()))

    # ---------------------------------------------------------------- within Energy-GNoME
    before = int((keep & is_eg).sum())
    dup = df[keep & is_eg].duplicated(["eg_material_id", "eg_working_ion"])
    keep.loc[dup[dup].index] = False
    rep.filt("egnome_id_ion_dedup", before, int((keep & is_eg).sum()))

    # ---------------------------------------------------------------- across sources
    eg_idx = df.index[keep & is_eg]
    eg_formulas = set(df.loc[eg_idx, "formula"])
    le_idx = df.index[keep & is_le & df["formula"].isin(eg_formulas)]
    le_by_f = pd.Series(le_idx, index=df.loc[le_idx, "formula"].values).groupby(level=0).apply(list).to_dict()
    need = np.array(sorted(set(eg_idx) | set(le_idx)), dtype=np.int64)
    st = table.select(STRUCT_COLS).take(pa.array(need)).to_pylist()
    srow = {int(i): (r["lattice"], r["frac_coords"], r["atomic_numbers"]) for i, r in zip(need, st)}
    jobs = []
    for f, grp in df.loc[eg_idx].groupby("formula"):
        if f not in le_by_f:
            continue
        le_list = le_by_f[f][: mcfg.max_candidates_per_formula]
        jobs.append(([(int(i), *srow[int(i)]) for i in grp.index], [(int(j), *srow[int(j)]) for j in le_list]))
    rep.count("cross_source_formula_groups", len(jobs))
    workers = int(cfg.data.num_workers)
    fn = partial(_match_group, mcfg=mcfg.matcher)
    if workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.map(fn, jobs)
    else:
        results = [fn(j) for j in jobs]
    matches = [m for r in results for m in r]

    overlaps = []
    for i_eg, j_le in matches:
        if df.at[j_le, "eg_material_id"] is not None and not pd.isna(df.at[j_le, "eg_material_id"]):
            keep.at[i_eg] = False   # LeMat row already annotated by another Energy-GNoME entry
            continue
        for c in EG_COLS:
            df.at[j_le, c] = df.at[i_eg, c]
        keep.at[i_eg] = False
        overlaps.append({"lemat_id": df.at[j_le, "id"], "egnome_id": df.at[i_eg, "id"], "formula": df.at[j_le, "formula"],
                         "working_ion": df.at[i_eg, "eg_working_ion"], "dft_hull": df.at[j_le, "dft_hull"],
                         "eg_stability_discharge": df.at[i_eg, "eg_stability_discharge"],
                         "eg_voltage": df.at[i_eg, "eg_voltage"], "eg_capacity": df.at[i_eg, "eg_capacity"]})
    rep.count("cross_source_overlaps", len(overlaps))
    pd.DataFrame(overlaps).to_csv(paths.reports / "overlaps.csv", index=False)

    kept = df.index[keep].to_numpy()
    out = assemble(df.loc[kept].reset_index(drop=True), table.select(STRUCT_COLS).take(pa.array(kept)), CLEAN_SCHEMA)
    write_table(out, paths.merged)
    rep.filt("merge_total", len(df), len(kept))
    rep.count("merged_lemat", int((df.loc[kept, "source"] == SOURCE_LEMAT).sum()))
    rep.count("merged_egnome", int((df.loc[kept, "source"] == SOURCE_EGNOME).sum()))
