"""Stage 6 (label): fill cathode columns + per-row weights -> data/processed/master.parquet (§3).

Label provenance is explicit: ``source`` says where the structure / e_hull come from,
``label_source`` says where the electrochemical labels (voltage, capacity, ...) come from.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa

from src.data.io import read_columns, read_table, write_table
from src.data.schema import SOURCE_EGNOME, SOURCE_LEMAT, validate_master_columns
from src.model.symmcd.symmetry import crystal_system
from src.utils.chem import framework_chemsys
from src.utils.logging import get_logger

log = get_logger("label")
STRUCT_COLS = ["lattice", "frac_coords", "atomic_numbers"]


def egnome_weight(confidence, voltage_std, wcfg, ref_std: float | None = None) -> np.ndarray:
    """w = w_ml * (confidence normalized to [0,1]) / (1 + alpha * std / ref_std), clipped."""
    conf = np.asarray(confidence, dtype=float)
    std = np.nan_to_num(np.asarray(voltage_std, dtype=float), nan=0.0)
    ref = ref_std if ref_std and ref_std > 0 else (np.median(std[std > 0]) if np.any(std > 0) else 1.0)
    lo, hi = wcfg.confidence_range
    cnorm = np.clip((conf - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    w = wcfg.egnome_base * cnorm / (1.0 + wcfg.spread_alpha * std / ref)
    return np.clip(w, wcfg.min_weight, wcfg.egnome_base)


def lemat_cathode_weight(cross_source, wcfg) -> np.ndarray:
    cs = np.asarray(cross_source, dtype=bool)
    return np.where(cs, wcfg.lemat_dft * wcfg.cross_source_factor, wcfg.lemat_dft)


def build_master(df: pd.DataFrame, pairs: pd.DataFrame, cfg) -> pd.DataFrame:
    """Pure scalar labelling (no structures). Unit-tested."""
    lc = cfg.data.label
    wcfg = lc.weights
    ions = list(cfg.data.ions)
    out = df.copy()
    n = len(out)
    out["working_ion"] = None
    for c in ["voltage", "capacity", "e_hull_charged", "delta_vol", "voltage_std", "confidence"]:
        out[c] = np.nan
    out["e_hull"] = out["dft_hull"]
    out["label_source"] = None
    out["is_cathode"] = False
    out["cross_source"] = False
    out["weight"] = float(wcfg.lemat_dft)

    # ---------------------------------------------------------------- LeMat mined pairs
    best = pairs[pairs["best_for_discharged"]] if len(pairs) else pairs
    if len(best):
        # one row per structure: if several ions, keep the first in cfg.data.ions order
        order = {ion: i for i, ion in enumerate(ions)}
        best = best.assign(_o=best["working_ion"].map(order)).sort_values("_o").drop_duplicates("discharged_id")
        b = best.set_index("discharged_id")
        m = out["id"].isin(b.index)
        ids = out.loc[m, "id"]
        out.loc[m, "working_ion"] = b.loc[ids, "working_ion"].to_numpy()
        out.loc[m, "voltage"] = b.loc[ids, "voltage"].to_numpy()
        out.loc[m, "capacity"] = b.loc[ids, "capacity"].to_numpy()
        out.loc[m, "e_hull_charged"] = b.loc[ids, "e_hull_charged"].to_numpy()
        out.loc[m, "delta_vol"] = b.loc[ids, "delta_vol"].to_numpy()
        out.loc[m, "cross_source"] = b.loc[ids, "cross_source"].to_numpy().astype(bool)
        out.loc[m, "label_source"] = SOURCE_LEMAT
        out.loc[m, "is_cathode"] = True
        out.loc[m, "weight"] = lemat_cathode_weight(out.loc[m, "cross_source"], wcfg)

    # ---------------------------------------------------------------- Energy-GNoME rows (+ overlap fill)
    is_eg = out["source"] == SOURCE_EGNOME
    has_eg = out["eg_working_ion"].notna()
    fill = is_eg | (has_eg & ~out["is_cathode"] & bool(lc.overlap_fill_from_egnome))
    out.loc[fill, "working_ion"] = out.loc[fill, "eg_working_ion"]
    out.loc[fill, "voltage"] = out.loc[fill, "eg_voltage"].astype(float)
    out.loc[fill, "voltage_std"] = out.loc[fill, "eg_voltage_std"].astype(float)
    out.loc[fill, "capacity"] = out.loc[fill, "eg_capacity"].astype(float)
    out.loc[fill, "e_hull_charged"] = out.loc[fill, "eg_stability_charge"].astype(float)
    out.loc[fill, "delta_vol"] = out.loc[fill, "eg_volume_expansion"].astype(float)
    out.loc[fill, "confidence"] = out.loc[fill, "eg_confidence"].astype(float)
    out.loc[fill, "label_source"] = SOURCE_EGNOME
    out.loc[fill, "is_cathode"] = True
    out.loc[is_eg, "e_hull"] = out.loc[is_eg, "eg_stability_discharge"].astype(float)
    if fill.any():
        out.loc[fill, "weight"] = egnome_weight(out.loc[fill, "confidence"], out.loc[fill, "voltage_std"], wcfg)

    # ---------------------------------------------------------------- bookkeeping
    out["framework_chemsys"] = [framework_chemsys(e, ions) for e in out["elements"]]
    cs_eg = out["eg_crystal_system"] if "eg_crystal_system" in out else pd.Series([None] * n)
    out["crystal_system"] = [c if isinstance(c, str) and c else crystal_system(int(sg))
                             for c, sg in zip(cs_eg, out["spacegroup"])]
    out["split"] = "unassigned"
    out["working_ion"] = out["working_ion"].astype(object)
    return out


def run(cfg, paths, rep) -> None:
    table = read_table(paths.merged)
    df = table.drop_columns(STRUCT_COLS).to_pandas()
    pairs = read_columns(paths.pairs)
    dec = json.loads(paths.energy_check_json.read_text())["decisions"]
    master = build_master(df, pairs, cfg)
    master["use_source_token"] = bool(dec["use_source_token"])
    missing = validate_master_columns(list(master.columns) + STRUCT_COLS)
    if missing:
        raise RuntimeError(f"master schema missing columns: {missing}")

    keep_cols = [c for c in master.columns if c not in STRUCT_COLS]
    t = pa.Table.from_pandas(master[keep_cols], preserve_index=False)
    for c in STRUCT_COLS:
        t = t.append_column(c, table.column(c))
    write_table(t, paths.master)
    rep.count("master_rows", len(master))
    rep.count("cathode_rows", int(master["is_cathode"].sum()))
    rep.count("cathode_rows_lemat_dft", int((master["label_source"] == SOURCE_LEMAT).sum()))
    rep.count("cathode_rows_egnome_ml", int((master["label_source"] == SOURCE_EGNOME).sum()))
    rep.note(f"use_source_token={dec['use_source_token']} (from energy_check)")
