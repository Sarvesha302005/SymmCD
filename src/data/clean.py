"""Stage 3 (clean): filter + symmetry-standardize both sources -> data/interim/clean.parquet.

Per-structure rules (cfg.data.clean):
  * 3D only (nperiodic_dimensions == 3)
  * no noble gases, no f-block elements (configurable)
  * all sites >= min_dist Å apart
  * hull outliers removed (dft_hull outside [min_e_hull, max_e_hull])
  * nsites <= max_nsites (raw cell)
  * spglib (symprec) -> primitive standard cell -> Niggli reduction
Energy-GNoME extra rules: cathode type allowed, Stability charge <= max, confidence >= quantile.
"""
from __future__ import annotations

from collections import Counter
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd

from src.data.ingest import load_egnome_table
from src.data.io import ShardWriter, iter_batches
from src.data.lemat import load_hull_table, raw_to_structure
from src.data.schema import CLEAN_SCHEMA, MLIP_HULL_COLS, SOURCE_EGNOME, SOURCE_LEMAT
from src.utils.chem import chemsys, has_forbidden_elements, min_interatomic_distance, structure_to_arrays, u_setting
from src.utils.logging import get_logger

log = get_logger("clean")


# --------------------------------------------------------------------------- pure structure step
def standardize(s, symprec: float):
    """spglib primitive standard cell -> Niggli reduced. Returns (structure, spacegroup) or (None, None)."""
    import spglib
    from pymatgen.core import Lattice, Structure

    cell = (s.lattice.matrix, s.frac_coords, s.atomic_numbers)
    try:
        prim = spglib.standardize_cell(cell, to_primitive=True, no_idealize=False, symprec=symprec)
        if prim is None:
            return None, None
        ds = spglib.get_symmetry_dataset(prim, symprec=symprec)
        ps = Structure(Lattice(prim[0]), [int(z) for z in prim[2]], prim[1])
        ps = ps.get_reduced_structure("niggli")
        return ps, int(ds.number) if ds is not None else 1
    except Exception:
        return None, None


def check_structure(s, ccfg) -> str | None:
    """Return a rejection reason or None if the structure passes the structural filters."""
    els = [e.symbol for e in s.composition.elements]
    if has_forbidden_elements(els, ccfg.drop_noble_gases, ccfg.drop_f_block, ccfg.extra_forbidden_elements):
        return "forbidden_elements"
    if len(s) > ccfg.max_nsites:
        return "too_many_sites"
    if min_interatomic_distance(s) < ccfg.min_dist:
        return "sites_too_close"
    return None


def _base_record(s, sg, rid, source) -> dict:
    els = sorted({e.symbol for e in s.composition.elements})
    return {
        "id": rid, "source": source, "formula": s.composition.reduced_formula, "elements": els,
        "chemsys": chemsys(els), "nsites": len(s), "spacegroup": sg,
        "volume_per_atom": float(s.volume / len(s)), "u_setting": u_setting(els),
        **structure_to_arrays(s),
    }


# --------------------------------------------------------------------------- LeMat
def clean_lemat_record(rec: dict, ccfg) -> tuple[dict | None, str]:
    if ccfg.allowed_functionals and str(rec.get("functional", "")).lower() not in [f.lower() for f in ccfg.allowed_functionals]:
        return None, "functional"
    if rec.get("nperiodic_dimensions") is not None and int(rec["nperiodic_dimensions"]) != 3:
        return None, "not_3d"
    hull = rec.get("dft_hull")
    if hull is None or (isinstance(hull, float) and np.isnan(hull)):
        return None, "no_hull"
    if not (ccfg.min_e_hull <= hull <= ccfg.max_e_hull):
        return None, "hull_outlier"
    try:
        s = raw_to_structure(rec)
    except Exception:
        return None, "parse_error"
    reason = check_structure(s, ccfg)
    if reason:
        return None, reason
    ps, sg = standardize(s, ccfg.symprec)
    if ps is None:
        return None, "spglib_failed"
    n_raw = len(s)
    out = _base_record(ps, sg, rec["immutable_id"], SOURCE_LEMAT)
    e = rec.get("energy")
    te = rec.get("true_energy")
    out.update({
        "fingerprint": rec.get("entalpic_fingerprint"),
        "energy_per_atom": float(e) / n_raw if e is not None else None,
        "true_energy_per_atom": float(te) / n_raw if te is not None and not np.isnan(te) else None,
        "dft_hull": float(hull),
    })
    for c in MLIP_HULL_COLS:
        v = rec.get(c)
        out[c] = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    return out, "ok"


def _clean_chunk(records: list[dict], ccfg) -> tuple[list[dict], Counter]:
    out, reasons = [], Counter()
    for r in records:
        rec, why = clean_lemat_record(r, ccfg)
        reasons[why] += 1
        if rec is not None:
            out.append(rec)
    return out, reasons


# --------------------------------------------------------------------------- Energy-GNoME
def filter_egnome_table(df: pd.DataFrame, ecfg) -> tuple[pd.DataFrame, dict[str, tuple[int, int]]]:
    """Row-level (non-structural) Energy-GNoME filters. Pure: unit-tested."""
    log_ = {}
    n = len(df)
    df = df[df["cathode_type"].astype(str).str.lower().isin([c.lower() for c in ecfg.allowed_cathode_types])]
    log_["cathode_type"] = (n, len(df)); n = len(df)
    df = df[df["stability_charge"] <= ecfg.max_stability_charge]
    log_["stability_charge"] = (n, len(df)); n = len(df)
    if ecfg.confidence_quantile_by == "ion":
        thr = df.groupby("working_ion")["confidence"].transform(lambda x: x.quantile(ecfg.drop_confidence_quantile))
    else:
        thr = df["confidence"].quantile(ecfg.drop_confidence_quantile)
    df = df[df["confidence"] >= thr]
    log_["confidence_quantile"] = (n, len(df))
    return df.reset_index(drop=True), log_


def clean_egnome_record(r: dict, ccfg, vol_unit: str) -> tuple[dict | None, str]:
    from pymatgen.core import Structure

    try:
        s = Structure.from_file(r["cif_path"])
    except Exception:
        return None, "cif_missing_or_bad"
    reason = check_structure(s, ccfg)
    if reason:
        return None, reason
    ps, sg = standardize(s, ccfg.symprec)
    if ps is None:
        return None, "spglib_failed"
    out = _base_record(ps, sg, f"egnome-{r['material_id']}-{r['working_ion']}", SOURCE_EGNOME)
    scale = 0.01 if vol_unit == "percent" else 1.0
    out.update({
        "eg_material_id": str(r["material_id"]), "eg_working_ion": str(r["working_ion"]),
        "eg_voltage": r.get("voltage"), "eg_voltage_std": r.get("voltage_std"),
        "eg_capacity": r.get("capacity_grav"),
        "eg_stability_discharge": r.get("stability_discharge"), "eg_stability_discharge_std": r.get("stability_discharge_std"),
        "eg_stability_charge": r.get("stability_charge"), "eg_stability_charge_std": r.get("stability_charge_std"),
        "eg_volume_expansion": None if r.get("max_volume_expansion") is None else r["max_volume_expansion"] * scale,
        "eg_volume_expansion_std": None if r.get("max_volume_expansion_std") is None else r["max_volume_expansion_std"] * scale,
        "eg_confidence": r.get("confidence"), "eg_confidence_std": r.get("confidence_std"),
        "eg_formation_energy": r.get("formation_energy"), "eg_crystal_system": r.get("crystal_system"),
        "eg_cathode_type": r.get("cathode_type"),
    })
    return out, "ok"


def _clean_eg_chunk(records, ccfg, vol_unit):
    out, reasons = [], Counter()
    for r in records:
        rec, why = clean_egnome_record(r, ccfg, vol_unit)
        reasons[why] += 1
        if rec is not None:
            out.append(rec)
    return out, reasons


# --------------------------------------------------------------------------- stage
def _chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def run(cfg, paths, rep) -> None:
    ccfg = cfg.data.clean
    workers = int(cfg.data.num_workers)
    hull_cols = ["dft_hull", "true_energy", *[c for c in cfg.data.lemat.mlip_hull_columns]]
    hull = load_hull_table(paths.lemat_hull_dir, hull_cols)
    rep.count("hull_rows", len(hull))

    writer = ShardWriter(paths.clean, CLEAN_SCHEMA)
    reasons: Counter = Counter()
    cols = list(cfg.data.lemat.bulk_columns)
    n_in = n_hull_matched = 0
    ctx = get_context("spawn")
    pool = ctx.Pool(workers) if workers > 1 else None
    try:
        for batch in iter_batches(paths.lemat_bulk_dir, cols, int(ccfg.batch_size)):
            recs = batch.to_pylist()
            n_in += len(recs)
            ids = [r["immutable_id"] for r in recs]
            hsub = hull.reindex(ids)
            if "dft_hull" in hsub.columns:
                n_hull_matched += int(hsub["dft_hull"].notna().sum())
            hvals = {c: hsub[c].tolist() for c in hull_cols if c in hsub.columns}
            for i, r in enumerate(recs):
                for c, vals in hvals.items():
                    r[c] = None if pd.isna(vals[i]) else float(vals[i])
            fn = partial(_clean_chunk, ccfg=ccfg)
            parts = list(_chunks(recs, int(ccfg.chunk_size)))
            results = pool.map(fn, parts) if pool else map(fn, parts)
            for out, rs in results:
                writer.write(out)
                reasons.update(rs)
            log.info("LeMat: processed %d rows, kept %d", n_in, writer.n)
        n_lemat = writer.n
        # structures joined to Hull-All on immutable_id; unmatched rows are dropped later as "no_hull"
        rep.count("hull_matched", n_hull_matched)
        rep.count("hull_unmatched", n_in - n_hull_matched)
        rep.note(f"Hull-All join: {n_hull_matched}/{n_in} LeMat rows matched "
                 f"({(n_hull_matched / n_in if n_in else 0.0):.2%})")
        rep.filt("lemat_clean_total", n_in, n_lemat)
        for k, v in sorted(reasons.items()):
            rep.count(f"lemat_reason_{k}", v)

        # ---------------------------------------------------------- Energy-GNoME
        eg = load_egnome_table(paths.egnome_dir, cfg.data.egnome)
        eg, flog = filter_egnome_table(eg, cfg.data.egnome)
        for k, (a, b) in flog.items():
            rep.filt(f"egnome_{k}", a, b)
        recs = eg.to_dict("records")
        fn = partial(_clean_eg_chunk, ccfg=ccfg, vol_unit=cfg.data.egnome.volume_expansion_unit)
        parts = list(_chunks(recs, int(ccfg.chunk_size)))
        results = pool.map(fn, parts) if pool else map(fn, parts)
        eg_reasons: Counter = Counter()
        for out, rs in results:
            writer.write(out)
            eg_reasons.update(rs)
        rep.filt("egnome_structural", len(recs), writer.n - n_lemat)
        for k, v in sorted(eg_reasons.items()):
            rep.count(f"egnome_reason_{k}", v)
    finally:
        if pool:
            pool.close()
            pool.join()
        writer.close()
    rep.count("clean_rows_total", writer.n)
