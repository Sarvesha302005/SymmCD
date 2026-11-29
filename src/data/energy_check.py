"""Stage 2 (energy_check): resolve the open checks of CLAUDE.md §11 before labels are built.

Outputs
  reports/energy_check.md   human-readable findings
  reports/energy_check.json machine-readable decisions consumed downstream:
      use_source_token   : bool   (True if mean |dft_hull - Stability discharge| >= threshold)
      mlip_choice        : str    (MLIP whose Hull-All hull column has lowest MAE vs dft_hull)
      energy_field       : str    (energy field used for voltage mining)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.ingest import load_egnome_table
from src.data.lemat import load_hull_table, normalize_formula, raw_to_structure, scan_bulk
from src.utils.logging import get_logger

log = get_logger("energy_check")


def mlip_hull_errors(hull: pd.DataFrame, mlip_cols: list[str], max_hull: float) -> dict[str, dict]:
    """MAE / RMSE of each MLIP hull column vs dft_hull on rows with dft_hull <= max_hull."""
    out = {}
    base = hull[hull["dft_hull"].notna() & (hull["dft_hull"] <= max_hull)]
    for c in mlip_cols:
        if c not in base.columns:
            continue
        sub = base[base[c].notna()]
        if len(sub) == 0:
            continue
        err = sub[c].to_numpy() - sub["dft_hull"].to_numpy()
        out[c.removesuffix("_hull")] = {"n": int(len(sub)), "mae": float(np.mean(np.abs(err))),
                                        "rmse": float(np.sqrt(np.mean(err ** 2))), "bias": float(np.mean(err))}
    return out


def pick_mlip(errors: dict[str, dict], metric: str = "mae") -> str | None:
    if not errors:
        return None
    return min(errors, key=lambda k: errors[k][metric])


def run(cfg, paths, rep) -> None:
    ec = cfg.data.energy_check
    lc = cfg.data.lemat
    mlip_cols = list(lc.mlip_hull_columns)
    hull = load_hull_table(paths.lemat_hull_dir, ["dft_hull", "true_energy", "nsites", *mlip_cols])
    rep.count("hull_rows", len(hull))

    # ---------------------------------------------------------------- bulk scalar scan
    bulk_cols = ["immutable_id", "chemical_formula_reduced", "functional", "cross_compatibility", "energy", "nsites"]
    chunks = []
    for df in scan_bulk(paths.lemat_bulk_dir, bulk_cols):
        chunks.append(df)
    bulk = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=bulk_cols)
    rep.count("bulk_rows", len(bulk))
    bulk = bulk.merge(hull, left_on="immutable_id", right_index=True, how="left", suffixes=("", "_hull"))
    rep.count("bulk_rows_with_hull", int(bulk["dft_hull"].notna().sum()))

    findings: dict = {}
    findings["functional_counts"] = bulk["functional"].astype(str).value_counts().head(20).to_dict() if "functional" in bulk else {}
    findings["cross_compatibility_counts"] = (bulk["cross_compatibility"].astype(str).value_counts().to_dict()
                                              if "cross_compatibility" in bulk else {})

    # ---------------------------------------------------------------- units
    h = bulk["dft_hull"].dropna()
    findings["dft_hull"] = {"min": float(h.min()) if len(h) else None, "median": float(h.median()) if len(h) else None,
                            "p99": float(h.quantile(0.99)) if len(h) else None,
                            "frac_negative": float((h < -1e-6).mean()) if len(h) else None}
    epa = (bulk["energy"] / bulk["nsites"]).dropna()
    tpa = (bulk["true_energy"] / bulk["nsites"]).dropna()
    findings["energy_per_atom_if_per_cell"] = {"median": float(epa.median()) if len(epa) else None}
    findings["true_energy_per_atom_if_per_cell"] = {"median": float(tpa.median()) if len(tpa) else None}
    both = bulk[bulk["energy"].notna() & bulk["true_energy"].notna()]
    diff = ((both["true_energy"] - both["energy"]) / both["nsites"]).to_numpy()
    findings["true_minus_energy_per_atom"] = {
        "n": int(len(diff)), "mean": float(np.mean(diff)) if len(diff) else None,
        "frac_nonzero": float(np.mean(np.abs(diff) > ec.energy_equal_tol)) if len(diff) else None}
    units_ok = bool(len(epa) and ec.plausible_epa[0] <= epa.median() <= ec.plausible_epa[1])
    findings["energy_is_per_cell"] = units_ok

    # ---------------------------------------------------------------- known stable compounds
    bulk["formula_norm"] = [normalize_formula(f) for f in bulk["chemical_formula_reduced"].astype(str)]
    known = {}
    for f in ec.known_stable:
        sub = bulk[bulk["formula_norm"] == f]["dft_hull"].dropna()
        known[f] = None if sub.empty else float(sub.min())
    findings["known_stable_min_hull"] = known
    bad_known = [f for f, v in known.items() if v is not None and v > ec.known_stable_tol]

    # ---------------------------------------------------------------- MLIP choice
    errors = mlip_hull_errors(hull, mlip_cols, ec.mlip_eval_max_hull)
    mlip_choice = pick_mlip(errors, ec.mlip_metric)
    findings["mlip_errors"] = errors

    # ---------------------------------------------------------------- dft_hull vs Stability discharge
    eg = load_egnome_table(paths.egnome_dir, cfg.data.egnome)
    eg["formula_norm"] = [normalize_formula(f) for f in eg["formula"].astype(str)]
    gaps = _overlap_gaps(eg, bulk, paths, ec)
    findings["overlap_n"] = len(gaps)
    mean_gap = float(np.mean(np.abs([g["gap"] for g in gaps]))) if gaps else None
    findings["overlap_mean_abs_gap"] = mean_gap
    use_token = True if mean_gap is None and ec.source_token_if_no_overlap else bool(
        mean_gap is not None and mean_gap >= ec.merge_gap_threshold)

    decisions = {
        "use_source_token": use_token,
        "mlip_choice": mlip_choice or ec.mlip_fallback,
        "energy_field": ec.energy_field,
        "overlap_mean_abs_gap": mean_gap,
        "energy_is_per_cell": units_ok,
        "known_stable_above_tol": bad_known,
    }
    paths.energy_check_json.write_text(json.dumps({"decisions": decisions, "findings": findings}, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(gaps).to_csv(paths.reports / "energy_check_overlaps.csv", index=False)
    _write_md(paths.reports / "energy_check.md", decisions, findings, ec)
    for k, v in decisions.items():
        rep.note(f"decision {k} = {v}")


def _overlap_gaps(eg: pd.DataFrame, bulk: pd.DataFrame, paths, ec) -> list[dict]:
    """StructureMatcher overlaps between Energy-GNoME and LeMat (capped), with hull gaps."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    from src.data.io import iter_batches

    cand = bulk[bulk["formula_norm"].isin(set(eg["formula_norm"])) & bulk["dft_hull"].notna()]
    cand = cand.sort_values("dft_hull").groupby("formula_norm").head(ec.overlap_max_per_formula)
    if len(cand) == 0:
        return []
    want = set(cand["immutable_id"])
    rows = {}
    cols = ["immutable_id", "lattice_vectors", "cartesian_site_positions", "species_at_sites"]
    for b in iter_batches(paths.lemat_bulk_dir, cols):
        for r in b.to_pylist():
            if r["immutable_id"] in want:
                rows[r["immutable_id"]] = r
    sm = StructureMatcher(ltol=ec.matcher.ltol, stol=ec.matcher.stol, angle_tol=ec.matcher.angle_tol)
    hull_by_id = dict(zip(cand["immutable_id"], cand["dft_hull"]))
    by_formula = cand.groupby("formula_norm")["immutable_id"].apply(list).to_dict()
    gaps = []
    for r in eg.head(ec.overlap_max_egnome).to_dict("records"):
        ids = by_formula.get(r["formula_norm"], [])
        if not ids:
            continue
        try:
            s_eg = Structure.from_file(r["cif_path"])
        except Exception:
            continue
        for i in ids:
            if i not in rows:
                continue
            try:
                if sm.fit(s_eg, raw_to_structure(rows[i])):
                    gaps.append({"egnome_id": r["material_id"], "lemat_id": i, "formula": r["formula_norm"],
                                 "dft_hull": hull_by_id[i], "stability_discharge": r["stability_discharge"],
                                 "gap": hull_by_id[i] - r["stability_discharge"]})
                    break
            except Exception:
                continue
    return gaps


def _write_md(path, dec, f, ec) -> None:
    L = ["# Energy check", "",
         "Resolves the open checks of CLAUDE.md §11. Assumed units: hull eV/atom, energies eV/cell.", "",
         "## Decisions", "", "| key | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in dec.items()]
    L += ["", "## Functional / compatibility", "", f"- functional: {f['functional_counts']}",
          f"- cross_compatibility: {f['cross_compatibility_counts']}", "",
          "## Units", "", f"- dft_hull: {f['dft_hull']}",
          f"- energy/nsites median: {f['energy_per_atom_if_per_cell']} (plausible range {list(ec.plausible_epa)})",
          f"- true_energy/nsites median: {f['true_energy_per_atom_if_per_cell']}",
          f"- (true_energy - energy)/nsites: {f['true_minus_energy_per_atom']}  "
          "(non-zero => corrections (e.g. MP2020) are applied in true_energy)", "",
          "## Known stable compounds (min dft_hull, expect ~0)", "", "| formula | min dft_hull |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in f["known_stable_min_hull"].items()]
    L += ["", "## MLIP hull error vs dft_hull (Hull-All columns)", "", "| mlip | n | MAE | RMSE | bias |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['mae']:.4f} | {v['rmse']:.4f} | {v['bias']:+.4f} |" for k, v in f["mlip_errors"].items()]
    L += ["", "## dft_hull vs Energy-GNoME Stability discharge (overlaps)", "",
          f"- overlaps found: {f['overlap_n']}", f"- mean |gap|: {f['overlap_mean_abs_gap']}",
          f"- rule: merge if mean gap < {ec.merge_gap_threshold} eV/atom, else add a source token", ""]
    path.write_text("\n".join(L), encoding="utf-8")
