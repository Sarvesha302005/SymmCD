"""Stage 5 (voltage_mining): mine insertion pairs from LeMat DFT data -> data/interim/pairs.parquet.

Protocol (Voltage Mining, Li/Chen/Ceder/Persson):
  1. For every working ion I, remove I and group structures by host framework
     (reduced composition without I).
  2. Within a group, match hosts with pymatgen StructureMatcher (ltol 0.2, stol 0.3)
     after removing I from both ends (topotactic insertion).
  3. Build each pair with ``InsertionElectrode`` and cross-check against
     V = -[E(Ion_x Host) - E(Host) - x E(Ion_metal)] / (z x).
  4. Both ends must share the +U setting; ion-metal reference = lowest-energy elemental
     I phase in the same LeMat subset. Reject |dV| > max_delta_vol; tag cross-database pairs.
"""
from __future__ import annotations

import re
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow as pa

from src.data.io import read_table, records_to_table, write_table
from src.data.schema import PAIRS_SCHEMA, SOURCE_LEMAT
from src.utils.chem import average_voltage, gravimetric_capacity, structure_from_arrays, volume_change
from src.utils.logging import get_logger

log = get_logger("voltage_mining")
STRUCT_COLS = ["lattice", "frac_coords", "atomic_numbers"]


def db_prefix(entry_id: str) -> str:
    m = re.match(r"^[A-Za-z]+", str(entry_id))
    return m.group(0).lower() if m else ""


def framework_info(formula: str, ion: str) -> tuple[str, float, float, float] | None:
    """(framework reduced formula, x ions per framework f.u., atoms per f.u., mass per f.u.) or None."""
    from pymatgen.core import Composition, Element

    comp = Composition(formula)
    rest = Composition({el: amt for el, amt in comp.items() if el.symbol != ion})
    if rest.num_atoms == 0:
        return None
    fw = rest.reduced_composition
    n_fu = rest.num_atoms / fw.num_atoms
    x = comp[Element(ion)] / n_fu
    return fw.reduced_formula, float(x), float(comp.num_atoms / n_fu), float(comp.weight / n_fu)


def ion_metal_reference(df: pd.DataFrame, ion: str, energy_col: str) -> float | None:
    sub = df[(df["formula"] == ion) & df[energy_col].notna()]
    return None if sub.empty else float(sub[energy_col].min())


def _strip_ion(s, ion: str):
    s = s.copy()
    s.remove_species([ion])
    return s


def _pair_group(job, mcfg):
    """Match discharged/charged candidates of one (ion, framework) group."""
    from pymatgen.analysis.structure_matcher import StructureMatcher

    ion, rows = job
    sm = StructureMatcher(ltol=mcfg.matcher.ltol, stol=mcfg.matcher.stol, angle_tol=mcfg.matcher.angle_tol,
                          primitive_cell=True, scale=True, attempt_supercell=True)
    hosts = {}
    for r in rows:
        s = structure_from_arrays(r["lattice"], r["frac_coords"], r["atomic_numbers"])
        hosts[r["id"]] = _strip_ion(s, ion) if r["x"] > 0 else s
    out = []
    by_x = sorted(rows, key=lambda r: r["x"])
    for d in by_x:
        if d["x"] <= 0:
            continue
        for c in by_x:
            if c["x"] >= d["x"] - 1e-6:
                break
            if c["x"] > 0 and not mcfg.allow_partial_hosts:
                continue
            if c["u_setting"] != d["u_setting"]:
                continue
            try:
                if len(hosts[c["id"]]) and sm.fit(hosts[d["id"]], hosts[c["id"]]):
                    out.append((d["id"], c["id"]))
            except Exception:
                continue
    return out


def insertion_electrode_voltage(d: dict, c: dict, ion: str, mu_ion: float) -> float | None:
    """Average voltage from pymatgen InsertionElectrode for the 2-entry pair, or None."""
    from pymatgen.apps.battery.insertion_battery import InsertionElectrode
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry

    try:
        cd, cc = Composition(d["formula"]), Composition(c["formula"])
        ed = ComputedEntry(cd, d["e"] * cd.num_atoms, entry_id=d["id"])
        ecn = ComputedEntry(cc, c["e"] * cc.num_atoms, entry_id=c["id"])
        ion_e = ComputedEntry(Composition(ion), mu_ion, entry_id=f"{ion}-ref")
        el = InsertionElectrode.from_entries([ecn, ed], ion_e)
        return float(el.get_average_voltage())
    except Exception:
        return None


def build_pair(d: dict, c: dict, ion: str, z: int, mu_ion: float, mcfg) -> dict | None:
    """Pure pair computation from per-framework-f.u. quantities. Returns None if rejected."""
    dx = d["x"] - c["x"]
    if dx <= 0:
        return None
    e_d = d["e"] * d["atoms_fu"]
    e_c = c["e"] * c["atoms_fu"]
    v = average_voltage(e_d, e_c, dx, mu_ion, z)
    cap = gravimetric_capacity(dx, z, d["mass_fu"])
    dv = volume_change(d["vpa"] * d["atoms_fu"], c["vpa"] * c["atoms_fu"])
    if dv > mcfg.max_delta_vol or not (mcfg.min_voltage < v < mcfg.max_voltage):
        return None
    oxide = "O" in d["elements"]
    v_ie = insertion_electrode_voltage(d, c, ion, mu_ion) if mcfg.use_insertion_electrode else None
    return {
        "discharged_id": d["id"], "charged_id": c["id"], "working_ion": ion, "framework": d["framework"],
        "x_discharged": d["x"], "x_charged": c["x"],
        "voltage": v_ie if v_ie is not None else v, "voltage_formula": v,
        "capacity": cap, "delta_vol": dv, "e_hull_discharged": d["dft_hull"], "e_hull_charged": c["dft_hull"],
        "cross_source": db_prefix(d["id"]) != db_prefix(c["id"]),
        "needs_inspection": bool(oxide and (v > mcfg.inspect_oxide_above or v < mcfg.inspect_oxide_below)),
        "u_setting": d["u_setting"], "best_for_discharged": False,
    }


def select_best(pairs: pd.DataFrame) -> pd.Series:
    """One pair per discharged structure: lowest charged hull, then largest x range."""
    if pairs.empty:
        return pd.Series(dtype=bool)
    p = pairs.assign(dxr=pairs["x_discharged"] - pairs["x_charged"])
    order = p.sort_values(["discharged_id", "e_hull_charged", "dxr"], ascending=[True, True, False])
    best_idx = order.drop_duplicates("discharged_id").index
    return pairs.index.isin(best_idx)


def run(cfg, paths, rep) -> None:
    mcfg = cfg.data.mining
    ions = dict(cfg.data.ions)
    table = read_table(paths.merged)
    df = table.drop_columns(STRUCT_COLS).to_pandas()
    df = df[df["source"] == SOURCE_LEMAT]
    ecol = {"energy": "energy_per_atom", "true_energy": "true_energy_per_atom"}[mcfg.energy_field]
    df = df[df[ecol].notna()]
    rep.count("lemat_rows_with_energy", len(df))

    all_pairs: list[dict] = []
    for ion, z in ions.items():
        mu = ion_metal_reference(df, ion, ecol)
        if mu is None:
            rep.note(f"{ion}: no elemental reference in LeMat subset -> skipped")
            continue
        rows = []
        for r in df[["id", "formula", "elements", "u_setting", "dft_hull", "volume_per_atom", ecol]].to_dict("records"):
            if r["formula"] == ion:
                continue
            info = framework_info(r["formula"], ion)
            if info is None:
                continue
            fw, x, atoms_fu, mass_fu = info
            hull_max = mcfg.max_hull_discharged if x > 0 else mcfg.max_hull_charged
            if r["dft_hull"] > hull_max:
                continue
            rows.append({"id": r["id"], "formula": r["formula"], "elements": list(r["elements"]), "framework": fw,
                         "x": x, "atoms_fu": atoms_fu, "mass_fu": mass_fu, "e": r[ecol], "vpa": r["volume_per_atom"],
                         "dft_hull": r["dft_hull"], "u_setting": r["u_setting"]})
        gdf = pd.DataFrame(rows)
        if gdf.empty:
            continue
        groups = []
        for fw, g in gdf.groupby("framework"):
            if (g["x"] > 0).sum() == 0 or (g["x"] < g["x"].max()).sum() == 0:
                continue
            g = g.sort_values("dft_hull").head(mcfg.max_group_size)
            groups.append(g)
        rep.count(f"{ion}_framework_groups", len(groups))
        if not groups:
            continue
        idx_needed = pd.Index(np.concatenate([g["id"].to_numpy() for g in groups]))
        id_to_row = pd.Series(np.arange(len(table)), index=table.column("id").to_pandas())
        take = id_to_row.loc[idx_needed].to_numpy()
        st = table.select(["id", *STRUCT_COLS]).take(pa.array(take)).to_pylist()
        sdict = {r["id"]: r for r in st}
        jobs = []
        for g in groups:
            recs = g.to_dict("records")
            for r in recs:
                r.update({k: sdict[r["id"]][k] for k in STRUCT_COLS})
            jobs.append((ion, recs))
        fn = partial(_pair_group, mcfg=mcfg)
        workers = int(cfg.data.num_workers)
        if workers > 1 and len(jobs) > 1:
            with get_context("spawn").Pool(workers) as pool:
                matched = pool.map(fn, jobs)
        else:
            matched = [fn(j) for j in jobs]
        rec_by_id = gdf.set_index("id").to_dict("index")
        n_match = n_kept = 0
        for m in matched:
            for d_id, c_id in m:
                n_match += 1
                d = {"id": d_id, **rec_by_id[d_id]}
                c = {"id": c_id, **rec_by_id[c_id]}
                p = build_pair(d, c, ion, int(z), mu, mcfg)
                if p is not None:
                    if mcfg.use_insertion_electrode and abs(p["voltage"] - p["voltage_formula"]) > mcfg.crosscheck_tol:
                        log.warning("%s/%s: InsertionElectrode %.3f V vs formula %.3f V", d_id, c_id,
                                    p["voltage"], p["voltage_formula"])
                    all_pairs.append(p)
                    n_kept += 1
        rep.filt(f"{ion}_pairs (matched -> kept)", n_match, n_kept)

    pairs = pd.DataFrame(all_pairs, columns=[f.name for f in PAIRS_SCHEMA])
    if not pairs.empty:
        pairs["best_for_discharged"] = select_best(pairs)
    write_table(records_to_table(pairs.to_dict("records"), PAIRS_SCHEMA), paths.pairs)
    rep.count("pairs_total", len(pairs))
    rep.count("pairs_cross_source", int(pairs["cross_source"].sum()) if len(pairs) else 0)
    rep.count("pairs_needs_inspection", int(pairs["needs_inspection"].sum()) if len(pairs) else 0)
    _sanity_report(pairs, df, cfg, paths, rep)


def _sanity_report(pairs: pd.DataFrame, df: pd.DataFrame, cfg, paths, rep) -> None:
    fmap = df.set_index("id")["formula"].to_dict()
    L = ["# Voltage mining", "", f"Pairs: {len(pairs)}", "", "## Sanity checks (GGA+U expectations)", "",
         "| discharged | charged | ion | expected (V) | mined (V) | pass |", "|---|---|---|---|---|---|"]
    n_fail = 0
    for chk in cfg.data.mining.sanity_checks:
        sub = pairs[(pairs["working_ion"] == chk.ion)] if len(pairs) else pairs
        if len(sub):
            sub = sub[[fmap.get(i) == chk.discharged and fmap.get(j) == chk.charged
                       for i, j in zip(sub["discharged_id"], sub["charged_id"])]]
        if len(sub) == 0:
            L.append(f"| {chk.discharged} | {chk.charged} | {chk.ion} | {list(chk.range)} | not found | - |")
            continue
        v = float(sub.sort_values("e_hull_charged")["voltage"].iloc[0])
        ok = chk.range[0] <= v <= chk.range[1]
        n_fail += not ok
        L.append(f"| {chk.discharged} | {chk.charged} | {chk.ion} | {list(chk.range)} | {v:.3f} | {'yes' if ok else 'NO'} |")
    if len(pairs):
        L += ["", "## Per-ion summary", "", "| ion | pairs | V min | V median | V max | cross-source |", "|---|---|---|---|---|---|"]
        for ion, g in pairs.groupby("working_ion"):
            L.append(f"| {ion} | {len(g)} | {g.voltage.min():.2f} | {g.voltage.median():.2f} | {g.voltage.max():.2f} | {int(g.cross_source.sum())} |")
        insp = pairs[pairs["needs_inspection"]]
        if len(insp):
            L += ["", f"## Oxide pairs to inspect (V > {cfg.data.mining.inspect_oxide_above} or < "
                      f"{cfg.data.mining.inspect_oxide_below}): {len(insp)}", ""]
            L += [f"- {r.discharged_id} / {r.charged_id}: {r.voltage:.2f} V" for r in insp.head(50).itertuples()]
    rep.count("sanity_failures", n_fail)
    (paths.reports / "voltage_mining.md").write_text("\n".join(L) + "\n", encoding="utf-8")
