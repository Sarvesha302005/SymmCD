"""Evaluation metrics (§8). Pure functions over per-request result rows."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def voltage_mae(pred, target) -> float:
    p, t = np.asarray(pred, float), np.asarray(target, float)
    ok = np.isfinite(p) & np.isfinite(t)
    return float(np.mean(np.abs(p[ok] - t[ok]))) if ok.any() else float("nan")


def hit_rate(pred, target, tol: float) -> float:
    """Fraction of requests whose returned voltage is within ``tol`` (misses count as failures)."""
    p, t = np.asarray(pred, float), np.asarray(target, float)
    if len(t) == 0:
        return float("nan")
    hit = np.isfinite(p) & (np.abs(p - t) <= tol)
    return float(hit.mean())


def rate(flags) -> float:
    f = np.asarray(list(flags), dtype=bool)
    return float(f.mean()) if len(f) else float("nan")


def usable_hits(records: list[dict], target_voltage: float, tol: float) -> int:
    """Candidates that pass every acceptance check (incl. capacity >= request) AND land within ``tol`` V."""
    from src.infer.rank import passes_all

    n = 0
    for c in records:
        v = c.get("voltage")
        if passes_all(c) and v is not None and np.isfinite(v) and abs(v - target_voltage) <= tol:
            n += 1
    return n


def sg_entropy(space_groups) -> float:
    """Shannon entropy (nats) of the generated space-group distribution; 0 = every sample the same group."""
    sgs = list(space_groups)
    if not sgs:
        return float("nan")
    _, counts = np.unique(np.asarray(sgs), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def voltage_bin(v: float, width: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "nan"
    lo = math.floor(v / width) * width
    return f"[{lo:.1f},{lo + width:.1f})"


def summarize_requests(df: pd.DataFrame, tol: float, width: float) -> dict:
    """df columns: method, ion, target_voltage, achieved_voltage (top-1), validity, sun_rate, pass_all_rate."""
    out = {}
    for method, g in df.groupby("method"):
        res = {"overall": _block(g, tol), "per_ion": {}, "per_bin": {}}
        for ion, gi in g.groupby("ion"):
            res["per_ion"][ion] = _block(gi, tol)
        bins = g["target_voltage"].map(lambda v: voltage_bin(v, width))
        for b, gb in g.groupby(bins):
            res["per_bin"][b] = _block(gb, tol)
        out[method] = res
    return out


def _mean(g: pd.DataFrame, col: str) -> float:
    if col not in g or not len(g):
        return float("nan")
    v = g[col].astype(float)
    return float(v.mean()) if v.notna().any() else float("nan")


def _median_err(pred, target) -> float:
    p, t = np.asarray(pred, float), np.asarray(target, float)
    ok = np.isfinite(p) & np.isfinite(t)
    return float(np.median(np.abs(p[ok] - t[ok]))) if ok.any() else float("nan")


def _block(g: pd.DataFrame, tol: float) -> dict:
    return {
        "n_requests": int(len(g)),
        "usable_hits_per_1000": _mean(g, "usable_hits_per_1000"),
        "hit_rate": hit_rate(g["achieved_voltage"], g["target_voltage"], tol),
        "answered": rate(np.isfinite(g["achieved_voltage"].astype(float))),
        "voltage_mae": voltage_mae(g["achieved_voltage"], g["target_voltage"]),
        "voltage_median_err": _median_err(g["achieved_voltage"], g["target_voltage"]),
        "v_err_relaxed": _mean(g, "v_err_relaxed"),
        "validity": _mean(g, "validity"),
        "sun_rate": _mean(g, "sun_rate"),
        "pass_all_rate": _mean(g, "pass_all_rate"),
        "ion_presence": _mean(g, "ion_presence"),
        "sg_entropy": _mean(g, "sg_entropy"),
    }


def conditioning_beats_baseline(summary: dict, cond: str, base: str, ion: str | None = None) -> dict | None:
    """Does conditioning beat the baseline with the SAME sampling and screening budget?

    Primary: more usable candidates within ±tol per 1,000 generated, AND a request hit rate (misses
    count as failures) at least as high. Voltage MAE only covers answered requests, so it is
    reported but cannot decide the verdict: a method could win on MAE by answering fewer requests.
    """
    try:
        a = summary[cond]["per_ion"][ion] if ion else summary[cond]["overall"]
        b = summary[base]["per_ion"][ion] if ion else summary[base]["overall"]
    except KeyError:
        return None
    if not (np.isfinite(a["usable_hits_per_1000"]) and np.isfinite(b["usable_hits_per_1000"])):
        return None
    more_hits = bool(a["usable_hits_per_1000"] > b["usable_hits_per_1000"])
    hit_ok = bool(a["hit_rate"] >= b["hit_rate"]) if np.isfinite(a["hit_rate"]) and np.isfinite(b["hit_rate"]) else False
    mae_better = (bool(a["voltage_mae"] < b["voltage_mae"])
                  if np.isfinite(a["voltage_mae"]) and np.isfinite(b["voltage_mae"]) else None)
    return {"beats": more_hits and hit_ok, "more_usable_hits": more_hits, "hit_rate_not_worse": hit_ok,
            "lower_voltage_mae_secondary": mae_better}


# --------------------------------------------------------------------------- robust / paired statistics
def relaxed_voltage_stats(records: list[dict], target_voltage: float, scfg=None) -> dict:
    """Voltage error over EVERY candidate with a computed, physical voltage (not only full passes).

    With ~0.2% of samples passing every check, the top-1 voltage exists for few requests; this keeps
    measuring whether the request steers the voltage. ``n_unphysical`` counts exploded relaxations and
    voltages outside ``voltage_range`` (rejected by screening).
    """
    from src.infer.rank import physical_voltage

    errs, n_bad = [], 0
    for c in records:
        if c.get("unphysical"):
            n_bad += 1
            continue
        v = c.get("voltage")
        if v is None or not np.isfinite(v):
            continue
        if scfg is not None and not physical_voltage(v, scfg):
            n_bad += 1
            continue
        errs.append(abs(v - target_voltage))
    return {"v_err_relaxed": float(np.mean(errs)) if errs else float("nan"),
            "v_err_relaxed_median": float(np.median(errs)) if errs else float("nan"),
            "n_with_voltage": len(errs), "n_unphysical": n_bad}


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact sign test (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def paired_comparison(df: pd.DataFrame, cond: str, base: str, ion: str | None = None) -> dict | None:
    """Compare two methods on the SAME requests (matched by ion, target voltage, target capacity)."""
    if df is None or not len(df):
        return None
    d = df if ion is None else df[df["ion"] == ion]
    key = ["ion", "target_voltage", "target_capacity"]
    a = d[d["method"] == cond].drop_duplicates(key).set_index(key)
    b = d[d["method"] == base].drop_duplicates(key).set_index(key)
    idx = a.index.intersection(b.index)
    if not len(idx):
        return None
    a, b = a.loc[idx], b.loc[idx]
    ha, hb = a["usable_hits_per_1000"].astype(float), b["usable_hits_per_1000"].astype(float)
    wins, losses = int((ha > hb).sum()), int((ha < hb).sum())
    diff = (ha - hb).to_numpy()

    def col(x, c):
        return float(x[c].astype(float).mean()) if c in x and x[c].notna().any() else float("nan")

    def tgt(x):
        return x.index.get_level_values("target_voltage")

    return {"n_pairs": int(len(idx)), "wins": wins, "losses": losses, "ties": int(len(idx) - wins - losses),
            "sign_test_p": sign_test_p(wins, losses),
            "hit_diff_mean": float(np.mean(diff)), "hit_diff_ci": list(bootstrap_ci(diff)),
            "v_err_relaxed_cond": col(a, "v_err_relaxed"), "v_err_relaxed_base": col(b, "v_err_relaxed"),
            "corr_cond": _corr(tgt(a), a["achieved_voltage"]), "corr_base": _corr(tgt(b), b["achieved_voltage"]),
            "unphysical_cond": int(a["n_unphysical"].sum()) if "n_unphysical" in a else 0,
            "unphysical_base": int(b["n_unphysical"].sum()) if "n_unphysical" in b else 0}
