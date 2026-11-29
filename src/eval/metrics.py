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


def _block(g: pd.DataFrame, tol: float) -> dict:
    return {
        "n_requests": int(len(g)),
        "usable_hits_per_1000": _mean(g, "usable_hits_per_1000"),
        "hit_rate": hit_rate(g["achieved_voltage"], g["target_voltage"], tol),
        "answered": rate(np.isfinite(g["achieved_voltage"].astype(float))),
        "voltage_mae": voltage_mae(g["achieved_voltage"], g["target_voltage"]),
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
