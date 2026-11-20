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


def _block(g: pd.DataFrame, tol: float) -> dict:
    return {
        "n_requests": int(len(g)),
        "voltage_mae": voltage_mae(g["achieved_voltage"], g["target_voltage"]),
        "hit_rate": hit_rate(g["achieved_voltage"], g["target_voltage"], tol),
        "answered": rate(np.isfinite(g["achieved_voltage"].astype(float))),
        "validity": float(g["validity"].mean()) if len(g) else float("nan"),
        "sun_rate": float(g["sun_rate"].mean()) if len(g) else float("nan"),
        "pass_all_rate": float(g["pass_all_rate"].mean()) if len(g) else float("nan"),
    }


def conditioning_beats_baseline(summary: dict, cond: str, base: str, ion: str | None = None) -> bool | None:
    try:
        a = summary[cond]["per_ion"][ion] if ion else summary[cond]["overall"]
        b = summary[base]["per_ion"][ion] if ion else summary[base]["overall"]
    except KeyError:
        return None
    if not (np.isfinite(a["voltage_mae"]) and np.isfinite(b["voltage_mae"])):
        return None
    return bool(a["voltage_mae"] < b["voltage_mae"])
