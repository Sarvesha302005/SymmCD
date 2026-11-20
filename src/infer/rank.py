"""Acceptance and ranking (§7 steps 5-8). Pure functions, unit-tested."""
from __future__ import annotations

import math

ACCEPT_FLAGS = ["valid", "unique", "novel", "stable", "charged_stable", "usable"]


def _num(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def acceptance_flags(c: dict, request: dict, scfg) -> dict:
    """Recompute stable / charged_stable / usable flags from a candidate's measured numbers."""
    stable = _num(c.get("e_hull")) and c["e_hull"] <= scfg.max_e_hull
    ch = _num(c.get("e_hull_charged")) and c["e_hull_charged"] <= scfg.max_e_hull_charged
    usable = (_num(c.get("capacity")) and c["capacity"] >= scfg.capacity_factor * request["capacity"]
              and _num(c.get("delta_vol")) and c["delta_vol"] < scfg.max_delta_vol
              and _num(c.get("path_dim")) and c["path_dim"] >= scfg.min_path_dim)
    return {"stable": bool(stable), "charged_stable": bool(ch), "usable": bool(usable)}


def passes_all(c: dict) -> bool:
    return all(bool(c.get(f)) for f in ACCEPT_FLAGS)


def rank_candidates(cands: list[dict], target_voltage: float, require_all: bool = True) -> list[dict]:
    """Sort by |V_achieved - V_target|, then by E_hull (ascending)."""
    pool = [c for c in cands if _num(c.get("voltage")) and (passes_all(c) or not require_all)]
    return sorted(pool, key=lambda c: (abs(c["voltage"] - target_voltage),
                                       c["e_hull"] if _num(c.get("e_hull")) else float("inf")))
