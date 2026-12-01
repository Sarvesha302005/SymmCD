"""Acceptance and ranking (§7 steps 5-8). Pure functions, unit-tested."""
from __future__ import annotations

import math

ACCEPT_FLAGS = ["valid", "unique", "novel", "stable", "charged_stable", "usable"]


def _num(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def _get(scfg, key, default):
    return scfg.get(key, default) if hasattr(scfg, "get") else getattr(scfg, key, default)


def physical_voltage(v, scfg) -> bool:
    lo, hi = _get(scfg, "voltage_range", None) or (-math.inf, math.inf)
    return _num(v) and lo <= v <= hi


def acceptance_flags(c: dict, request: dict, scfg) -> dict:
    """Recompute stable / charged_stable / usable flags from a candidate's measured numbers.

    E_hull far BELOW the hull (``min_e_hull``) is treated as a failed energy, not as "very stable":
    an exploded MLIP relaxation gives an enormous negative energy, which would otherwise pass
    ``e_hull <= max_e_hull`` together with a nonsense voltage (seen: 1e10 V).
    """
    lo = _get(scfg, "min_e_hull", -math.inf)
    stable = _num(c.get("e_hull")) and lo <= c["e_hull"] <= scfg.max_e_hull
    ch = _num(c.get("e_hull_charged")) and lo <= c["e_hull_charged"] <= scfg.max_e_hull_charged
    usable = (_num(c.get("capacity")) and c["capacity"] >= scfg.capacity_factor * request["capacity"]
              and _num(c.get("delta_vol")) and c["delta_vol"] < scfg.max_delta_vol
              and _num(c.get("path_dim")) and c["path_dim"] >= scfg.min_path_dim
              and (c.get("voltage") is None or physical_voltage(c.get("voltage"), scfg)))
    return {"stable": bool(stable), "charged_stable": bool(ch), "usable": bool(usable)}


def passes_all(c: dict) -> bool:
    return all(bool(c.get(f)) for f in ACCEPT_FLAGS)


def rank_candidates(cands: list[dict], target_voltage: float, require_all: bool = True) -> list[dict]:
    """Sort by |V_achieved - V_target|, then by E_hull (ascending)."""
    pool = [c for c in cands if _num(c.get("voltage")) and not c.get("unphysical")
            and (passes_all(c) or not require_all)]
    return sorted(pool, key=lambda c: (abs(c["voltage"] - target_voltage),
                                       c["e_hull"] if _num(c.get("e_hull")) else float("inf")))
