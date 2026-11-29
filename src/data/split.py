"""Stage 7 (split): deterministic split by chemical system (no system shared across splits).

The split key defaults to the *framework* chemical system (working ions removed), so a
lithiated cathode and its delithiated host always land in the same split.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa

from src.data.io import read_table, write_table


def _unit_hash(key: str, seed: int) -> float:
    h = hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:15], 16) / float(16 ** 15)


def assign_splits(keys, heldout_frac: float, val_frac: float, seed: int) -> np.ndarray:
    """Map each split key to train / val / heldout by a seeded hash (pure, deterministic)."""
    uniq = {k: _unit_hash(str(k), seed) for k in set(keys)}
    out = []
    for k in keys:
        u = uniq[k]
        out.append("heldout" if u < heldout_frac else ("val" if u < heldout_frac + val_frac else "train"))
    return np.array(out, dtype=object)


def run(cfg, paths, rep) -> None:
    sc = cfg.data.split
    table = read_table(paths.master)
    keys = table.column(sc.key).to_pylist()
    splits = assign_splits(keys, sc.heldout_frac, sc.val_frac, int(cfg.seed))
    idx = table.schema.get_field_index("split")
    table = table.set_column(idx, "split", pa.array(splits.tolist(), type=pa.string()))
    write_table(table, paths.master)

    df = pd.DataFrame({"key": keys, "split": splits,
                       "is_cathode": table.column("is_cathode").to_pylist(),
                       "ion": table.column("working_ion").to_pylist()})
    shared = df.groupby("key")["split"].nunique().gt(1).sum()
    summary = {
        "key": sc.key,
        "rows": df["split"].value_counts().to_dict(),
        "systems": df.groupby("split")["key"].nunique().to_dict(),
        "cathode_rows": df[df.is_cathode].groupby("split").size().to_dict(),
        "cathode_rows_by_ion": {f"{i}|{s}": int(n) for (i, s), n in df[df.is_cathode].groupby(["ion", "split"]).size().items()},
        "systems_shared_across_splits": int(shared),
    }
    (paths.reports / "split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for s, n in summary["rows"].items():
        rep.count(f"rows_{s}", n)
    rep.count("systems_shared_across_splits", shared)
    if shared:
        raise RuntimeError("split leakage: a chemical system appears in more than one split")
