"""Stage 8 (counts): reports/counts.md — must exist before any training."""
from __future__ import annotations

import pandas as pd

from src.data.io import read_columns


def summarize(df: pd.DataFrame, max_nsites_a: int) -> dict:
    cat = df[df["is_cathode"]]
    per_ion = []
    for ion, g in cat.groupby("working_ion"):
        per_ion.append({
            "ion": ion, "rows": len(g),
            "lemat_dft": int((g["label_source"] == "lemat_dft").sum()),
            "egnome_ml": int((g["label_source"] == "egnome_ml").sum()),
            "v_min": g["voltage"].min(), "v_median": g["voltage"].median(), "v_max": g["voltage"].max(),
            "q_median": g["capacity"].median(),
            "train": int((g["split"] == "train").sum()), "val": int((g["split"] == "val").sum()),
            "heldout": int((g["split"] == "heldout").sum()),
        })
    return {
        "rows": len(df),
        "by_source": df["source"].value_counts().to_dict(),
        "by_split": df["split"].value_counts().to_dict(),
        "regime_a_rows": int((df["nsites"] <= max_nsites_a).sum()),
        "regime_b_rows": int(len(cat)),
        "per_ion": per_ion,
    }


def run(cfg, paths, rep) -> None:
    cols = ["source", "split", "is_cathode", "working_ion", "label_source", "voltage", "capacity", "nsites", "weight"]
    df = read_columns(paths.master, cols)
    s = summarize(df, int(cfg.train.a.max_nsites))
    L = ["# Counts", "", f"Total rows: **{s['rows']}**", "",
         f"- by source: {s['by_source']}", f"- by split: {s['by_split']}",
         f"- Regime A rows (nsites <= {cfg.train.a.max_nsites}): {s['regime_a_rows']}",
         f"- Regime B rows (is_cathode): {s['regime_b_rows']}", "",
         "## Cathode rows per working ion", "",
         "| ion | rows | DFT (lemat) | ML (egnome) | V min | V median | V max | Q median (mAh/g) | train | val | heldout |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["per_ion"]:
        L.append(f"| {r['ion']} | {r['rows']} | {r['lemat_dft']} | {r['egnome_ml']} | {r['v_min']:.2f} | "
                 f"{r['v_median']:.2f} | {r['v_max']:.2f} | {r['q_median']:.1f} | {r['train']} | {r['val']} | {r['heldout']} |")
    if cfg.data.counts.voltage_histogram and len(df[df.is_cathode]):
        cat = df[df.is_cathode]
        bins = pd.cut(cat["voltage"], bins=list(cfg.data.counts.voltage_bins))
        tab = pd.crosstab(cat["working_ion"], bins)
        try:
            txt = tab.to_markdown()
        except ImportError:  # tabulate not installed
            txt = "```\n" + tab.to_string() + "\n```"
        L += ["", "## Voltage histogram (cathode rows)", "", txt]
    (paths.reports / "counts.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    rep.count("rows", s["rows"])
    rep.count("regime_a_rows", s["regime_a_rows"])
    rep.count("regime_b_rows", s["regime_b_rows"])
    rep.data["per_ion"] = s["per_ion"]
