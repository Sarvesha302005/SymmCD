"""Tune sampling settings (guidance w, temperature) on VALIDATION requests, never held-out ones.

For each (guidance, temperature) the same requests are generated and screened; the table reports
usable hits, hit rate, validity, voltage error over all relaxed candidates and its correlation with the
target. Results go to a NEW timestamped file, reports/tuning/<time>.{csv,md}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import read_columns
from src.eval.evaluate import select_requests
from src.eval.metrics import _corr, relaxed_voltage_stats, usable_hits
from src.infer.generate import load_generator, run_request
from src.infer.mlip import resolve_mlip_name
from src.infer.screen import Screener
from src.utils.logging import get_logger

log = get_logger("tune")


def _table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:            # tabulate not installed
        return "\n".join(["```", df.to_string(index=False), "```"])


def run(cfg, paths) -> pd.DataFrame:
    tcfg = cfg.eval.tune
    df = read_columns(paths.master, ["id", "split", "is_cathode", "working_ion", "voltage", "capacity",
                                     "crystal_system"])
    ecfg = OmegaConf.merge(cfg.eval, {"max_requests_per_ion": int(tcfg.max_requests_per_ion)})
    reqs, split = select_requests(df, ecfg, int(cfg.seed), split=str(tcfg.split))
    if not len(reqs):
        raise RuntimeError(f"no cathode requests in split '{tcfg.split}'")
    if tcfg.get("ions"):
        reqs = reqs[reqs["working_ion"].isin(list(tcfg.ions))]
    log.info("tuning on %d requests from split '%s'", len(reqs), split)
    model, tok = load_generator(cfg, paths)
    screener = Screener(cfg, paths, resolve_mlip_name(cfg.infer, paths))
    rows = []
    for w in tcfg.guidance_grid:
        for temp in tcfg.temperature_grid:
            c = OmegaConf.merge(cfg, {"infer": {"temperature": float(temp)}})
            hits, answered, valid, errs, tgt, ach, n_gen = 0, 0, [], [], [], [], 0
            for r in reqs.to_dict("records"):
                res = run_request(c, paths, r["working_ion"], float(r["voltage"]), float(r["capacity"]),
                                  n=int(tcfg.n_samples_per_request), guidance=float(w), model=model,
                                  use_source_token=tok, screener=screener, write=False)
                recs, top = res["records"], res["top"]
                n_gen += len(recs)
                hits += usable_hits(recs, float(r["voltage"]), float(cfg.eval.hit_tol))
                answered += bool(top)
                valid.append(np.mean([x["valid"] for x in recs]) if recs else 0.0)
                errs.append(relaxed_voltage_stats(recs, float(r["voltage"]), cfg.infer.screen)["v_err_relaxed"])
                tgt.append(float(r["voltage"]))
                ach.append(float(top[0]["voltage"]) if top else float("nan"))
            rows.append({"guidance": float(w), "temperature": float(temp), "n_requests": len(reqs),
                         "usable_hits_per_1000": 1000.0 * hits / max(n_gen, 1),
                         "answered": answered / len(reqs), "validity": float(np.mean(valid)),
                         "v_err_relaxed": float(np.nanmean(errs)) if np.isfinite(errs).any() else float("nan"),
                         "corr_target_achieved": _corr(tgt, ach)})
            log.info("w=%.2f T=%.2f -> %s", w, temp, rows[-1])
    out = pd.DataFrame(rows).sort_values(["usable_hits_per_1000", "validity"], ascending=False)
    d = paths.reports / "tuning"
    d.mkdir(parents=True, exist_ok=True)
    stem = d / time.strftime("%Y%m%d-%H%M%S")
    out.to_csv(f"{stem}.csv", index=False)
    lines = [f"# Sampling tuning ({split} split, {len(reqs)} requests)", "",
             "Pick the row with the most usable hits per 1,000 that keeps validity acceptable; then set "
             "`infer.guidance` / `infer.temperature`.", "", _table(out)]
    (stem.with_suffix(".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("tuning table -> %s.md", stem)
    return out
