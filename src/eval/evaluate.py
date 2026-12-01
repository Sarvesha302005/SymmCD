"""Stage 11 (evaluate): held-out chemical systems.

1. Regime A gate: unconditional samples -> validity, S.U.N. rate.
2. Requests from held-out cathode rows (ion, voltage, capacity): conditioned Regime B vs the
   unconditional baseline, both through the SAME screening + ranking.
3. Voltage MAE / ±tol hit rate per ion and per voltage bin, validity, S.U.N., pass-all.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.io import read_columns
from src.eval.baselines import baseline_generator
from src.eval.metrics import (conditioning_beats_baseline, paired_comparison, relaxed_voltage_stats, sg_entropy,
                              summarize_requests, usable_hits)
from src.infer.generate import load_generator, run_request, sample_structures
from src.infer.mlip import resolve_mlip_name
from src.infer.rank import passes_all
from src.infer.screen import Screener, lattice_check, sun_flags
from src.utils.logging import get_logger

log = get_logger("evaluate")

REQUEST_COLUMNS = ["method", "ion", "target_voltage", "target_capacity", "crystal_system", "achieved_voltage",
                   "validity", "sun_rate", "pass_all_rate", "usable_hits_per_1000", "ion_presence", "sg_entropy",
                   "n_returned", "v_err_relaxed", "v_err_relaxed_median", "n_with_voltage", "n_unphysical"]


def select_requests(df: pd.DataFrame, ecfg, seed: int, split: str | None = None) -> tuple[pd.DataFrame, str]:
    """Up to ``max_requests_per_ion`` cathode rows per ion from ``split`` (default: held-out, then fallbacks)."""
    cat = df[df["is_cathode"] & df["voltage"].notna() & df["capacity"].notna()]
    for split in ([split] if split else ["heldout", *ecfg.fallback_splits]):
        sub = cat[cat["split"] == split]
        if len(sub):
            break
    else:
        return sub, "none"
    sub = sub.sample(frac=1.0, random_state=seed).groupby("working_ion").head(int(ecfg.max_requests_per_ion))
    return sub.reset_index(drop=True), split


def regime_a_gate(cfg, paths, screener, rep) -> dict:
    ecfg = cfg.eval
    model, tok = load_generator(cfg, paths, ckpt=str(paths.ckpt_a))
    structs, meta = sample_structures(model, int(ecfg.n_gate_samples), None, None, None, cfg.infer, 0.0, tok,
                                      int(cfg.seed), max_primitive_atoms=int(cfg.train.a.max_nsites), with_meta=True)
    recs = screener.screen(structs, None, {"capacity": 0.0}, run_mlip=bool(ecfg.gate_with_mlip),
                           decode_reasons=meta["decode_reasons"])
    n = len(recs)
    lat_ok = [lattice_check(s, cfg.infer.screen.lattice)[0] for s in structs if s is not None]
    gate = {
        "n": n,
        "lattice_sane_rate": float(np.sum(lat_ok)) / n if n else float("nan"),
        "sg_entropy": sg_entropy(meta["sg"]),
        "validity": float(np.mean([r["valid"] for r in recs])) if n else float("nan"),
        "unique_rate": float(np.mean([r["unique"] for r in recs])) if n else float("nan"),
        "novel_rate": float(np.mean([r["novel"] for r in recs])) if n else float("nan"),
        "sun_rate": float(np.mean(sun_flags(recs))) if (n and ecfg.gate_with_mlip) else None,
        "targets": {"validity": ecfg.gate_validity, "sun_rate": list(ecfg.gate_sun_range)},
    }
    rep.data["regime_a_gate"] = gate
    return gate


def run(cfg, paths, rep) -> None:
    ecfg = cfg.eval
    screener = Screener(cfg, paths, resolve_mlip_name(cfg.infer, paths))
    gate = regime_a_gate(cfg, paths, screener, rep)

    cols = ["id", "split", "is_cathode", "working_ion", "voltage", "capacity", "crystal_system"]
    df = read_columns(paths.master, cols)
    reqs, used_split = select_requests(df, ecfg, int(cfg.seed))
    rep.count("eval_requests", len(reqs))
    rep.note(f"requests taken from split '{used_split}'")

    # infer.ckpt (default ckpt/symmcd_B.pt) so e.g. ckpt/symmcd_B_best.pt can be evaluated
    cond_ckpt = paths.root / cfg.infer.ckpt
    rep.note(f"conditional model: {cond_ckpt}")
    cond_model, cond_tok = load_generator(cfg, paths, ckpt=str(cond_ckpt))
    base_model, base_tok, base_w = baseline_generator(cfg, paths, cond_model, cond_tok)
    methods = {"conditional": (cond_model, cond_tok, float(ecfg.guidance)),
               f"baseline_{ecfg.baseline}": (base_model, base_tok, base_w)}
    rows = []
    for r in reqs.to_dict("records"):
        for name, (m, tok, w) in methods.items():
            res = run_request(cfg, paths, r["working_ion"], float(r["voltage"]), float(r["capacity"]),
                              n=int(ecfg.n_samples_per_request), top_k=int(cfg.infer.top_k), guidance=w, model=m,
                              use_source_token=tok, screener=screener, write=False)
            recs, top = res["records"], res["top"]
            n_gen = len(recs)
            hits = usable_hits(recs, float(r["voltage"]), float(ecfg.hit_tol))
            decoded = [c["structure"] for c in recs if c["structure"] is not None]
            rows.append({
                "method": name, "ion": r["working_ion"], "target_voltage": float(r["voltage"]),
                "target_capacity": float(r["capacity"]), "crystal_system": r.get("crystal_system"),
                "achieved_voltage": float(top[0]["voltage"]) if top else float("nan"),
                "validity": float(np.mean([c["valid"] for c in recs])) if recs else 0.0,
                "sun_rate": float(np.mean(sun_flags(recs))) if recs else 0.0,
                "pass_all_rate": float(np.mean([passes_all(c) for c in recs])) if recs else 0.0,
                "usable_hits_per_1000": 1000.0 * hits / n_gen if n_gen else 0.0,
                "ion_presence": (float(np.mean([r["working_ion"] in {e.symbol for e in s.composition.elements}
                                                for s in decoded])) if decoded else float("nan")),
                "sg_entropy": sg_entropy(res["generated_sg"]),
                "n_returned": len(top),
                **relaxed_voltage_stats(recs, float(r["voltage"]), cfg.infer.screen),
            })
    res_df = pd.DataFrame(rows, columns=REQUEST_COLUMNS)
    res_df.to_csv(paths.reports / "eval_requests.csv", index=False)
    summary = summarize_requests(res_df, float(ecfg.hit_tol), float(ecfg.voltage_bin_width)) if len(res_df) else {}
    base_name = f"baseline_{ecfg.baseline}"
    verdict = {"overall": conditioning_beats_baseline(summary, "conditional", base_name),
               ecfg.main_ion: conditioning_beats_baseline(summary, "conditional", base_name, ecfg.main_ion)}
    paired = {"overall": paired_comparison(res_df, "conditional", base_name),
              ecfg.main_ion: paired_comparison(res_df, "conditional", base_name, ecfg.main_ion)}
    out = {"regime_a_gate": gate, "split_used": used_split, "summary": summary, "conditioning_beats_baseline": verdict,
           "paired": paired}
    (paths.reports / "eval.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    _write_md(paths.reports / "eval.md", out, ecfg)
    rep.data["conditioning_beats_baseline"] = verdict


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "nan" if not np.isfinite(v) else f"{v:.3f}"
    return str(v)


def _write_md(path, out: dict, ecfg) -> None:
    g = out["regime_a_gate"]
    L = ["# Evaluation", "", f"Requests from split: **{out['split_used']}**", "",
         "## Regime A gate (unconditional)", "",
         f"- validity: {_fmt(g['validity'])} (target > {ecfg.gate_validity})",
         f"- lattice sane: {_fmt(g['lattice_sane_rate'])}, space-group entropy: {_fmt(g['sg_entropy'])} nats",
         f"- unique: {_fmt(g['unique_rate'])}, novel: {_fmt(g['novel_rate'])}",
         f"- S.U.N.: {_fmt(g['sun_rate'])} (target {list(ecfg.gate_sun_range)})", "",
         "## Conditioning vs baseline (key test)", "",
         "Verdict = more usable candidates within ±tol per 1,000 generated AND hit rate not worse "
         "(same sampling and screening budget). Voltage MAE covers answered requests only and is secondary.", "",
         f"- {out['conditioning_beats_baseline']}", ""]
    L += _paired_md(out.get("paired") or {})
    hdr = ("| group | n | usable hits /1000 | hit ±{tol} | answered | V MAE | V median err | V err (all relaxed) "
           "| validity | S.U.N. | pass all | ion present | SG entropy |").format(tol=ecfg.hit_tol)
    for method, res in out["summary"].items():
        L += [f"## {method}", "", hdr, "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = [("overall", res["overall"])]
        main = res["per_ion"].get(ecfg.main_ion)
        if main:
            rows.append((f"**{ecfg.main_ion} (main result)**", main))
        rows += [(f"ion {k}", v) for k, v in res["per_ion"].items() if k != ecfg.main_ion]
        rows += [(f"V bin {k}", v) for k, v in sorted(res["per_bin"].items())]
        for name, b in rows:
            L.append(f"| {name} | {b['n_requests']} | {_fmt(b['usable_hits_per_1000'])} | {_fmt(b['hit_rate'])} | "
                     f"{_fmt(b['answered'])} | {_fmt(b['voltage_mae'])} | {_fmt(b.get('voltage_median_err'))} | "
                     f"{_fmt(b.get('v_err_relaxed'))} | {_fmt(b['validity'])} | "
                     f"{_fmt(b['sun_rate'])} | {_fmt(b['pass_all_rate'])} | {_fmt(b['ion_presence'])} | "
                     f"{_fmt(b['sg_entropy'])} |")
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _paired_md(paired: dict) -> list[str]:
    """Same requests, conditional vs baseline: wins/losses, sign test, bootstrap CI, voltage tracking."""
    if not paired:
        return []
    L = ["## Paired comparison (same requests)", "",
         "Hits = usable candidates within ±tol per request. p = two-sided sign test on per-request wins/losses. "
         "r = correlation of achieved (top-1) with requested voltage; higher means the request steers the voltage.", "",
         "| group | pairs | wins | losses | ties | sign-test p | mean hit diff [95% CI] | V err (all relaxed) cond / base "
         "| r cond / base | unphysical cond / base |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, p in paired.items():
        if not p:
            continue
        L.append(f"| {name} | {p['n_pairs']} | {p['wins']} | {p['losses']} | {p['ties']} | {_fmt(p['sign_test_p'])} | "
                 f"{_fmt(p['hit_diff_mean'])} [{_fmt(p['hit_diff_ci'][0])}, {_fmt(p['hit_diff_ci'][1])}] | "
                 f"{_fmt(p['v_err_relaxed_cond'])} / {_fmt(p['v_err_relaxed_base'])} | "
                 f"{_fmt(p['corr_cond'])} / {_fmt(p['corr_base'])} | "
                 f"{p['unphysical_cond']} / {p['unphysical_base']} |")
    return L + [""]
