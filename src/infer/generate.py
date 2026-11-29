"""Inference ("infer"): sample -> screen -> rank -> write outputs/<request_id>/."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from src.infer.mlip import resolve_mlip_name
from src.infer.rank import passes_all, rank_candidates
from src.infer.screen import Screener, records_table
from src.model.symmcd.dataset import COND_FIELDS, SOURCE_INDEX
from src.model.symmcd.io import decode_with_reason, load_checkpoint, resolve_device
from src.utils.logging import get_logger

log = get_logger("generate")


def condition_tensors(model, n: int, ion: str | None, voltage: float | None, capacity: float | None,
                      icfg, use_source_token: bool):
    vals = torch.zeros(n, len(COND_FIELDS))
    pres = torch.zeros(n, len(COND_FIELDS), dtype=torch.bool)
    if ion is not None:
        vals[:, 0], pres[:, 0] = model.ion_vocab(ion), True
    if voltage is not None:
        vals[:, 1], pres[:, 1] = float(voltage), True
    if capacity is not None:
        vals[:, 2], pres[:, 2] = float(capacity), True
    if icfg.hidden_e_hull is not None:
        vals[:, 3], pres[:, 3] = float(icfg.hidden_e_hull), True
    if ion is not None and icfg.hidden_delta_vol is not None:
        vals[:, 4], pres[:, 4] = float(icfg.hidden_delta_vol), True
    if use_source_token:
        vals[:, 5], pres[:, 5] = SOURCE_INDEX["lemat_dft"], True
    return vals, pres


def sample_structures(model, n: int, ion, voltage, capacity, icfg, guidance: float, use_source_token: bool,
                      seed: int = 0, required_ion: str | None = None, max_primitive_atoms: int | None = None,
                      with_meta: bool = False):
    """Sample and decode ``n`` structures (None where decoding fails).

    ``ion``/``voltage``/``capacity`` are the conditions (None = unconditional). ``required_ion`` is a
    hard sampler constraint applied whether or not the model is conditioned (``infer.enforce_ion``),
    so the unconditional baseline gets it too. With ``with_meta`` also returns the sampled space
    group and the decode reason of every sample.
    """
    from pymatgen.core import Element

    gen_dev = model.lat_mean.device
    g = torch.Generator(device=gen_dev).manual_seed(seed)
    budget = int(icfg.max_primitive_atoms if max_primitive_atoms is None else max_primitive_atoms)
    ion_z = Element(required_ion).Z if (required_ion and bool(icfg.enforce_ion)) else None
    sg_override = None if icfg.sg_override is None else int(icfg.sg_override)
    out, reasons, sgs = [], [], []
    bs = int(icfg.batch_size)
    for start in range(0, n, bs):
        m = min(bs, n - start)
        cv, cp = condition_tensors(model, m, ion, voltage, capacity, icfg, use_source_token)
        samples = model.sample(m, cv, cp, steps=int(icfg.sample_steps), guidance=guidance,
                               temperature=float(icfg.temperature), sg_temperature=float(icfg.sg_temperature),
                               sg_guidance=float(icfg.sg_guidance), sg_override=sg_override,
                               max_primitive_atoms=budget, ion_z=ion_z,
                               corrector_step_lr=float(icfg.corrector_step_lr), generator=g)
        for s in samples:
            st, why = decode_with_reason(s, budget)
            out.append(st)
            reasons.append(why)
            sgs.append(s["sg"])
    return (out, {"decode_reasons": reasons, "sg": sgs}) if with_meta else out


def request_id(ion, voltage, capacity) -> str:
    h = hashlib.sha1(f"{ion}{voltage}{capacity}{time.time()}".encode()).hexdigest()[:6]
    return f"{ion}_{voltage:g}V_{capacity:g}mAhg_{time.strftime('%Y%m%d-%H%M%S')}_{h}"


def load_generator(cfg, paths, ckpt: str | None = None):
    dev = resolve_device(cfg.infer.device)
    path = Path(ckpt) if ckpt else (paths.root / cfg.infer.ckpt)
    model, ck = load_checkpoint(path, device=dev)
    return model, bool(ck.get("use_source_token", False))


def run_request(cfg, paths, ion: str, voltage: float, capacity: float, n: int | None = None,
                top_k: int | None = None, guidance: float | None = None, model=None, use_source_token=None,
                screener: Screener | None = None, out_dir: Path | None = None, write: bool = True) -> dict:
    icfg = cfg.infer
    n = int(n or icfg.n_samples)
    top_k = int(top_k or icfg.top_k)
    guidance = float(icfg.guidance if guidance is None else guidance)
    if model is None:
        model, use_source_token = load_generator(cfg, paths)
    screener = screener or Screener(cfg, paths, resolve_mlip_name(icfg, paths))
    t0 = time.time()
    structs, meta = sample_structures(model, n, ion if guidance > 0 else None, voltage if guidance > 0 else None,
                                      capacity if guidance > 0 else None, icfg, guidance, bool(use_source_token),
                                      seed=int(cfg.seed), required_ion=ion, with_meta=True)
    req = {"ion": ion, "voltage": float(voltage), "capacity": float(capacity), "n": n, "top_k": top_k,
           "guidance": guidance}
    recs = screener.screen(structs, ion, req, decode_reasons=meta["decode_reasons"])
    ranked = rank_candidates(recs, float(voltage), require_all=bool(icfg.require_all_checks))[:top_k]
    result = {"request": req, "records": recs, "top": ranked, "seconds": round(time.time() - t0, 1),
              "generated_sg": meta["sg"]}
    if write:
        write_outputs(result, out_dir or (paths.outputs / request_id(ion, voltage, capacity)))
    return result


def write_outputs(result: dict, out_dir: Path) -> list[str]:
    from pymatgen.io.cif import CifWriter

    out_dir.mkdir(parents=True, exist_ok=True)
    cifs = []
    rows = []
    for i, c in enumerate(result["top"], 1):
        s = c.get("relaxed") or c["structure"]
        cif = str(CifWriter(s, symprec=0.1))
        (out_dir / f"rank{i}_{s.composition.reduced_formula}.cif").write_text(cif, encoding="utf-8")
        cifs.append(cif)
        rows.append({"rank": i, "formula": s.composition.reduced_formula, "e_hull": c["e_hull"],
                     "e_hull_charged": c["e_hull_charged"], "voltage": c["voltage"], "capacity": c["capacity"],
                     "delta_vol": c["delta_vol"], "path_dim": c["path_dim"], "passes_all": passes_all(c)})
    import pandas as pd

    pd.DataFrame(rows).to_csv(out_dir / "report.csv", index=False)
    records_table(result["records"]).to_csv(out_dir / "candidates.csv", index=False)
    summary = {**result["request"], "seconds": result["seconds"], "n_returned": len(cifs),
               "n_valid": int(sum(r["valid"] for r in result["records"])),
               "n_pass_all": int(sum(passes_all(r) for r in result["records"]))}
    (out_dir / "request.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    result["cifs"] = cifs
    result["out_dir"] = str(out_dir)
    log.info("request %s: %d candidates, %d returned -> %s", result["request"], len(result["records"]), len(cifs), out_dir)
    return cifs

