"""Continue Regime A on an enriched subset (more stable / charge-balanced crystals).

Not a pipeline stage: it starts from an existing Regime A checkpoint and writes a NEW checkpoint
(``train.enrich.out_name``, default ckpt/symmcd_A_enriched.pt). The original symmcd_A.pt is only read.
If the output already exists it is archived first. Regime B can then start from it with
``train.b.init_ckpt=ckpt/symmcd_A_enriched.pt``.
"""
from __future__ import annotations

from src.model.symmcd.features import load_features
from src.model.symmcd.io import load_checkpoint
from src.pipeline.archive import archive_from_cfg
from src.train.common import adjust_records, seed_np, split_records, train_loop


def output_path(cfg, paths):
    return paths.ckpt / str(cfg.train.enrich.out_name)


def run(cfg, paths, rep) -> None:
    ecfg = cfg.train.enrich
    seed_np(int(cfg.seed) + 2)
    init = ecfg.get("init_ckpt", None)
    init_path = (paths.root / init) if init else paths.ckpt_a
    out = output_path(cfg, paths)
    if out.resolve() == init_path.resolve() or out.resolve() == paths.ckpt_a.resolve():
        raise ValueError(f"train.enrich.out_name must differ from the input checkpoint ({init_path.name})")
    best = out.with_name(f"{out.stem}_best{out.suffix}")
    archived = archive_from_cfg([out, best, paths.reports / "stage_enrich_a.json"], paths.root, "enrich_a", cfg)
    if archived:
        rep.note(f"previous enriched checkpoint archived to {archived}")

    feats = load_features(paths.features)
    max_n = int(ecfg.max_nsites)
    train, val = split_records(feats["records"], lambda r: r["nsites"] <= max_n)
    n0 = len(train)
    train = adjust_records(train, ecfg, rep, "enrich_a")
    val = adjust_records(val, {"max_e_hull": ecfg.get("max_e_hull", None),
                               "require_charge_balanced": ecfg.get("require_charge_balanced", False)})
    if not train:
        raise RuntimeError("enrich_a: no rows left after the enrichment filters")
    rep.note(f"enrich_a: {n0} -> {len(train)} training rows (filters from train.enrich)")

    model, ck = load_checkpoint(init_path, device="cpu", use_ema=True)
    rep.note(f"enrich_a: initialized from {init_path} (step {ck['step']}); writing {out}")
    train_loop(model, train, val, cfg, ecfg, out, rep, use_cathode_conds=False, name="enrich_a",
               extra_ckpt={"regime": "A_enriched", "init_from": str(init_path),
                           "use_source_token": bool(train[0].get("use_source_token", False))})
