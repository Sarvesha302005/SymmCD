"""Stage 10 (train_b): conditional fine-tuning on cathode rows (ion, voltage, capacity + hidden conds)."""
from __future__ import annotations

from src.model.symmcd.features import load_features
from src.model.symmcd.io import load_checkpoint
from src.train.common import adjust_records, seed_np, split_records, train_loop


def run(cfg, paths, rep) -> None:
    seed_np(int(cfg.seed) + 1)
    feats = load_features(paths.features)
    records = feats["records"]
    max_n = int(cfg.train.b.max_nsites)
    train, val = split_records(records, lambda r: bool(r.get("is_cathode")) and r["nsites"] <= max_n)
    train = adjust_records(train, cfg.train.b, rep, "regime_b")     # optional filters / Li and source weights
    if not train:
        raise RuntimeError("Regime B: no cathode training rows")
    init = cfg.train.b.get("init_ckpt", None)
    init_path = (paths.root / init) if init else paths.ckpt_a   # e.g. ckpt/symmcd_A_enriched.pt
    model, ck = load_checkpoint(init_path, device="cpu", use_ema=bool(cfg.train.b.init_from_ema))
    rep.note(f"Regime B: initialized from {init_path} (step {ck['step']})")
    train_loop(model, train, val, cfg, cfg.train.b, paths.ckpt_b, rep, use_cathode_conds=True, name="regime_b",
               extra_ckpt={"regime": "B",
                                                    "use_source_token": bool(train[0].get("use_source_token", False))})
