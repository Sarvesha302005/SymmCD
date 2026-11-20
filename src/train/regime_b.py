"""Stage 10 (train_b): conditional fine-tuning on cathode rows (ion, voltage, capacity + hidden conds)."""
from __future__ import annotations

from src.model.symmcd.features import load_features
from src.model.symmcd.io import load_checkpoint
from src.train.common import seed_np, split_records, train_loop


def run(cfg, paths, rep) -> None:
    seed_np(int(cfg.seed) + 1)
    feats = load_features(paths.features)
    records = feats["records"]
    max_n = int(cfg.train.b.max_nsites)
    train, val = split_records(records, lambda r: bool(r.get("is_cathode")) and r["nsites"] <= max_n)
    if not train:
        raise RuntimeError("Regime B: no cathode training rows")
    model, ck = load_checkpoint(paths.ckpt_a, device="cpu", use_ema=bool(cfg.train.b.init_from_ema))
    rep.note(f"Regime B: initialized from {paths.ckpt_a} (step {ck['step']})")
    train_loop(model, train, val, cfg, cfg.train.b, paths.ckpt_b, rep, use_cathode_conds=True, name="regime_b",
               extra_ckpt={"regime": "B",
                                                    "use_source_token": bool(train[0].get("use_source_token", False))})
