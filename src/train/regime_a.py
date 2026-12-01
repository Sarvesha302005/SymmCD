"""Stage 9 (train_a): SymmCD pretraining from random init on all rows with nsites <= max_nsites.

Also builds the featurized dataset (data/processed/symm_features.pkl) and the Wyckoff
vocabulary from the training split of the master table, so Regime B shares the same vocabulary
and held-out structures never shape it.
"""
from __future__ import annotations

from src.model.symmcd.dataset import lattice_stats
from src.model.symmcd.features import build_features
from src.model.symmcd.io import allowed_atomic_numbers, build_model
from src.train.common import adjust_records, seed_np, split_records, train_loop
from src.model.symmcd.vocab import WyckoffVocab


def run(cfg, paths, rep) -> None:
    seed_np(int(cfg.seed))
    with rep.timer("featurize"):
        feats = build_features(paths.master, paths.features, cfg.data.featurize, int(cfg.data.num_workers), rep,
                               allowed_z=allowed_atomic_numbers(cfg.model))
    records = feats["records"]
    vocab = WyckoffVocab.from_json(feats["vocab"])
    max_n = int(cfg.train.a.max_nsites)
    train, val = split_records(records, lambda r: r["nsites"] <= max_n)
    # optional filters / reweighting; keys are read only if present in train.a (none by default)
    train = adjust_records(train, cfg.train.a, rep, "regime_a")
    if not train:
        raise RuntimeError("Regime A: no training rows after filtering")
    mean, std = lattice_stats(train)
    model = build_model(cfg.model, vocab, mean, std)
    n_params = sum(p.numel() for p in model.parameters())
    rep.count("model_parameters", n_params)
    rep.note(f"Regime A: random init (from scratch), {n_params/1e6:.2f}M parameters")
    train_loop(model, train, val, cfg, cfg.train.a, paths.ckpt_a, rep, use_cathode_conds=False, name="regime_a",
               extra_ckpt={"regime": "A",
                                                    "use_source_token": bool(train[0].get("use_source_token", False))})
