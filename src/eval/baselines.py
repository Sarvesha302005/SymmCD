"""Baselines. The key one: unconditional SymmCD + the same screening and ranking."""
from __future__ import annotations

from src.infer.generate import load_generator


def baseline_generator(cfg, paths, cond_model, cond_use_tok):
    """Returns (model, use_source_token, guidance) for the configured baseline.

    * ``uncond_b``  : the Regime B model with every condition dropped (guidance 0)
    * ``regime_a``  : the Regime A checkpoint, unconditional (guidance 0)
    """
    kind = cfg.eval.baseline
    if kind == "uncond_b":
        return cond_model, cond_use_tok, 0.0
    if kind == "regime_a":
        m, tok = load_generator(cfg, paths, ckpt=str(paths.ckpt_a))
        return m, tok, 0.0
    raise ValueError(f"unknown eval.baseline {kind}")
