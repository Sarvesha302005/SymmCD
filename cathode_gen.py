"""User-facing API.

    import cathode_gen
    cifs = cathode_gen.generate(ion="Li", voltage=3.6, capacity=150, n=1000, top_k=5)

Returns up to ``top_k`` CIF strings (also written to outputs/<request_id>/ with report.csv).
"""
from __future__ import annotations

from src.infer.generate import run_request
from src.utils.config import load_config
from src.utils.paths import Paths

__all__ = ["generate"]


def generate(ion: str, voltage: float, capacity: float, n: int = 1000, top_k: int = 5,
             config: str = "configs/default.yaml", ckpt: str | None = None, guidance: float | None = None,
             overrides: list[str] | None = None) -> list[str]:
    ov = list(overrides or [])
    if ckpt:
        ov.append(f"infer.ckpt={ckpt}")
    cfg = load_config(config, ov)
    paths = Paths.from_cfg(cfg)
    res = run_request(cfg, paths, ion, float(voltage), float(capacity), n=n, top_k=top_k, guidance=guidance)
    return res.get("cifs", [])
