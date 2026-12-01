"""Tune guidance w and sampling temperature on validation requests (needs a trained Regime B model).

    python tune_inference.py                                              # grid from eval.tune
    python tune_inference.py eval.tune.guidance_grid=[1.0,1.5,2.0] eval.tune.ions=[Li]
    python tune_inference.py --ckpt ckpt/symmcd_B_best.pt

Writes a new reports/tuning/<time>.md (+ .csv) each run; nothing is overwritten.
"""
from __future__ import annotations

import argparse
import sys

from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.paths import Paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true", help="use configs/smoke.yaml (after run_pipeline.py --smoke)")
    ap.add_argument("--ckpt", default=None, help="checkpoint to tune (default infer.ckpt)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    over = list(a.overrides) + ([f"infer.ckpt={a.ckpt}"] if a.ckpt else [])
    cfg = load_config("configs/smoke.yaml" if a.smoke else a.config, over)
    paths = Paths.from_cfg(cfg).ensure()
    setup_logging(paths.reports / "tune.log", cfg.get("log_level", "INFO"))
    from src.eval.tune import run

    print(run(cfg, paths).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
