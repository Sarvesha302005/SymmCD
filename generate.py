"""CLI for inference on a trained checkpoint.

    python generate.py --ion Li --voltage 3.6 --capacity 150
    python generate.py --ion Na --voltage 3.0 --capacity 120 --n 2000 --top-k 5 --guidance 2.0
"""
from __future__ import annotations

import argparse
import sys

from src.infer.generate import run_request
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.paths import Paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ion", required=True)
    ap.add_argument("--voltage", type=float, required=True, help="V vs the ion's own metal")
    ap.add_argument("--capacity", type=float, required=True, help="mAh/g")
    ap.add_argument("--n", type=int, default=None, help="samples (default infer.n_samples)")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true", help="use configs/smoke.yaml (after run_pipeline.py --smoke)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config("configs/smoke.yaml" if a.smoke else a.config, a.overrides)
    paths = Paths.from_cfg(cfg)
    setup_logging(None, cfg.get("log_level", "INFO"))
    from src.infer.generate import load_generator

    model, tok = load_generator(cfg, paths, a.ckpt)
    res = run_request(cfg, paths, a.ion, a.voltage, a.capacity, n=a.n, top_k=a.top_k, guidance=a.guidance,
                      model=model, use_source_token=tok)
    print(f"\n{len(res['cifs'])} CIF(s) written to {res['out_dir']}")
    for i, c in enumerate(res["top"], 1):
        print(f"  #{i} {c['formula']:<14} V={c['voltage']:.2f}  E_hull={c['e_hull']}  Q={c['capacity']:.0f}  "
              f"dV={c['delta_vol']:.3f}  path={c['path_dim']}D")
    return 0


if __name__ == "__main__":
    sys.exit(main())
