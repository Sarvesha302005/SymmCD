"""Continue training an existing Regime A model on an enriched subset (writes a NEW checkpoint).

    python enrich_regime_a.py                                       # settings from train.enrich
    python enrich_regime_a.py train.enrich.max_e_hull=0.1 train.enrich.require_charge_balanced=true
    python enrich_regime_a.py train.enrich.batch_size=16 train.enrich.max_steps=60000     # 12 GB GPU

Needs ckpt/symmcd_A.pt and data/processed/symm_features.pkl. symmcd_A.pt is never modified; the result is
ckpt/symmcd_A_enriched.pt (an existing one is archived first). Then fine-tune Regime B from it:

    python run_pipeline.py train.b.init_ckpt=ckpt/symmcd_A_enriched.pt --only train_b
"""
from __future__ import annotations

import argparse
import sys
import time

from src.utils.chem import seed_everything
from src.utils.config import load_config
from src.utils.logging import StageReport, setup_logging
from src.utils.paths import Paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true", help="use configs/smoke.yaml (after run_pipeline.py --smoke)")
    ap.add_argument("overrides", nargs="*", help="OmegaConf overrides, e.g. train.enrich.max_steps=1000")
    a = ap.parse_args(argv)
    cfg = load_config("configs/smoke.yaml" if a.smoke else a.config, a.overrides)
    paths = Paths.from_cfg(cfg).ensure()
    setup_logging(paths.reports / "enrich_a.log", cfg.get("log_level", "INFO"))
    seed_everything(int(cfg.seed))
    from src.train.enrich_a import run

    rep = StageReport("enrich_a", paths.reports)
    t0 = time.time()
    run(cfg, paths, rep)
    rep.data["timing_s"]["total"] = round(time.time() - t0, 1)
    rep.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
