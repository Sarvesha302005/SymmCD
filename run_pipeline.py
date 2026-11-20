"""ONE entry point: download -> energy_check -> clean -> merge -> voltage_mining -> label -> split
-> counts -> train_a -> train_b -> evaluate.

Examples
  python run_pipeline.py --config configs/default.yaml
  python run_pipeline.py --dry-run
  python run_pipeline.py --smoke
  python run_pipeline.py --from clean --to split
  python run_pipeline.py --only counts --force counts
  python run_pipeline.py train.a.max_steps=1000 data.num_workers=8
"""
from __future__ import annotations

import argparse
import sys

from src.pipeline.orchestrator import run, select_stages
from src.pipeline.stages import STAGE_NAMES
from src.utils.config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true", help="tiny in-repo fixtures, CPU, 1-2 steps (uses configs/smoke.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="print plan, paths and config; execute nothing")
    ap.add_argument("--from", dest="start", choices=STAGE_NAMES)
    ap.add_argument("--to", dest="end", choices=STAGE_NAMES)
    ap.add_argument("--only", nargs="+", choices=STAGE_NAMES)
    ap.add_argument("--force", nargs="+", default=[], help="stage names to rerun (or 'all')")
    ap.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides, e.g. train.a.max_steps=10")
    a = ap.parse_args(argv)
    cfg_path = "configs/smoke.yaml" if a.smoke and a.config == "configs/default.yaml" else a.config
    cfg = load_config(cfg_path, a.overrides)
    stages = select_stages(a.start, a.end, a.only)
    return run(cfg, stages, set(a.force), dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
