"""Console + file logging, per-stage count reports, optional W&B."""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(log_file: Path | None = None, level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter(_FMT, "%H:%M:%S"))
    root.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FMT))
        root.addHandler(fh)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class StageReport:
    """Collects counts / filters / timings for a stage and writes reports/<stage>.json."""

    def __init__(self, stage: str, reports_dir: Path):
        self.stage = stage
        self.path = Path(reports_dir) / f"stage_{stage}.json"
        self.data: dict = {"stage": stage, "counts": {}, "filters": {}, "notes": [], "timing_s": {}}
        self.log = get_logger(f"stage.{stage}")
        self._t0 = time.time()

    def count(self, key: str, value) -> None:
        self.data["counts"][key] = int(value) if hasattr(value, "__int__") else value
        self.log.info("count %-32s %s", key, value)

    def filt(self, name: str, n_in: int, n_out: int) -> None:
        self.data["filters"][name] = {"in": int(n_in), "out": int(n_out), "removed": int(n_in - n_out)}
        self.log.info("filter %-31s %d -> %d (-%d)", name, n_in, n_out, n_in - n_out)

    def note(self, msg: str) -> None:
        self.data["notes"].append(msg)
        self.log.info(msg)

    @contextmanager
    def timer(self, key: str):
        t = time.time()
        yield
        self.data["timing_s"][key] = round(time.time() - t, 3)

    def save(self) -> Path:
        self.data["timing_s"]["total"] = round(time.time() - self._t0, 3)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, default=str), encoding="utf-8")
        return self.path


class WandbLogger:
    """Thin optional wrapper; no-op unless cfg.wandb.enabled and wandb is installed."""

    def __init__(self, cfg, name: str):
        self.run = None
        if not cfg.get("wandb", {}).get("enabled", False):
            return
        try:
            import wandb

            self.run = wandb.init(project=cfg.wandb.project, name=name, config=dict(cfg), reinit=True)
        except Exception as e:  # pragma: no cover
            get_logger("wandb").warning("W&B disabled: %s", e)

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
