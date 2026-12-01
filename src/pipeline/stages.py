"""Stage registry + caching.

Every stage is a function ``run(cfg, paths, report) -> None`` that reads its inputs
from and writes its outputs to well-known paths (see src/utils/paths.py).
A stage is skipped when all outputs exist and the stored hash (config sub-trees +
upstream stage hashes) matches the current one.
"""
from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path      
from typing import Callable

from src.utils.config import subtree_hash
from src.utils.paths import Paths


@dataclass
class Stage:
    name: str
    target: str                                  # "module:function"
    outputs: Callable[[Paths], list[Path]]
    config_keys: list[str]
    description: str
    deps: list[str] = field(default_factory=list)
    # files the stage may write besides its outputs (not required to exist); archived before a rerun
    extras: Callable[[Paths], list[Path]] = lambda p: []

    def func(self):
        mod, fn = self.target.split(":")
        return getattr(importlib.import_module(mod), fn)


COMMON = ["seed", "data.source_mode"]


def best_ckpt(path: Path) -> Path:
    """Best-validation-loss checkpoint written next to ``path`` (e.g. symmcd_B_best.pt)."""
    return path.with_name(f"{path.stem}_best{path.suffix}")

STAGES: list[Stage] = [
    Stage("download", "src.data.ingest:run",
          lambda p: [p.lemat_bulk_dir, p.lemat_hull_dir, p.egnome_dir, p.reports / "ingest.md"],
          # hf_cache_dir is left out on purpose: where the HF cache lives doesn't change the data
          COMMON + ["data.lemat", "data.egnome", "data.download.max_rows", "data.download.rows_per_shard"],
          "Ingest LeMat-Bulk, LeMat-Bulk-DFT-Hull-All, Energy-GNoME -> data/raw/"),
    Stage("energy_check", "src.data.energy_check:run",
          lambda p: [p.energy_check_json, p.reports / "energy_check.md"],
          COMMON + ["data.energy_check", "data.egnome.columns", "data.lemat.mlip_hull_columns"],
          "Confirm functional/corrections/units, compare dft_hull vs Stability discharge, pick MLIP",
          deps=["download"]),
    Stage("clean", "src.data.clean:run",
          lambda p: [p.clean],
          COMMON + ["data.clean", "data.egnome"],
          "Clean + standardize (min dist, 3D, elements, hull outliers, spglib -> primitive Niggli)",
          deps=["download"]),
    Stage("merge", "src.data.merge:run",
          lambda p: [p.merged],
          COMMON + ["data.merge"],
          "Merge sources + dedup (fingerprint within LeMat, StructureMatcher across sources)",
          deps=["clean", "energy_check"]),
    Stage("voltage_mining", "src.data.voltage_mining:run",
          lambda p: [p.pairs, p.reports / "voltage_mining.md"],
          COMMON + ["data.mining", "data.ions"],
          "Mine insertion pairs from LeMat DFT energies (Voltage Mining protocol)",
          deps=["merge"]),
    Stage("label", "src.data.label:run",
          lambda p: [p.master],
          COMMON + ["data.label", "data.ions", "data.egnome.volume_expansion_unit"],
          "Fill cathode columns and per-row weights -> master.parquet",
          deps=["voltage_mining"]),
    Stage("split", "src.data.split:run",
          lambda p: [p.master, p.reports / "split.json"],
          COMMON + ["data.split"],
          "Split by (framework) chemical system: train / val / heldout",
          deps=["label"]),
    Stage("counts", "src.data.counts:run",
          lambda p: [p.reports / "counts.md"],
          COMMON + ["data.counts", "train.a.max_nsites"],
          "Counts report (rows per ion, DFT vs ML, voltage range per ion)",
          deps=["split"]),
    Stage("train_a", "src.train.regime_a:run",
          lambda p: [p.ckpt_a, p.features],
          COMMON + ["model", "train.common", "train.a", "data.featurize"],
          "Regime A: SymmCD pretraining from scratch on nsites <= 20",
          deps=["counts"], extras=lambda p: [best_ckpt(p.ckpt_a)]),
    Stage("train_b", "src.train.regime_b:run",
          lambda p: [p.ckpt_b],
          # train.loop (EMA warm-up, resume, best checkpoint, early stopping) is hashed for B only, so
          # adding those options never forces a days-long Regime A rerun
          COMMON + ["model", "train.common", "train.b", "train.loop"],
          "Regime B: conditional fine-tuning on cathode rows",
          deps=["train_a"], extras=lambda p: [best_ckpt(p.ckpt_b)]),
    Stage("evaluate", "src.eval.evaluate:run",
          lambda p: [p.reports / "eval.md", p.reports / "eval.json"],
          COMMON + ["eval", "infer"],
          "Held-out evaluation vs unconditional baseline + same ranking",
          deps=["train_b"], extras=lambda p: [p.reports / "eval_requests.csv"]),
]

STAGE_NAMES = [s.name for s in STAGES]
BY_NAME = {s.name: s for s in STAGES}


class StageCache:
    def __init__(self, paths: Paths):
        self.dir = paths.cache

    def _file(self, name: str) -> Path:
        return self.dir / f"{name}.json"

    def stored_hash(self, name: str) -> str | None:
        f = self._file(name)
        if not f.exists():
            return None
        return json.loads(f.read_text()).get("hash")

    def store(self, name: str, h: str, meta: dict | None = None) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._file(name).write_text(json.dumps({"hash": h, **(meta or {})}, indent=2))


def stage_hash(stage: Stage, cfg, upstream: dict[str, str]) -> str:
    return subtree_hash(cfg, stage.config_keys, extra={d: upstream.get(d) for d in stage.deps})


def outputs_exist(stage: Stage, paths: Paths) -> bool:
    return all(Path(o).exists() for o in stage.outputs(paths))
