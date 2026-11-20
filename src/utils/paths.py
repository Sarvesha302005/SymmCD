"""Resolved project paths from cfg.paths (all relative to cfg.paths.root)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Paths:
    root: Path
    raw: Path
    interim: Path
    processed: Path
    reports: Path
    ckpt: Path
    outputs: Path
    cache: Path

    @classmethod
    def from_cfg(cls, cfg) -> "Paths":
        root = Path(cfg.paths.root)
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        p = cls(
            root=root,
            raw=root / cfg.paths.raw,
            interim=root / cfg.paths.interim,
            processed=root / cfg.paths.processed,
            reports=root / cfg.paths.reports,
            ckpt=root / cfg.paths.ckpt,
            outputs=root / cfg.paths.outputs,
            cache=root / cfg.paths.cache,
        )
        return p

    def ensure(self) -> "Paths":
        for v in self.__dict__.values():
            Path(v).mkdir(parents=True, exist_ok=True)
        return self

    # canonical files ------------------------------------------------------
    @property
    def lemat_bulk_dir(self) -> Path:
        return self.raw / "lemat_bulk"

    @property
    def lemat_hull_dir(self) -> Path:
        return self.raw / "lemat_hull"

    @property
    def egnome_dir(self) -> Path:
        return self.raw / "egnome"

    @property
    def energy_check_json(self) -> Path:
        return self.reports / "energy_check.json"

    @property
    def clean(self) -> Path:
        return self.interim / "clean.parquet"

    @property
    def merged(self) -> Path:
        return self.interim / "merged.parquet"

    @property
    def pairs(self) -> Path:
        return self.interim / "pairs.parquet"

    @property
    def master(self) -> Path:
        return self.processed / "master.parquet"

    @property
    def features(self) -> Path:
        return self.processed / "symm_features.pkl"

    @property
    def ckpt_a(self) -> Path:
        return self.ckpt / "symmcd_A.pt"

    @property
    def ckpt_b(self) -> Path:
        return self.ckpt / "symmcd_B.pt"
