"""Config loading with OmegaConf.

Hydra-style composition without requiring Hydra at runtime:

* ``includes: [data/default.yaml, ...]`` merges other files (relative to configs/) first.
* ``base: default.yaml`` loads a whole parent config, then applies this file on top.
* CLI overrides use dotlist syntax: ``train.a.max_steps=10``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _load(path: Path) -> DictConfig:
    cfg = OmegaConf.load(path)
    merged = OmegaConf.create()
    if "base" in cfg:
        merged = OmegaConf.merge(merged, _load(_resolve(cfg.pop("base"), path)))
    for inc in cfg.pop("includes", []) or []:
        merged = OmegaConf.merge(merged, _load(_resolve(inc, path)))
    return OmegaConf.merge(merged, cfg)


def _resolve(name: str, rel_to: Path) -> Path:
    for cand in (CONFIG_DIR / name, rel_to.parent / name, Path(name)):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"config include not found: {name}")


def load_config(path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    p = Path(path)
    if not p.exists():
        p = _resolve(str(path), CONFIG_DIR / "x")
    cfg = _load(p)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    return cfg


def subtree_hash(cfg: DictConfig, keys: list[str], extra: dict | None = None) -> str:
    """Stable hash of selected config sub-trees (used for stage caching)."""
    payload = {}
    for k in keys:
        v = OmegaConf.select(cfg, k)
        payload[k] = OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v
    if extra:
        payload["__extra__"] = extra
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
