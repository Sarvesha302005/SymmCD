"""Keep past results: copy existing outputs aside before anything overwrites them.

Every stage rerun (``--force``, a settings change, a resumed run) and every standalone script that
writes a checkpoint calls ``archive_paths`` first. Files are COPIED (not moved), because some stages
read the same file they rewrite (``split`` updates ``master.parquet`` in place). Layout:

    <root>/archive/<YYYYmmdd-HHMMSS>_<label>/<path relative to root>
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from src.utils.logging import get_logger

log = get_logger("archive")


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def archive_paths(paths: list, root: Path, label: str, archive_dir: str = "archive",
                  max_gb: float | None = 20.0) -> Path | None:
    """Copy every existing path in ``paths`` to a new timestamped archive folder.

    Returns the folder, or None when nothing existed. If the total is larger than ``max_gb`` nothing
    is copied and a warning is logged (raw downloads, for example, can be fetched again).
    """
    root = Path(root)
    existing = [Path(p) for p in paths if p is not None and Path(p).exists()]
    if not existing:
        return None
    total = sum(_size(p) for p in existing)
    if max_gb is not None and total > float(max_gb) * 1e9:
        log.warning("[%s] not archived: %.1f GB exceeds archive.max_gb=%s (outputs will be overwritten)",
                    label, total / 1e9, max_gb)
        return None
    dest_root = root / archive_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{label}"
    n = 1
    while dest_root.exists():            # two archives in the same second
        dest_root = dest_root.with_name(f"{dest_root.name}-{n}")
        n += 1
    for p in existing:
        try:
            rel = p.resolve().relative_to(root.resolve())
        except ValueError:
            rel = Path(p.name)
        dest = dest_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if p.is_dir():
            shutil.copytree(p, dest)
        else:
            shutil.copy2(p, dest)
    log.info("[%s] archived %d path(s), %.2f GB -> %s", label, len(existing), total / 1e9, dest_root)
    return dest_root


def archive_from_cfg(paths: list, root: Path, label: str, cfg) -> Path | None:
    acfg = cfg.get("archive", None)
    if acfg is None or not bool(acfg.get("enabled", True)):
        return None
    return archive_paths(paths, root, label, str(acfg.get("dir", "archive")), acfg.get("max_gb", 20.0))
