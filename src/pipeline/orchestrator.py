"""Runs the stage plan: selection, caching, dry-run, logging."""
from __future__ import annotations

import time

from omegaconf import OmegaConf

from src.pipeline.archive import archive_from_cfg
from src.pipeline.stages import BY_NAME, STAGE_NAMES, STAGES, StageCache, outputs_exist, stage_hash
from src.utils.chem import seed_everything
from src.utils.logging import StageReport, get_logger, setup_logging
from src.utils.paths import Paths

log = get_logger("orchestrator")


def select_stages(start: str | None = None, end: str | None = None, only: list[str] | None = None) -> list[str]:
    if only:
        bad = [s for s in only if s not in BY_NAME]
        if bad:
            raise ValueError(f"unknown stage(s): {bad}; valid: {STAGE_NAMES}")
        return [s for s in STAGE_NAMES if s in only]
    i0 = STAGE_NAMES.index(start) if start else 0
    i1 = STAGE_NAMES.index(end) if end else len(STAGE_NAMES) - 1
    if i0 > i1:
        raise ValueError(f"--from {start} is after --to {end}")
    return STAGE_NAMES[i0 : i1 + 1]


def plan(cfg, selected: list[str], force: set[str]) -> list[dict]:
    paths = Paths.from_cfg(cfg)
    cache = StageCache(paths)
    hashes: dict[str, str] = {}
    rows = []
    for st in STAGES:  # hash every stage so upstream changes propagate
        h = stage_hash(st, cfg, hashes)
        hashes[st.name] = h
        if st.name not in selected:
            continue
        fresh = outputs_exist(st, paths) and cache.stored_hash(st.name) == h
        action = "run" if (st.name in force or "all" in force or not fresh) else "skip (cached)"
        rows.append({"stage": st.name, "action": action, "hash": h, "description": st.description,
                     "outputs": [str(o) for o in st.outputs(paths)]})
    return rows


def run(cfg, selected: list[str], force: set[str], dry_run: bool = False) -> int:
    paths = Paths.from_cfg(cfg)
    if not dry_run:
        paths.ensure()
        setup_logging(paths.reports / "pipeline.log", cfg.get("log_level", "INFO"))
    else:
        setup_logging(None, cfg.get("log_level", "INFO"))
    rows = plan(cfg, selected, force)

    print("=" * 78)
    print(f"Stage plan ({len(rows)} stages)  root={paths.root}")
    print("=" * 78)
    for i, r in enumerate(rows, 1):
        print(f"{i:>2}. {r['stage']:<15} [{r['action']}]  {r['description']}")
        for o in r["outputs"]:
            print(f"       -> {o}")
    if dry_run:
        print("\nResolved paths:")
        for k, v in paths.__dict__.items():
            print(f"  {k:<10} {v}")
        print("\nResolved config:")
        print(OmegaConf.to_yaml(cfg))
        return 0

    seed_everything(int(cfg.seed))
    cache = StageCache(paths)
    written: set[str] = set()      # produced earlier in THIS run (e.g. master.parquet by label, then split)
    for r in rows:
        if r["action"] != "run":
            log.info("[%s] skipped (outputs exist, config hash %s)", r["stage"], r["hash"])
            continue
        st = BY_NAME[r["stage"]]
        log.info("=" * 60)
        log.info("[%s] START  %s", st.name, st.description)
        t0 = time.time()
        targets = [*st.outputs(paths), *st.extras(paths), paths.reports / f"stage_{st.name}.json"]
        archived = archive_from_cfg([p for p in targets if str(p) not in written], paths.root, st.name, cfg)
        written.update(str(p) for p in targets)
        rep = StageReport(st.name, paths.reports)
        if archived:
            rep.note(f"previous outputs archived to {archived}")
        st.func()(cfg, paths, rep)
        rep.save()
        cache.store(st.name, r["hash"], {"seconds": round(time.time() - t0, 2)})
        log.info("[%s] DONE in %.1fs", st.name, time.time() - t0)
    return 0
