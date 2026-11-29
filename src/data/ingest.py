"""Stage 1 (download): ingest LeMat-Bulk, LeMat-Bulk-DFT-Hull-All and Energy-GNoME into data/raw/.

Modes (cfg.data.source_mode):
  * ``hf``       : download from the Hugging Face Hub / Energy-GNoME archive (real run)
  * ``fixtures`` : copy the small synthetic fixtures from tests/fixtures (``--smoke``)

Nothing in this module is executed at import time; network access happens only
inside ``run`` when source_mode == "hf".
"""
from __future__ import annotations

import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.io import count_rows
from src.utils.logging import get_logger
from src.utils.paths import PROJECT_ROOT

log = get_logger("ingest")


# --------------------------------------------------------------------------- Energy-GNoME table
def _read_egnome_json(f: Path, ecfg) -> pd.DataFrame:
    """One per-ion table of the real repository: data/final/cathodes/<type>/<ion>/candidates.json.

    The working ion, cathode type and CIF location are encoded in the path, not in the table
    (the official dashboard adds them the same way). json.load keeps ids as strings: pandas'
    read_json would turn an id such as "0000123456" into a number.
    """
    with open(f, encoding="utf-8") as fh:
        df = pd.DataFrame(json.load(fh))
    c = ecfg.columns
    ion_dir = f.parent
    df[c.working_ion] = ion_dir.name
    df[c.cathode_type] = ion_dir.parent.name
    df[c.file] = df[c.material_id].astype(str)
    df[c.folder_path] = str(ion_dir / ecfg.json_cif_subdir)     # absolute: root / abs == abs
    return df


def _resolve_cif(folder: Path, stem: str, exts) -> Path:
    """First existing <folder>/<stem><ext> (the real data uses .CIF; Linux is case-sensitive)."""
    for ext in exts:
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    return folder / f"{stem}{exts[0]}"


def load_egnome_table(egnome_dir: Path, ecfg) -> pd.DataFrame:
    """Read every Energy-GNoME cathode table under ``egnome_dir`` and standardize columns.

    Accepts the real layout (per-ion ``candidates.json``, ``json_glob``) and flat CSV tables with
    ``File`` / ``_folder_path`` columns (``csv_glob``, used by the in-repo fixtures).
    Returns snake_case columns (see cfg.data.egnome.columns) plus ``cif_path``.
    """
    egnome_dir = Path(egnome_dir)
    jfiles = sorted(egnome_dir.rglob(ecfg.json_glob)) if ecfg.get("json_glob") else []
    jfiles = [f for f in jfiles if ecfg.json_require_dir in f.parts]   # not perovskites/thermoelectrics
    cfiles = sorted(egnome_dir.rglob(ecfg.csv_glob)) if ecfg.get("csv_glob") else []
    if not jfiles and not cfiles:
        raise FileNotFoundError(f"no Energy-GNoME table ({ecfg.get('json_glob')} or {ecfg.get('csv_glob')}) "
                                f"under {egnome_dir}")
    parts = [_read_egnome_json(f, ecfg) for f in jfiles] + [pd.read_csv(f) for f in cfiles]
    df = pd.concat(parts, ignore_index=True)
    log.info("Energy-GNoME: %d rows from %d JSON + %d CSV tables", len(df), len(jfiles), len(cfiles))
    colmap = {v: k for k, v in dict(ecfg.columns).items()}
    missing = [v for v in colmap if v not in df.columns]
    if missing:
        log.warning("Energy-GNoME: expected columns missing: %s", missing)
    df = df.rename(columns=colmap)
    keep = [k for k in ecfg.columns if k in df.columns]
    out = df[keep].copy()
    root = egnome_dir / ecfg.cif_root
    exts = list(ecfg.cif_extensions)

    def _cif(r):
        folder = root / (r.get("folder_path") if isinstance(r.get("folder_path"), str) else "")
        return str(_resolve_cif(folder, str(r["file"]), exts))

    out["cif_path"] = [_cif(r) for r in out.to_dict("records")]
    return out.drop_duplicates(subset=["material_id", "working_ion"]).reset_index(drop=True)


# --------------------------------------------------------------------------- HF download
def _download_hf(repo: str, config: str | None, columns: list[str], out_dir: Path, dcfg) -> int:
    from datasets import load_dataset  # imported lazily: network only here

    out_dir.mkdir(parents=True, exist_ok=True)
    kw = dict(split="train", cache_dir=str(Path(dcfg.hf_cache_dir).expanduser()) if dcfg.hf_cache_dir else None)
    if dcfg.max_rows:
        return _stream_hf(repo, config, columns, out_dir, dcfg, kw)
    ds = load_dataset(repo, config, **kw) if config else load_dataset(repo, **kw)
    present = [c for c in columns if c in ds.column_names]
    missing = [c for c in columns if c not in ds.column_names]
    if missing:
        log.warning("%s: expected columns missing: %s", repo, missing)
    ds = ds.select_columns(present)
    n_shards = max(1, len(ds) // int(dcfg.rows_per_shard) + 1)
    for i in range(n_shards):
        shard = ds.shard(n_shards, i, contiguous=True)
        shard.to_parquet(str(out_dir / f"part-{i:05d}.parquet"))
        log.info("%s: wrote shard %d/%d (%d rows)", repo, i + 1, n_shards, len(shard))
    return len(ds)


def _stream_hf(repo: str, config: str | None, columns: list[str], out_dir: Path, dcfg, kw) -> int:
    """Partial download: stream only the first ``max_rows`` rows (nothing else is fetched)."""
    from datasets import load_dataset

    kw = {k: v for k, v in kw.items() if k != "cache_dir"}
    ds = load_dataset(repo, config, streaming=True, **kw) if config else load_dataset(repo, streaming=True, **kw)
    n_max, per = int(dcfg.max_rows), int(dcfg.rows_per_shard)
    buf, n, shard = [], 0, 0

    def flush():
        nonlocal buf, shard
        if buf:
            pq.write_table(pa.Table.from_pylist(buf), out_dir / f"part-{shard:05d}.parquet")
            log.info("%s: wrote streamed shard %d (%d rows)", repo, shard, len(buf))
            buf, shard = [], shard + 1

    for row in ds:
        if n == 0:
            missing = [c for c in columns if c not in row]
            if missing:
                log.warning("%s: expected columns missing: %s", repo, missing)
        buf.append({c: row[c] for c in columns if c in row})
        n += 1
        if len(buf) >= per:
            flush()
        if n >= n_max:
            break
    flush()
    return n


def _download_egnome(ecfg, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if ecfg.local_dir and Path(ecfg.local_dir).exists():
        log.info("Energy-GNoME: copying local copy %s", ecfg.local_dir)
        shutil.copytree(ecfg.local_dir, out_dir, dirs_exist_ok=True)
        return
    zpath = out_dir / "energy_gnome.zip"
    log.info("Energy-GNoME: downloading %s", ecfg.archive_url)
    urllib.request.urlretrieve(ecfg.archive_url, zpath)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(out_dir)
    zpath.unlink()


# --------------------------------------------------------------------------- fixtures
def _ingest_fixtures(fx_dir: Path, paths) -> None:
    bulk = [json.loads(line) for line in (fx_dir / "lemat_bulk.jsonl").read_text().splitlines() if line.strip()]
    paths.lemat_bulk_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(bulk), paths.lemat_bulk_dir / "part-00000.parquet")
    hull = pd.read_csv(fx_dir / "lemat_hull.csv")
    paths.lemat_hull_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(hull, preserve_index=False), paths.lemat_hull_dir / "part-00000.parquet")
    shutil.copytree(fx_dir / "egnome", paths.egnome_dir, dirs_exist_ok=True)


# --------------------------------------------------------------------------- stage
def run(cfg, paths, rep) -> None:
    d = cfg.data
    if d.source_mode == "fixtures":
        rep.note("source_mode=fixtures: copying synthetic fixtures (no network)")
        _ingest_fixtures(PROJECT_ROOT / d.fixtures_dir, paths)
    elif d.source_mode == "hf":
        _download_hf(d.lemat.bulk_repo, d.lemat.bulk_config, list(d.lemat.bulk_columns), paths.lemat_bulk_dir, d.download)
        _download_hf(d.lemat.hull_repo, d.lemat.hull_config, list(d.lemat.hull_columns), paths.lemat_hull_dir, d.download)
        _download_egnome(d.egnome, paths.egnome_dir)
    else:
        raise ValueError(f"unknown data.source_mode {d.source_mode}")

    n_bulk = count_rows(paths.lemat_bulk_dir)
    n_hull = count_rows(paths.lemat_hull_dir)
    eg = load_egnome_table(paths.egnome_dir, d.egnome)
    n_cif = int(sum(Path(p).exists() for p in eg["cif_path"]))
    rep.count("lemat_bulk_rows", n_bulk)
    rep.count("lemat_hull_rows", n_hull)
    rep.count("egnome_rows", len(eg))
    rep.count("egnome_cif_found", n_cif)
    per_ion = eg["working_ion"].value_counts().to_dict()
    rep.data["egnome_per_ion"] = per_ion
    lines = ["# Ingest", "", "| table | rows |", "|---|---|",
             f"| LeMat-Bulk ({d.lemat.bulk_config}) | {n_bulk} |", f"| LeMat-Bulk-DFT-Hull-All | {n_hull} |",
             f"| Energy-GNoME cathodes | {len(eg)} (CIFs found: {n_cif}) |", "", "## Energy-GNoME per working ion", "",
             "| ion | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in per_ion.items()]
    (paths.reports / "ingest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
