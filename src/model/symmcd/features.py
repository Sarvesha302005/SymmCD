"""Featurize master.parquet rows into the SymmCD representation (parallel, cached)."""
from __future__ import annotations

import pickle
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from src.data.io import read_table
from src.model.symmcd.symmetry import featurize
from src.model.symmcd.vocab import WyckoffVocab
from src.utils.logging import get_logger

log = get_logger("features")

META_COLS = ["id", "source", "label_source", "nsites", "split", "is_cathode", "weight", "working_ion",
             "voltage", "capacity", "e_hull", "e_hull_charged", "delta_vol", "formula", "chemsys",
             "spacegroup", "crystal_system", "use_source_token"]
STRUCT_COLS = ["lattice", "frac_coords", "atomic_numbers"]


def _featurize_chunk(rows: list[dict], symprec: float, max_asym: int) -> list[dict | None]:
    out = []
    for r in rows:
        try:
            sc = featurize(np.asarray(r["lattice"]).reshape(3, 3), np.asarray(r["frac_coords"]).reshape(-1, 3),
                           np.asarray(r["atomic_numbers"]), symprec=symprec)
        except Exception:
            sc = None
        if sc is None or len(sc.species) > max_asym:
            out.append(None)
            continue
        out.append({"sg": sc.sg, "params": sc.params.astype(np.float32), "species": sc.species.astype(np.int16),
                    "frac": sc.frac.astype(np.float32), "wy_keys": sc.wyckoff, "n_conv": sc.n_conv_sites})
    return out


def build_features(master_path: Path, out_path: Path, fcfg, workers: int, rep=None) -> dict:
    """master -> {"records": [...], "vocab": json}. Records carry row metadata for filtering."""
    table = read_table(master_path)
    keep = table.column("nsites").to_numpy() <= int(fcfg.max_nsites)
    idx = np.nonzero(keep)[0]
    meta = table.select([c for c in META_COLS if c in table.column_names]).take(idx).to_pylist()
    rows = table.select(STRUCT_COLS).take(idx).to_pylist()
    chunks = [rows[i : i + int(fcfg.chunk_size)] for i in range(0, len(rows), int(fcfg.chunk_size))]
    fn = partial(_featurize_chunk, symprec=float(fcfg.symprec), max_asym=int(fcfg.max_asym_sites))
    if workers > 1 and len(chunks) > 1:
        with get_context("spawn").Pool(workers) as pool:
            res = pool.map(fn, chunks)
    else:
        res = [fn(c) for c in chunks]
    feats = [f for part in res for f in part]

    vocab = WyckoffVocab()
    records = []
    n_fail = 0
    for m, f in zip(meta, feats):
        if f is None:
            n_fail += 1
            continue
        f["wyckoff"] = np.array([vocab.add(k) for k in f.pop("wy_keys")], dtype=np.int32)
        f.update(m)
        records.append(f)
    if rep is not None:
        rep.filt("featurize (nsites cap, spglib, asym-site cap)", len(table), len(records))
        rep.count("wyckoff_vocab_size", len(vocab))
        rep.count("featurize_failures", n_fail)
    payload = {"records": records, "vocab": vocab.to_json()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out_path)
    return payload


def load_features(path: Path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)
