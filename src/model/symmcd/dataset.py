"""Torch dataset over featurized crystals (fixed K asymmetric-unit slots, NULL padded)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import Dataset

from src.model.symmcd.geometry import params_to_k
from src.model.symmcd.vocab import SPECIES_NULL, WY_NULL, IonVocab, z_to_tok

# condition slots (order matters; shared by dataset, encoder and sampler)
COND_FIELDS = ["ion", "voltage", "capacity", "e_hull", "delta_vol", "source"]
SOURCE_INDEX = {"lemat_dft": 0, "egnome_ml": 1}


def lattice_k(rec: dict) -> np.ndarray:
    """k-vector of a featurized record (cached on the record; see geometry.py)."""
    if "lat_k" not in rec:
        rec["lat_k"] = params_to_k(rec["params"]).astype(np.float32)
    return rec["lat_k"]


def lattice_stats(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    ks = np.stack([lattice_k(r) for r in records])
    mean = ks.mean(0)
    std = ks.std(0)
    std = np.where(std < 1e-3, 1.0, std)  # components fixed by symmetry in every row (e.g. all-cubic subsets)
    return mean.astype(np.float32), std.astype(np.float32)


def _isnum(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def condition_vector(rec: dict, ion_vocab: IonVocab, use_cathode_conds: bool, use_source_token: bool):
    vals = np.zeros(len(COND_FIELDS), dtype=np.float32)
    pres = np.zeros(len(COND_FIELDS), dtype=bool)
    if use_cathode_conds and rec.get("is_cathode"):
        if rec.get("working_ion"):
            vals[0], pres[0] = ion_vocab(rec["working_ion"]), True
        for i, k in [(1, "voltage"), (2, "capacity"), (4, "delta_vol")]:
            if _isnum(rec.get(k)):
                vals[i], pres[i] = float(rec[k]), True
    if _isnum(rec.get("e_hull")):
        vals[3], pres[3] = float(rec["e_hull"]), True
    src = rec.get("label_source") or rec.get("source")
    if use_source_token and src in SOURCE_INDEX:
        vals[5], pres[5] = SOURCE_INDEX[src], True
    return vals, pres


class CrystalDataset(Dataset):
    def __init__(self, records: list[dict], K: int, ion_vocab: IonVocab, use_cathode_conds: bool,
                 use_source_token: bool, seed: int = 0):
        self.records = records
        self.K = K
        self.ion_vocab = ion_vocab
        self.use_cathode_conds = use_cathode_conds
        self.use_source_token = use_source_token
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        n = len(r["species"])
        K = self.K
        species = np.full(K, SPECIES_NULL, dtype=np.int64)
        wy = np.full(K, WY_NULL, dtype=np.int64)
        frac = np.zeros((K, 3), dtype=np.float32)          # padding slots stay NULL: never in the graph or loss
        species[:n] = [z_to_tok(z) for z in r["species"]]
        wy[:n] = r["wyckoff"]
        frac[:n] = r["frac"]
        vals, pres = condition_vector(r, self.ion_vocab, self.use_cathode_conds, self.use_source_token)
        return {
            "species": torch.from_numpy(species), "wyckoff": torch.from_numpy(wy), "frac": torch.from_numpy(frac),
            "sg": torch.tensor(int(r["sg"])), "lattice": torch.from_numpy(lattice_k(r)),
            "n_sites": torch.tensor(n),
            "weight": torch.tensor(float(r.get("weight") or 1.0), dtype=torch.float32),
            "cond_values": torch.from_numpy(vals), "cond_present": torch.from_numpy(pres),
        }


def collate(batch: list[dict]) -> dict:
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}
