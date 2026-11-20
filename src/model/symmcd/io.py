"""Model construction, checkpoint save/load and sample decoding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from src.model.symmcd.model import SymmCD
from src.model.symmcd.symmetry import to_structure
from src.model.symmcd.vocab import IonVocab, WyckoffVocab
from src.utils.chem import F_BLOCK, NOBLE_GASES


def allowed_atomic_numbers(mcfg) -> list[int]:
    from pymatgen.core import Element

    if mcfg.allowed_elements == "auto":
        out = []
        for z in range(1, int(mcfg.max_element_z) + 1):
            sym = Element.from_Z(z).symbol
            if sym in NOBLE_GASES or sym in F_BLOCK:
                continue
            out.append(z)
        return out
    return [Element(s).Z for s in mcfg.allowed_elements]


def build_model(mcfg, vocab: WyckoffVocab, lat_mean, lat_std) -> SymmCD:
    return SymmCD(mcfg, vocab, IonVocab(list(mcfg.ions)), lat_mean, lat_std, allowed_atomic_numbers(mcfg))


def save_checkpoint(path: Path, model: SymmCD, ema_state: dict | None, step: int, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(), "ema": ema_state, "step": step,
        "model_cfg": OmegaConf.to_container(model.mcfg, resolve=True),
        "vocab": model.vocab.to_json(),
        "lat_mean": model.lat_mean.cpu().numpy(), "lat_std": model.lat_std.cpu().numpy(),
        **(extra or {}),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device: str = "cpu", use_ema: bool = True) -> tuple[SymmCD, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    mcfg = OmegaConf.create(ck["model_cfg"])
    model = build_model(mcfg, WyckoffVocab.from_json(ck["vocab"]), ck["lat_mean"], ck["lat_std"])
    model.load_state_dict(ck["model"])
    if use_ema and ck.get("ema"):
        model.load_state_dict(ck["ema"], strict=False)
    return model.to(device).eval(), ck


def decode(sample: dict, max_atoms: int = 200):
    """Sampler dict -> pymatgen Structure, or None if empty / too large / degenerate."""
    if len(sample["species"]) == 0:
        return None
    try:
        s = to_structure(sample["sg"], sample["params"], sample["species"], sample["frac"])
    except Exception:
        return None
    if len(s) == 0 or len(s) > max_atoms or not np.isfinite(s.lattice.volume) or s.lattice.volume < 1.0:
        return None
    return s


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
