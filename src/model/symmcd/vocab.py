"""Token vocabularies: species (atomic numbers) and Wyckoff positions."""
from __future__ import annotations

import json

import numpy as np

from src.model.symmcd.symmetry import N_SPACEGROUPS, WyckoffKey, projection_from, sg_ops

# species: 0 = NULL (empty asymmetric-unit slot), 1 = MASK, Z + 1 for Z in 1..103
SPECIES_NULL, SPECIES_MASK = 0, 1
MAX_Z = 103
N_SPECIES = MAX_Z + 2
# wyckoff: 0 = NULL, 1 = MASK, tokens from 2
WY_NULL, WY_MASK = 0, 1


def z_to_tok(z: int) -> int:
    return int(z) + 1


def tok_to_z(t: int) -> int:
    return int(t) - 1


class WyckoffVocab:
    def __init__(self, tokens: list[dict] | None = None):
        self.tokens: list[dict] = tokens or []
        self.index = {t["key"]: i + 2 for i, t in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens) + 2

    def add(self, k: WyckoffKey) -> int:
        key = k.token_key
        if key not in self.index:
            P, p = projection_from(k.stab, k.offsets, k.sg)
            n_ops = len(sg_ops(k.sg)[0])
            self.tokens.append({"key": key, "sg": k.sg, "letter": k.letter, "stab": list(k.stab),
                                "offsets": list(k.offsets), "P": P.reshape(-1).tolist(), "p": p.tolist(),
                                "mult": int(n_ops // max(len(k.stab), 1))})
            self.index[key] = len(self.tokens) + 1
        return self.index[key]

    def lookup(self, k: WyckoffKey) -> int | None:
        return self.index.get(k.token_key)

    def arrays(self) -> dict[str, np.ndarray]:
        """Per-token tables. ``mult`` = atoms per conventional cell; ``dof`` = free coordinates (0 = fixed point)."""
        V = len(self)
        P = np.tile(np.eye(3), (V, 1, 1)).astype(np.float32)
        p = np.zeros((V, 3), dtype=np.float32)
        sg = np.zeros(V, dtype=np.int64)
        mult = np.zeros(V, dtype=np.int64)
        dof = np.full(V, 3, dtype=np.int64)
        allowed = np.zeros((N_SPACEGROUPS + 1, V), dtype=bool)
        for i, t in enumerate(self.tokens):
            j = i + 2
            P[j] = np.asarray(t["P"]).reshape(3, 3)
            p[j] = t["p"]
            sg[j] = t["sg"]
            mult[j] = t["mult"]
            dof[j] = int(round(float(np.trace(P[j]))))       # rank of an idempotent projection
            allowed[t["sg"], j] = True
        sg_has = allowed[:, 2:].any(axis=1)
        return {"P": P, "p": p, "sg": sg, "mult": mult, "dof": dof, "allowed": allowed, "sg_has_tokens": sg_has}

    def to_json(self) -> str:
        return json.dumps({"tokens": self.tokens})

    @classmethod
    def from_json(cls, s: str) -> "WyckoffVocab":
        return cls(json.loads(s)["tokens"])


class IonVocab:
    """Working-ion condition vocabulary. Unknown ions map to the shared '<other>' index."""

    def __init__(self, ions: list[str]):
        self.ions = list(ions)
        self.index = {ion: i for i, ion in enumerate(self.ions)}
        self.other = len(self.ions)

    def __len__(self) -> int:
        return len(self.ions) + 1

    def __call__(self, ion) -> int:
        return self.index.get(str(ion), self.other)
