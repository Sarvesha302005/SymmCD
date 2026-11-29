"""Dedup, split and ranking logic."""
import numpy as np
import pandas as pd
import pytest

from src.data.merge import dedup_fingerprint
from src.data.split import assign_splits
from src.data.voltage_mining import select_best
from src.infer.rank import acceptance_flags, passes_all, rank_candidates


# --------------------------------------------------------------------------- dedup
def test_dedup_fingerprint_keeps_lowest_hull():
    df = pd.DataFrame({"id": ["a", "b", "c", "d"], "fingerprint": ["fp1", "fp1", None, "fp2"],
                       "dft_hull": [0.05, 0.01, 0.0, 0.0]})
    keep = dedup_fingerprint(df)
    assert keep.tolist() == [False, True, True, True]


def test_unique_mask_structure_matcher(structs):
    from pymatgen.analysis.structure_matcher import StructureMatcher

    from src.infer.screen import unique_mask

    a = structs["LiCoO2"]
    b = a.copy()
    b.perturb(0.01, min_distance=0.0)
    b.scale_lattice(a.volume * 1.02)
    mask = unique_mask([a, b, structs["MgO"], None], StructureMatcher())
    assert mask == [True, False, True, False]


def test_select_best_pair():
    p = pd.DataFrame({"discharged_id": ["d1", "d1", "d2"], "e_hull_charged": [0.05, 0.01, 0.0],
                      "x_discharged": [1.0, 1.0, 1.0], "x_charged": [0.0, 0.5, 0.0]})
    assert select_best(p).tolist() == [False, True, True]


# --------------------------------------------------------------------------- split
def test_split_deterministic_and_disjoint():
    keys = [f"sys{i % 300}" for i in range(3000)]
    s1 = assign_splits(keys, 0.1, 0.05, seed=42)
    s2 = assign_splits(keys, 0.1, 0.05, seed=42)
    assert (s1 == s2).all()
    df = pd.DataFrame({"k": keys, "s": s1})
    assert df.groupby("k")["s"].nunique().max() == 1          # no system in two splits
    frac = df.drop_duplicates("k")["s"].value_counts(normalize=True)
    assert 0.05 < frac["heldout"] < 0.16
    assert (assign_splits(keys, 0.1, 0.05, seed=7) != s1).any()


def test_split_framework_keeps_pairs_together():
    from src.utils.chem import framework_chemsys

    ions = ["Li", "Na"]
    keys = [framework_chemsys(e, ions) for e in (["Li", "Co", "O"], ["Co", "O"], ["Na", "Co", "O"])]
    s = assign_splits(keys, 0.5, 0.2, seed=1)
    assert len(set(s)) == 1


# --------------------------------------------------------------------------- ranking
def _cand(v, eh, **kw):
    base = dict(voltage=v, e_hull=eh, valid=True, unique=True, novel=True, stable=True, charged_stable=True,
                usable=True)
    return {**base, **kw}


def test_rank_by_voltage_then_ehull():
    cands = [_cand(3.0, 0.0, id=1), _cand(3.8, 0.02, id=2), _cand(3.65, 0.0, id=3), _cand(3.8, 0.01, id=4),
             _cand(3.6, 0.0, id=5, novel=False), _cand(None, 0.0, id=6)]
    r = rank_candidates(cands, 3.6)
    # |dV|: 0.05 (id3), then the 0.2 tie broken by E_hull (id4 < id2), then 0.6; id5 fails novelty, id6 has no V
    assert [c["id"] for c in r] == [3, 4, 2, 1]
    assert all(passes_all(c) for c in r)
    r2 = rank_candidates(cands, 3.6, require_all=False)
    assert r2[0]["id"] == 5


def test_acceptance_flags(cfg):
    s = cfg.infer.screen
    req = {"capacity": 150.0}
    good = dict(e_hull=0.01, e_hull_charged=0.05, capacity=160.0, delta_vol=0.03, path_dim=2)
    assert acceptance_flags(good, req, s) == {"stable": True, "charged_stable": True, "usable": True}
    assert not acceptance_flags({**good, "e_hull": 0.05}, req, s)["stable"]
    assert not acceptance_flags({**good, "e_hull_charged": 0.2}, req, s)["charged_stable"]
    assert not acceptance_flags({**good, "capacity": 100.0}, req, s)["usable"]
    assert not acceptance_flags({**good, "delta_vol": 0.06}, req, s)["usable"]
    assert not acceptance_flags({**good, "path_dim": 1}, req, s)["usable"]
    assert not acceptance_flags({**good, "e_hull": None}, req, s)["stable"]


def test_metrics():
    from src.eval.metrics import hit_rate, summarize_requests, voltage_bin, voltage_mae

    assert voltage_mae([3.5, np.nan], [3.6, 3.0]) == pytest.approx(0.1)
    assert hit_rate([3.5, np.nan, 4.0], [3.6, 3.0, 3.6], 0.2) == pytest.approx(1 / 3)
    assert voltage_bin(3.74, 0.5) == "[3.5,4.0)"
    df = pd.DataFrame({"method": ["c", "c", "b"], "ion": ["Li", "Na", "Li"], "target_voltage": [3.6, 3.0, 3.6],
                       "achieved_voltage": [3.5, np.nan, 2.0], "validity": [1.0, 1.0, 1.0],
                       "sun_rate": [0.2, 0.1, 0.1], "pass_all_rate": [0.1, 0.0, 0.0],
                       "usable_hits_per_1000": [4.0, 0.0, 1.0]})
    s = summarize_requests(df, 0.2, 0.5)
    assert s["c"]["per_ion"]["Li"]["hit_rate"] == 1.0 and s["c"]["overall"]["answered"] == 0.5
    from src.eval.metrics import conditioning_beats_baseline

    v = conditioning_beats_baseline(s, "c", "b", "Li")
    assert v["beats"] is True and v["more_usable_hits"] and v["hit_rate_not_worse"]
    assert v["lower_voltage_mae_secondary"] is True
