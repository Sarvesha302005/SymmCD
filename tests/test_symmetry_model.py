"""SymmCD representation round trip + model forward/backward/sampling on a tiny config."""
import numpy as np
import pytest
import torch

from src.model.symmcd.symmetry import (canonical_site, constrain_params, crystal_system, featurize, projection_from,
                                       stabilizer, to_structure)
from src.model.symmcd.vocab import WyckoffVocab


@pytest.mark.parametrize("name", ["LiCoO2", "LiFePO4", "LiMn2O4", "MgO"])
def test_featurize_roundtrip(structs, name):
    from pymatgen.analysis.structure_matcher import StructureMatcher

    s = structs[name]
    sc = featurize(s.lattice.matrix, s.frac_coords, s.atomic_numbers)
    assert sc is not None
    for x, k in zip(sc.frac, sc.wyckoff):
        P, p = projection_from(k.stab, k.offsets, k.sg)
        assert np.allclose(P @ x + p, x, atol=1e-6)            # representative lies on its subspace
        assert np.allclose(P @ P, P, atol=1e-9)                 # projection is idempotent
    out = to_structure(sc.sg, sc.params, sc.species, sc.frac)
    assert StructureMatcher().fit(s, out)


def test_projection_keeps_site_symmetry(structs):
    rng = np.random.default_rng(0)
    sc = featurize(*(lambda s: (s.lattice.matrix, s.frac_coords, s.atomic_numbers))(structs["LiMn2O4"]))
    for k in sc.wyckoff:
        P, p = projection_from(k.stab, k.offsets, k.sg)
        y = np.mod(P @ rng.random(3) + p, 1.0)
        assert set(k.stab) <= set(stabilizer(y, k.sg)[0])


def test_canonical_site_independent_of_orbit_member():
    x = np.array([0.388, 0.388, 0.388])
    a = canonical_site(x, 227)
    b = canonical_site(np.mod(-x + 0.25, 1.0), 227)
    assert a[1:] == b[1:]


def test_lattice_constraints():
    assert crystal_system(225) == "cubic" and crystal_system(166) == "trigonal" and crystal_system(14) == "monoclinic"
    p = constrain_params(np.array([4.0, 4.3, 5.0, 88.0, 91.0, 95.0]), 225)
    assert np.allclose(p, [4.0, 4.0, 4.0, 90, 90, 90])
    p = constrain_params(np.array([3.0, 3.1, 14.0, 89.0, 91.0, 118.0]), 166)
    assert np.allclose(p, [3.0, 3.0, 14.0, 90, 90, 120])


def _tiny_model(smoke_cfg, structs):
    from src.model.symmcd.dataset import CrystalDataset, collate, lattice_stats
    from src.model.symmcd.io import build_model
    from src.model.symmcd.vocab import IonVocab

    vocab = WyckoffVocab()
    recs = []
    for name, s in structs.items():
        sc = featurize(s.lattice.matrix, s.frac_coords, s.atomic_numbers)
        recs.append({"sg": sc.sg, "params": sc.params, "species": sc.species, "frac": sc.frac,
                     "wyckoff": np.array([vocab.add(k) for k in sc.wyckoff]), "weight": 1.0, "is_cathode": True,
                     "working_ion": "Li" if "Li" in name else None, "voltage": 3.9, "capacity": 150.0,
                     "e_hull": 0.0, "delta_vol": 0.02})
    m, sd = lattice_stats(recs)
    model = build_model(smoke_cfg.model, vocab, m, sd)
    ds = CrystalDataset(recs, int(smoke_cfg.model.max_asym_sites), IonVocab(list(smoke_cfg.model.ions)), True, False)
    return model, collate([ds[i] for i in range(len(ds))]), vocab


def test_model_loss_backward_and_sample(smoke_cfg, structs):
    torch.manual_seed(0)
    model, batch, vocab = _tiny_model(smoke_cfg, structs)
    loss, stats = model.loss(batch, 0.15, 0.05, smoke_cfg.train.common.loss_weights)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert set(stats) >= {"sg", "wyckoff", "species", "coords", "lattice"}

    from src.infer.generate import condition_tensors

    model.eval()
    cv, cp = condition_tensors(model, 3, "Li", 3.6, 150.0, smoke_cfg.infer, False)
    out = model.sample(3, cv, cp, steps=3, guidance=2.0)
    assert len(out) == 3
    for o in out:
        assert 1 <= o["sg"] <= 230 and model.sg_has_tokens[o["sg"]]     # only space groups with known Wyckoff sites
        assert len(o["species"]) == len(o["frac"]) == len(o["wyckoff"])
        assert all(vocab.tokens[w - 2]["sg"] == o["sg"] for w in o["wyckoff"])   # Wyckoff tokens of that group


def test_vocab_json_roundtrip(structs):
    v = WyckoffVocab()
    s = structs["LiFePO4"]
    for k in featurize(s.lattice.matrix, s.frac_coords, s.atomic_numbers).wyckoff:
        v.add(k)
    v2 = WyckoffVocab.from_json(v.to_json())
    assert len(v2) == len(v) and v2.index == v.index
    a = v2.arrays()
    assert a["allowed"][62].sum() == len(v) - 2        # every real token of Pnma; NULL/MASK are never sampled
    got = sorted((t["letter"], int(a["mult"][v2.index[t["key"]]]), int(a["dof"][v2.index[t["key"]]]))
                 for t in v2.tokens)
    assert got == [("a", 4, 0), ("c", 4, 2), ("d", 8, 3)]   # LiFePO4: Li 4a, Fe/P/O 4c on mirrors, O 8d general


def test_cfg_helpers():
    from src.model.cfg import drop_conditions, guide

    pres = torch.ones(1000, 6, dtype=torch.bool)
    d = drop_conditions(pres, 0.15, 0.0)
    frac_all_dropped = (~d).all(1).float().mean().item()
    assert 0.1 < frac_all_dropped < 0.2
    c, u = torch.tensor([2.0]), torch.tensor([1.0])
    assert guide(c, u, 0.0) == u and guide(c, u, 1.0) == c and guide(c, u, 2.0) == torch.tensor([3.0])
