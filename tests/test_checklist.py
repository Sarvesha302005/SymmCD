"""Checks named in the readiness checklist (docs/model_architecture.html) that had no test of their own.

Each test name carries the checklist item id.
"""
import numpy as np
import pytest
import torch

from src.model.symmcd.dataset import COND_FIELDS


@pytest.fixture(scope="module")
def tiny(smoke_cfg, structs):
    from test_symmetry_model import _tiny_model

    torch.manual_seed(0)
    model, batch, vocab = _tiny_model(smoke_cfg, structs)
    return model, batch, vocab


def _inputs(model, batch, seed=0):
    """Fixed noisy inputs for one network call."""
    g = torch.Generator().manual_seed(seed)
    B = batch["species"].shape[0]
    t = torch.full((B,), 0.5)
    z = torch.randn(B, 6, generator=g) * model.tab_free[batch["sg"]]
    return batch["species"], batch["wyckoff"], batch["frac"], z, batch["sg"], t


# ----------------------------------------------------------------------------- c6
def test_c6_noisy_licoo2_is_idealised_to_r3m(cfg, structs):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from src.data.clean import standardize

    s = structs["LiCoO2"].copy()
    rng = np.random.default_rng(0)
    for i in range(len(s)):
        s.translate_sites([i], rng.normal(0, 0.01, 3), frac_coords=False)   # ~0.01 Å noise
    assert SpacegroupAnalyzer(s, symprec=1e-4).get_space_group_number() != 166   # noisy: not exactly R-3m
    ps, sg = standardize(s, float(cfg.data.clean.symprec))
    assert sg == 166
    # idealised: exactly R-3m even at a very tight tolerance
    assert SpacegroupAnalyzer(ps, symprec=1e-5).get_space_group_number() == 166
    conv = SpacegroupAnalyzer(ps, symprec=1e-5).get_conventional_standard_structure()
    for site in conv:
        if site.specie.symbol == "O":            # O on 6c (0, 0, z) and its centring copies (+1/3, +2/3)
            xy = np.mod(site.frac_coords[:2] * 3, 1.0)
            assert np.allclose(np.minimum(xy, 1 - xy), 0, atol=1e-6)


# ----------------------------------------------------------------------------- d2
def test_d2_hull_join_counts_unmatched(tmp_path, smoke_cfg):
    from omegaconf import OmegaConf

    from src.data import clean, ingest
    from src.utils.logging import StageReport
    from src.utils.paths import Paths

    cfg = OmegaConf.merge(smoke_cfg, {"paths": {"root": str(tmp_path)}})
    paths = Paths.from_cfg(cfg).ensure()
    ingest.run(cfg, paths, StageReport("download", paths.reports))
    rep = StageReport("clean", paths.reports)
    clean.run(cfg, paths, rep)
    c = rep.data["counts"]
    assert c["hull_matched"] + c["hull_unmatched"] == rep.data["filters"]["lemat_clean_total"]["in"]
    assert any("Hull-All join" in n for n in rep.data["notes"])


# ----------------------------------------------------------------------------- v1
def _pair_rows(structs, u_d, u_c):
    rows = []
    for rid, name, x, u in [("d", "LiCoO2", 1.0, u_d), ("c", "CoO2", 0.0, u_c)]:
        s = structs[name]
        rows.append({"id": rid, "x": x, "u_setting": u, "lattice": s.lattice.matrix.tolist(),
                     "frac_coords": s.frac_coords.tolist(), "atomic_numbers": list(s.atomic_numbers)})
    return rows


def test_v1_mixed_u_setting_pair_is_rejected(cfg, structs):
    from src.data.voltage_mining import _pair_group

    mcfg = cfg.data.mining
    assert _pair_group(("Li", _pair_rows(structs, "GGA+U", "GGA+U")), mcfg) == [("d", "c")]
    assert _pair_group(("Li", _pair_rows(structs, "GGA+U", "GGA")), mcfg) == []


# ----------------------------------------------------------------------------- w3
def test_w3_zero_weight_row_has_no_effect_on_gradients(tiny, smoke_cfg):
    model, batch, _ = tiny
    model.train()
    lw = smoke_cfg.train.common.loss_weights

    def grads(b):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        loss, _ = model.loss(b, 0.0, 0.0, lw)
        loss.backward()
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone()

    w = batch["weight"].clone()
    w[0] = 0.0
    g_zero = grads({**batch, "weight": w})
    # same batch with row 0 replaced by a different crystal: still no effect when its weight is 0
    alt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    for k in ("species", "wyckoff", "frac", "lattice", "sg", "n_sites"):
        if k in alt and torch.is_tensor(alt[k]):
            alt[k][0] = batch[k][1]
    alt["weight"] = w
    g_alt = grads(alt)
    model.zero_grad(set_to_none=True)
    assert torch.allclose(g_zero, g_alt, atol=1e-6)


# ----------------------------------------------------------------------------- g11
def test_g11_unknown_ion_maps_to_other_and_samples(tiny, smoke_cfg):
    from src.infer.generate import condition_tensors

    model, _, _ = tiny
    iv = model.ion_vocab
    assert iv("Li") != iv.other and iv("Sr") == iv.other and iv("Xx") == iv.other
    model.eval()
    cv, cp = condition_tensors(model, 2, "Sr", 2.5, 100.0, smoke_cfg.infer, False)
    assert int(cv[0, 0]) == iv.other
    out = model.sample(2, cv, cp, steps=2, guidance=2.0)
    assert len(out) == 2


# ----------------------------------------------------------------------------- n7
def test_n7_film_is_identity_at_initialisation(smoke_cfg, structs):
    from test_symmetry_model import _tiny_model

    from src.model.conditioning import FiLM

    torch.manual_seed(0)
    model, batch, _ = _tiny_model(smoke_cfg, structs)
    model.eval()
    films = [m for m in model.modules() if isinstance(m, FiLM)]
    assert len(films) == int(smoke_cfg.model.layers) + 1          # input + one per layer
    assert all(float(f.lin.weight.abs().sum() + f.lin.bias.abs().sum()) == 0.0 for f in films)

    sp, wy, x, z, sg, t = _inputs(model, batch)
    B = sp.shape[0]
    with torch.no_grad():
        cond = model._forward(sp, wy, x, z, sg, t, batch["cond_values"], batch["cond_present"])
        unc = model._forward(sp, wy, x, z, sg, t, torch.zeros(B, len(COND_FIELDS)),
                             torch.zeros(B, len(COND_FIELDS), dtype=torch.bool))
    # site outputs are reached only through FiLM, so they ignore the condition at init.
    # (the lattice head also reads the condition vector directly, so it is not part of this check)
    for k in ("species", "wyckoff", "coords"):
        assert torch.allclose(cond[k], unc[k], atol=1e-6), k


# ----------------------------------------------------------------------------- k1
def test_k1_measured_condition_drop_rates():
    from src.model.cfg import drop_conditions

    torch.manual_seed(0)
    n, f = 200_000, len(COND_FIELDS)
    d = drop_conditions(torch.ones(n, f, dtype=torch.bool), 0.15, 0.05)
    all_dropped = float((~d).all(1).float().mean())
    assert all_dropped == pytest.approx(0.15 + 0.85 * 0.05 ** f, abs=0.005)
    kept_rows = d.any(1)
    per_field = (~d[kept_rows]).float().mean(0)                   # extra per-field drop among kept rows
    assert torch.allclose(per_field, torch.full((f,), 0.05), atol=0.005)


# ----------------------------------------------------------------------------- f6 / f7
def test_f6_f7_token_masks(tiny):
    model, _, _ = tiny
    torch.manual_seed(0)
    B, K = 4000, 8
    real = torch.rand(B, K) < 0.8
    t = torch.rand(B)
    m_wy, m_sp = model.token_masks(t, real)
    assert not (m_wy & ~real).any() and not (m_sp & ~real).any()   # padding never masked
    assert not (m_wy & ~m_sp).any()                                 # element hidden whenever Wyckoff is
    low = t < float(model.unmask_end_t)
    assert not m_wy[low].any()                                      # no Wyckoff label hidden below t = 0.3


# ----------------------------------------------------------------------------- x1
def test_x1_degenerate_cell_is_rejected_without_niggli(cfg):
    """48 atoms in ~1 Å^3 on a skewed cell: rejected on density, before any lattice reduction."""
    from pymatgen.core import Lattice, Structure

    from src.infer.screen import lattice_check

    lat = Lattice([[40.0, 0, 0], [39.9, 0.05, 0], [0, 0, 0.0005]])
    s = Structure(lat, ["O"] * 48, np.random.default_rng(0).random((48, 3)))
    assert lattice_check(s, cfg.infer.screen.lattice) == (False, "lattice_density")


def test_x1_skewed_cells_never_reach_an_unbounded_niggli_search(cfg):
    """A sheared normal cell still passes (LLL undoes the shear); a cell whose lattice search would be
    huge is rejected as degenerate instead of crashing inside pymatgen."""
    from omegaconf import OmegaConf
    from pymatgen.core import Lattice, Structure

    from src.infer.screen import lattice_check

    rng = np.random.default_rng(0)
    sheared = Lattice([[10.0, 0, 0], [0, 10.0, 0], [3000.0, 2000.0, 10.0]])     # = 10 Å cube, badly sheared
    s = Structure(sheared, ["O"] * 50, rng.random((50, 3)))
    assert lattice_check(s, cfg.infer.screen.lattice) == (True, "ok")

    loose = OmegaConf.merge(cfg.infer.screen.lattice, {"max_vol_per_atom": 1.0e4})
    needle = Structure(Lattice([[2000.0, 0, 0], [0, 2000.0, 0], [0, 0, 0.05]]), ["O"] * 48, rng.random((48, 3)))
    assert lattice_check(needle, loose) == (False, "lattice_degenerate")


# ----------------------------------------------------------------------------- x4
def test_x4_known_stable_compound_is_on_the_hull(tmp_path):
    import pandas as pd
    from pymatgen.core import Lattice, Structure

    from src.infer.hull import HullReference

    rows = [("li", "Li", "Li", -1.90), ("o", "O2", "O", -4.95), ("li2o", "Li2O", "Li-O", -4.80),
            ("li2o2", "Li2O2", "Li-O", -4.40)]
    pd.DataFrame([{"id": i, "source": "lemat_dft", "formula": f, "chemsys": cs, "energy_per_atom": e}
                  for i, f, cs, e in rows]).to_parquet(tmp_path / "master.parquet")
    href = HullReference(tmp_path / "master.parquet", apply_correction=False)
    li2o = Structure(Lattice.cubic(4.61), ["Li"] * 8 + ["O"] * 4,
                     [[.25, .25, .25], [.75, .75, .25], [.75, .25, .75], [.25, .75, .75],
                      [.75, .75, .75], [.25, .25, .75], [.25, .75, .25], [.75, .25, .25],
                      [0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    assert href.e_above_hull(li2o, -4.80 * len(li2o)) == pytest.approx(0.0, abs=1e-6)
    assert href.e_above_hull(li2o, -4.70 * len(li2o)) == pytest.approx(0.10, abs=1e-6)


# ----------------------------------------------------------------------------- p6
def test_p6_seeded_sampling_and_training_are_reproducible(tiny, smoke_cfg):
    from src.infer.generate import condition_tensors
    from src.utils.chem import seed_everything

    model, batch, _ = tiny
    model.eval()
    cv, cp = condition_tensors(model, 3, "Li", 3.6, 150.0, smoke_cfg.infer, False)
    runs = [model.sample(3, cv, cp, steps=3, guidance=2.0, generator=torch.Generator().manual_seed(7))
            for _ in range(2)]
    for a, b in zip(*runs):
        assert a["sg"] == b["sg"] and list(a["species"]) == list(b["species"])
        assert np.array_equal(np.asarray(a["frac"]), np.asarray(b["frac"]))

    model.train()
    losses = []
    for _ in range(2):
        seed_everything(3)
        losses.append(float(model.loss(batch, 0.15, 0.05, smoke_cfg.train.common.loss_weights)[0]))
    assert losses[0] == losses[1]


# ----------------------------------------------------------------------------- t7
def test_t7_checkpoint_reload_and_sample(tiny, smoke_cfg, tmp_path):
    from src.infer.generate import condition_tensors
    from src.model.symmcd.io import load_checkpoint, save_checkpoint

    model, _, _ = tiny
    save_checkpoint(tmp_path / "m.pt", model, None, step=1)
    m2, ck = load_checkpoint(tmp_path / "m.pt")
    assert ck["model_cfg"]["hidden"] == int(smoke_cfg.model.hidden)            # settings stored inside
    for (k, a), b in zip(model.state_dict().items(), m2.state_dict().values()):
        assert torch.equal(a, b), k
    cv, cp = condition_tensors(m2, 2, "Li", 3.6, 150.0, smoke_cfg.infer, False)
    assert len(m2.sample(2, cv, cp, steps=2, guidance=2.0)) == 2
