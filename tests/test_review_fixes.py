"""Regression tests for the fixes in docs/review_issues.md (IDs in each test name/docstring)."""
import numpy as np
import pytest
import torch

from src.model.symmcd.diffusion import CoordSchedule, mask_prob, wrap01, wrap_half
from src.model.symmcd.geometry import constraint_tables, k_to_matrix, matrix_to_params, params_to_k, project_k
from src.model.symmcd.symmetry import centering_count, featurize_with_reason


@pytest.fixture(scope="module")
def tiny(smoke_cfg, structs):
    from test_symmetry_model import _tiny_model

    torch.manual_seed(0)
    model, batch, vocab = _tiny_model(smoke_cfg, structs)
    return model, batch, vocab


def _uncond(n):
    from src.model.symmcd.dataset import COND_FIELDS

    return torch.zeros(n, len(COND_FIELDS)), torch.zeros(n, len(COND_FIELDS), dtype=torch.bool)


# ----------------------------------------------------------------------------- G1 bf16
def test_G1_loss_and_backward_under_bf16_autocast(tiny, smoke_cfg):
    model, batch, _ = tiny
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = model.loss(batch, 0.15, 0.05, smoke_cfg.train.common.loss_weights)
    loss.backward()
    assert torch.isfinite(loss)
    model.zero_grad(set_to_none=True)


# ----------------------------------------------------------------------------- G2 smooth cutoff
def test_G2_message_fades_out_at_cutoff():
    from src.model.symmcd.denoiser import InteractionLayer, envelope

    torch.manual_seed(0)
    layer = InteractionLayer(8, 4, 3).eval()
    h = torch.randn(2, 8)
    c = torch.randn(2, 3)
    e = torch.zeros(1, 4)
    lat_e = torch.randn(1, 8)
    dst, src = torch.tensor([0]), torch.tensor([1])
    cutoff = 6.0

    def out(d):
        env = envelope(torch.tensor([d]), cutoff)
        deg = torch.zeros(2).index_add_(0, dst, env)
        return layer(h, dst, src, e, lat_e, env, deg, c)[0]

    none = layer(h, dst[:0], src[:0], e[:0], lat_e[:0], torch.zeros(0), torch.zeros(2), c)[0]
    assert float((out(5.999) - none).abs().max()) < 1e-4          # no jump when the edge disappears
    assert float((out(3.0) - none).abs().max()) > 1e-3            # but a close neighbour matters


# ----------------------------------------------------------------------------- G3 graph reuse
def test_G3_guidance_builds_the_graph_once_per_network_step(tiny):
    model, _, _ = tiny
    model.eval()
    calls = []
    orig = model.net.graph
    model.net.graph = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        from src.infer.generate import condition_tensors

        cv, cp = condition_tensors(model, 2, "Li", 3.6, 150.0, model_cfg_infer(model), False)
        model.sample(2, cv, cp, steps=6, guidance=2.0)
    finally:
        model.net.graph = orig
    assert len(calls) == 6                                         # not 12: both CFG passes share it


def model_cfg_infer(model):
    from omegaconf import OmegaConf

    return OmegaConf.create({"hidden_e_hull": 0.0, "hidden_delta_vol": 0.02})


# ----------------------------------------------------------------------------- L1 lattice
@pytest.mark.parametrize("name", ["LiCoO2", "LiFePO4", "LiMn2O4", "MgO"])
def test_L1_k_vector_round_trip_and_constraints(structs, name):
    from src.model.symmcd.symmetry import featurize

    s = structs[name]
    sc = featurize(s.lattice.matrix, s.frac_coords, s.atomic_numbers)
    k = params_to_k(sc.params)
    tabs = {key: torch.from_numpy(v) for key, v in constraint_tables().items()}
    sg = torch.tensor([sc.sg])
    assert torch.allclose(project_k(torch.tensor([k]), sg, tabs), torch.tensor([k]), atol=1e-6)  # obeys its system
    back = matrix_to_params(k_to_matrix(torch.tensor([k], dtype=torch.float64)))[0].numpy()
    assert np.allclose(back, sc.params, atol=1e-6)


def test_L1_any_k_is_a_valid_cell_and_masks_keep_the_crystal_system():
    tabs = {key: torch.from_numpy(v) for key, v in constraint_tables().items()}
    torch.manual_seed(0)
    k = torch.randn(4000, 6, dtype=torch.float64) * 1.5
    assert bool((torch.det(k_to_matrix(k)) > 0).all())                         # never an impossible box
    for sg, check in [(225, lambda p: np.allclose(p[:, :3], p[:, :1], atol=1e-6) and np.allclose(p[:, 3:], 90)),
                      (194, lambda p: np.allclose(p[:, 0], p[:, 1]) and np.allclose(p[:, 3:], [90, 90, 120], atol=1e-5)),
                      (14, lambda p: np.allclose(p[:, 3], 90, atol=1e-5) and np.allclose(p[:, 5], 90, atol=1e-5))]:
        kk = project_k(k[:200], torch.full((200,), sg), {key: v.double() for key, v in tabs.items()})
        assert check(matrix_to_params(k_to_matrix(kk)).numpy())


# ----------------------------------------------------------------------------- L2 lattice sanity
def test_L2_lattice_check(cfg, structs):
    from pymatgen.core import Lattice, Structure

    from src.infer.screen import lattice_check

    lcfg = cfg.infer.screen.lattice
    for s in structs.values():
        assert lattice_check(s, lcfg) == (True, "ok")
    flat = Structure(Lattice.from_parameters(8, 8, 0.8, 90, 90, 90), ["Li"], [[0, 0, 0]])
    assert lattice_check(flat, lcfg)[1] in {"lattice_flat", "lattice_density"}
    sparse = Structure(Lattice.cubic(9.0), ["Li"], [[0, 0, 0]])
    assert lattice_check(sparse, lcfg) == (False, "lattice_density")


# ----------------------------------------------------------------------------- C1 corrector
def test_C1_corrector_adds_a_network_pass_per_step(tiny):
    model, _, _ = tiny
    model.eval()
    calls = []
    orig = model.net.graph
    model.net.graph = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        model.sample(2, *_uncond(2), steps=5, guidance=0.0, corrector_step_lr=1e-5)
    finally:
        model.net.graph = orig
    assert len(calls) == 5 + 4                                    # predictor every step, corrector except the last


# ----------------------------------------------------------------------------- C2 target scale
def test_C2_normalized_coordinate_target_has_unit_scale_at_every_sigma():
    cs = CoordSchedule(0.005, 0.5)
    torch.manual_seed(0)
    for s in [0.005, 0.05, 0.2, 0.3, 0.5]:
        x0 = torch.rand(200_000, dtype=torch.float64)
        sig = torch.full_like(x0, s)
        xt = wrap01(x0 + s * torch.randn_like(x0))
        tgt = cs.eps_target(wrap_half(xt - x0), sig) / cs.eps_norm(sig)
        assert abs(float(tgt.std()) - 1.0) < 0.02, s


# ----------------------------------------------------------------------------- C3 early unmasking
def test_C3_all_wyckoff_tokens_decided_by_unmask_end_t(tiny):
    model, _, _ = tiny
    model.eval()
    end_t = model.unmask_end_t
    assert float(mask_prob(torch.tensor(end_t), end_t)) == 0.0 and float(mask_prob(torch.tensor(1.0), end_t)) == 1.0
    seen = []
    orig = model._forward

    def spy(sp, wy, x, z, sg, t, cv, cp, **kw):
        seen.append((float(t[0]), bool(((wy == 1)).any())))
        return orig(sp, wy, x, z, sg, t, cv, cp, **kw)

    model._forward = spy
    try:
        model.sample(3, *_uncond(3), steps=10, guidance=0.0)
    finally:
        model._forward = orig
    assert not any(masked for t, masked in seen if t < end_t - 1e-6)   # no Wyckoff MASK left below end_t


# ----------------------------------------------------------------------------- D1, D2, D3, E1 sampler
def test_D1_D2_samples_respect_atom_budget_and_fixed_points(tiny):
    model, _, _ = tiny
    model.eval()
    torch.manual_seed(1)
    budget = 6
    out = model.sample(16, *_uncond(16), steps=4, guidance=0.0, max_primitive_atoms=budget)
    mult = model.wy_mult.numpy()
    dof = model.wy_dof.numpy()
    for o in out:
        assert len(o["species"]) == o["n_sites"] >= 1                     # explicit site count, never empty
        assert mult[o["wyckoff"]].sum() / centering_count(o["sg"]) <= budget
        fixed = [w for w in o["wyckoff"] if dof[w] == 0]
        assert len(fixed) == len(set(fixed))                              # no two atoms on the same fixed point


def test_D3_sg_override_and_E1_ion_enforcement(tiny):
    model, _, _ = tiny
    model.eval()
    sg = int(torch.nonzero(model.sg_has_tokens)[0])
    out = model.sample(6, *_uncond(6), steps=4, guidance=0.0, sg_override=sg, ion_z=3)
    assert all(o["sg"] == sg for o in out)
    assert all(3 in set(o["species"].tolist()) for o in out)              # Li present in every crystal
    with pytest.raises(ValueError):
        model.sample(1, *_uncond(1), steps=2, guidance=0.0, sg_override=2 if not model.sg_has_tokens[2] else 0)


def test_D1_padding_never_enters_the_graph(tiny, smoke_cfg):
    model, batch, _ = tiny
    seen = []
    orig = model.net.graph

    def spy(x, active, *a, **k):
        seen.append(active.clone())
        return orig(x, active, *a, **k)

    model.net.graph = spy
    try:
        model.loss(batch, 0.0, 0.0, smoke_cfg.train.common.loss_weights)
    finally:
        model.net.graph = orig
    assert torch.equal(seen[0], batch["species"] != 0)                    # active = real sites, masked or not


# ----------------------------------------------------------------------------- D5, D6 featurize
def test_D5_vocabulary_comes_from_training_rows_only(structs, smoke_cfg, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.model.symmcd.features import build_features
    from src.utils.chem import structure_to_arrays

    rows = []
    for name, split in [("LiCoO2", "train"), ("CoO2", "train"), ("LiFePO4", "heldout")]:
        s = structs[name]
        rows.append({"id": name, "split": split, "nsites": len(s), "is_cathode": True, **structure_to_arrays(s)})
    path = tmp_path / "master.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)

    class Rep:
        def __init__(self):
            self.counts = {}

        def filt(self, *a):
            pass

        def count(self, k, v):
            self.counts[k] = v

    rep = Rep()
    feats = build_features(path, tmp_path / "f.pkl", smoke_cfg.data.featurize, 1, rep)
    ids = {r["id"] for r in feats["records"]}
    assert ids == {"LiCoO2", "CoO2"}                                         # Pnma tokens unseen in train
    assert rep.counts["featurize_reason_wyckoff_token_not_in_train"] == 1
    from src.model.symmcd.vocab import WyckoffVocab

    assert {t["sg"] for t in WyckoffVocab.from_json(feats["vocab"]).tokens} == {166}


def test_D6_featurize_reports_reasons(structs):
    s = structs["LiCoO2"]
    sc, why = featurize_with_reason(s.lattice.matrix, s.frac_coords, s.atomic_numbers)
    assert sc is not None and why == "ok"


# ----------------------------------------------------------------------------- E4 verdict
def test_E4_verdict_cannot_be_won_by_answering_fewer_requests():
    import pandas as pd

    from src.eval.metrics import conditioning_beats_baseline, summarize_requests

    rows = []
    for i in range(10):     # conditional: answers 2/10 requests, very precisely; few usable hits
        rows.append({"method": "cond", "ion": "Li", "target_voltage": 3.5,
                     "achieved_voltage": 3.5 if i < 2 else float("nan"), "validity": 1.0, "sun_rate": 0.1,
                     "pass_all_rate": 0.01, "usable_hits_per_1000": 2.0, "ion_presence": 1.0, "sg_entropy": 1.0})
        rows.append({"method": "base", "ion": "Li", "target_voltage": 3.5,
                     "achieved_voltage": 3.65, "validity": 1.0, "sun_rate": 0.1,
                     "pass_all_rate": 0.05, "usable_hits_per_1000": 9.0, "ion_presence": 1.0, "sg_entropy": 1.0})
    summary = summarize_requests(pd.DataFrame(rows), 0.2, 0.5)
    v = conditioning_beats_baseline(summary, "cond", "base")
    assert v["lower_voltage_mae_secondary"] is True                         # the old MAE-only test would say "wins"
    assert v["beats"] is False and v["more_usable_hits"] is False
