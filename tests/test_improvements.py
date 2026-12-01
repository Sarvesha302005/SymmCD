"""Tests for the robustness / training / evaluation improvements and the no-overwrite archive."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf


# ----------------------------------------------------------------------------- sampler lattice step
def test_ddim_lattice_step_cannot_run_away():
    """A network that answers |z| with an even larger noise (the observed feedback) must stay bounded."""
    from src.model.symmcd.model import Z0_CLIP, ddim_lattice_step

    ts = torch.linspace(0.999, 0.001, 500)                                   # the real 500-step sampler
    ab = lambda t: torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2      # noqa: E731
    z_new = z_old = torch.full((1, 6), 3.0)
    peak_new = peak_old = 0.0
    with torch.no_grad():
        for t, s in zip(ts[:-1], ts[1:]):
            ab_t, ab_s = ab(t).reshape(1, 1), ab(s).reshape(1, 1)
            z_new = ddim_lattice_step(z_new, 1.7 * z_new, ab_t, ab_s)
            eps = 1.7 * z_old                                                # the old update, for contrast
            z0 = ((z_old - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-Z0_CLIP, Z0_CLIP)
            z_old = ab_s.sqrt() * z0 + (1 - ab_s).sqrt() * eps
            peak_new = max(peak_new, float(z_new.abs().max()))
            peak_old = max(peak_old, float(z_old.abs().max()))
    assert peak_new <= max(3.0, Z0_CLIP) + 1e-4
    assert not math.isfinite(peak_old) or peak_old > 1e6                     # the bug it replaces


def test_ddim_lattice_step_handles_nan_noise():
    from src.model.symmcd.model import ddim_lattice_step

    z = ddim_lattice_step(torch.ones(2, 6), torch.full((2, 6), float("nan")), torch.tensor([[0.3]]),
                          torch.tensor([[0.5]]))
    assert torch.isfinite(z).all()


def test_image_offsets_survive_a_nonfinite_cell_in_the_batch():
    from src.model.symmcd.denoiser import image_offsets

    lat = torch.stack([torch.eye(3) * 4.0, torch.eye(3) * 1e30, torch.full((3, 3), float("nan"))])
    off = image_offsets(lat.float(), 6.0, 4)
    assert off.dtype == torch.float32 and off.shape[1] == 3 and torch.isfinite(off).all()


def test_decode_rejects_nonfinite_lattice():
    from src.model.symmcd.io import decode_with_reason

    s = {"sg": 1, "params": np.array([np.nan, 3, 3, 90, 90, 90]), "species": np.array([3]),
         "frac": np.zeros((1, 3))}
    assert decode_with_reason(s) == (None, "degenerate_cell")


# ----------------------------------------------------------------------------- MLIP sanity
def test_physical_relaxation_reasons(structs):
    from src.infer.mlip import physical_relaxation

    rcfg = OmegaConf.create({"energy_per_atom_range": [-20.0, 5.0], "volume_ratio_range": [0.5, 2.0]})
    s = structs["LiCoO2"]
    big = s.copy()
    big.scale_lattice(s.volume * 3)
    n = len(s)
    assert physical_relaxation(s, s, -6.0 * n, rcfg) == "ok"
    assert physical_relaxation(s, s, -1e8, rcfg) == "relax_energy_unphysical"
    assert physical_relaxation(s, big, -6.0 * n, rcfg) == "relax_volume_unphysical"
    assert physical_relaxation(s, None, None, rcfg) == "relax_failed"
    assert physical_relaxation(s, big, -1e8, OmegaConf.create({})) == "ok"      # limits are optional


def test_get_calculator_restores_default_dtype(monkeypatch):
    import src.infer.mlip as mlip

    def fake(name, device, model_id, dtype):
        torch.set_default_dtype(torch.float64)       # what MACE does on load
        return object()

    monkeypatch.setattr(mlip, "_get_calculator", fake)
    assert torch.get_default_dtype() == torch.float32
    mlip.get_calculator("mace_mp")
    assert torch.get_default_dtype() == torch.float32


def test_exploded_energy_is_not_stable_and_absurd_voltage_not_usable(cfg):
    from src.infer.rank import acceptance_flags, passes_all, rank_candidates

    s = cfg.infer.screen
    req = {"capacity": 100.0}
    good = {"e_hull": 0.01, "e_hull_charged": 0.05, "capacity": 150.0, "delta_vol": 0.02, "path_dim": 3, "voltage": 3.6}
    assert acceptance_flags(good, req, s) == {"stable": True, "charged_stable": True, "usable": True}
    assert not acceptance_flags({**good, "e_hull": -5e6}, req, s)["stable"]
    assert not acceptance_flags({**good, "e_hull_charged": -3.0}, req, s)["charged_stable"]
    assert not acceptance_flags({**good, "voltage": 9.67e10}, req, s)["usable"]
    flags = {"valid": True, "unique": True, "novel": True}
    c_ok = {**good, **flags, **acceptance_flags(good, req, s)}
    c_bad = {**good, **flags, "voltage": 3.6, "unphysical": True, "stable": True, "charged_stable": True,
             "usable": True}
    assert passes_all(c_ok) and rank_candidates([c_bad, c_ok], 3.6) == [c_ok]


# ----------------------------------------------------------------------------- archive
def test_archive_paths_copies_and_never_overwrites(tmp_path):
    from src.pipeline.archive import archive_paths

    (tmp_path / "ckpt").mkdir()
    f = tmp_path / "ckpt" / "symmcd_B.pt"
    f.write_text("v1")
    d1 = archive_paths([f, tmp_path / "missing.pt"], tmp_path, "train_b")
    f.write_text("v2")
    d2 = archive_paths([f], tmp_path, "train_b")
    assert d1 != d2
    assert (d1 / "ckpt" / "symmcd_B.pt").read_text() == "v1"
    assert (d2 / "ckpt" / "symmcd_B.pt").read_text() == "v2"
    assert f.read_text() == "v2"                                     # copied, not moved
    assert archive_paths([tmp_path / "missing.pt"], tmp_path, "x") is None
    assert archive_paths([f], tmp_path, "too_big", max_gb=1e-12) is None


def test_orchestrator_archives_outputs_before_a_rerun(tmp_path, smoke_cfg):
    from src.pipeline.orchestrator import run

    cfg = OmegaConf.merge(smoke_cfg, {"paths": {"root": str(tmp_path)}})
    run(cfg, ["download"], set())
    assert not (tmp_path / "archive").exists()                       # first run: nothing to keep
    run(cfg, ["download"], {"download"})
    arch = list((tmp_path / "archive").glob("*_download"))
    assert len(arch) == 1 and (arch[0] / "reports" / "ingest.md").exists()
    assert (arch[0] / "data" / "raw" / "lemat_bulk").is_dir()


# ----------------------------------------------------------------------------- training helpers
def test_ema_warmup_tracks_a_short_fine_tune():
    from src.train.common import EMA

    m = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.zeros_(m.weight)
    plain, warm = EMA(m, 0.999), EMA(m, 0.999, warmup=True)
    with torch.no_grad():
        m.weight.fill_(1.0)                                          # the "fine-tuned" weights
    for _ in range(100):
        plain.update(m)
        warm.update(m)
    assert plain.shadow["weight"].mean() < 0.1                       # still ~90% the starting weights
    assert warm.shadow["weight"].mean() > 0.9
    assert warm.current_decay() < 0.999


def test_adjust_records_filters_and_weights():
    from src.train.common import adjust_records

    recs = [{"e_hull": 0.0, "formula": "LiCoO2", "working_ion": "Li", "source": "lemat_dft", "weight": 1.0},
            {"e_hull": 0.3, "formula": "NaCoO2", "working_ion": "Na", "source": "egnome_ml", "weight": 0.5},
            {"e_hull": 0.05, "formula": "LiCo", "working_ion": "Li", "source": "lemat_dft", "weight": 1.0}]
    assert adjust_records(recs, {}) is recs                          # nothing set: untouched
    out = adjust_records(recs, {"max_e_hull": 0.1, "require_charge_balanced": True, "ion_weights": {"Li": 2.0},
                                "source_weights": {"lemat_dft": 1.5}})
    assert [r["formula"] for r in out] == ["LiCoO2"] and out[0]["weight"] == pytest.approx(3.0)
    tau = adjust_records(recs, {"stability_tau": 0.1})
    assert tau[1]["weight"] == pytest.approx(0.5 * math.exp(-3.0))
    assert recs[0]["weight"] == 1.0                                  # inputs not modified


# ----------------------------------------------------------------------------- evaluation statistics
def test_sign_test_and_bootstrap():
    from src.eval.metrics import bootstrap_ci, sign_test_p

    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == pytest.approx(1.0)
    assert sign_test_p(10, 0) == pytest.approx(2 / 1024)
    lo, hi = bootstrap_ci(np.ones(50))
    assert lo == hi == 1.0


def test_relaxed_voltage_stats_ignore_unphysical(cfg):
    from src.eval.metrics import relaxed_voltage_stats

    recs = [{"voltage": 3.5}, {"voltage": 3.9}, {"voltage": 1e10}, {"voltage": 3.6, "unphysical": True},
            {"voltage": None}]
    st = relaxed_voltage_stats(recs, 3.6, cfg.infer.screen)
    assert st["n_with_voltage"] == 2 and st["n_unphysical"] == 2
    assert st["v_err_relaxed"] == pytest.approx(0.2)


def test_paired_comparison():
    import pandas as pd

    from src.eval.metrics import paired_comparison

    rows = []
    for i in range(6):
        base = dict(ion="Li", target_voltage=3.0 + 0.1 * i, target_capacity=150.0, n_unphysical=0,
                    v_err_relaxed=1.0)
        rows.append({**base, "method": "conditional", "usable_hits_per_1000": 2.0 if i < 4 else 0.0,
                     "achieved_voltage": 3.0 + 0.1 * i})
        rows.append({**base, "method": "baseline", "usable_hits_per_1000": 0.0 if i < 4 else 2.0,
                     "achieved_voltage": 3.3})
    rows.append({**rows[0], "method": "conditional", "target_voltage": 9.9})   # unpaired request: ignored
    p = paired_comparison(pd.DataFrame(rows), "conditional", "baseline")
    assert (p["n_pairs"], p["wins"], p["losses"], p["ties"]) == (6, 4, 2, 0)
    assert p["corr_cond"] == pytest.approx(1.0)
    assert paired_comparison(pd.DataFrame(rows), "conditional", "baseline", "Na") is None


# ----------------------------------------------------------------------------- integration (fixtures, CPU)
@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory, smoke_cfg):
    """Whole smoke pipeline once into a private folder."""
    from src.pipeline.orchestrator import run
    from src.pipeline.stages import STAGE_NAMES

    root = tmp_path_factory.mktemp("smoke_root")
    cfg = OmegaConf.merge(smoke_cfg, {"paths": {"root": str(root)}})
    run(cfg, STAGE_NAMES, set())
    return cfg


def test_training_writes_best_checkpoint_and_cleans_resume_file(smoke_run):
    from src.utils.paths import Paths

    p = Paths.from_cfg(smoke_run)
    assert p.ckpt_b.exists() and (p.ckpt / "symmcd_B_best.pt").exists()
    assert not p.ckpt_b.with_suffix(".resume.pt").exists()


def test_resume_after_an_interruption(smoke_run, monkeypatch):
    from src.model.symmcd.features import load_features
    from src.model.symmcd.io import load_checkpoint
    from src.model.symmcd.model import SymmCD
    from src.train.common import split_records, train_loop
    from src.utils.logging import StageReport
    from src.utils.paths import Paths

    p = Paths.from_cfg(smoke_run)
    cfg = OmegaConf.merge(smoke_run, {"train": {"b": {"max_steps": 4}, "common": {"ckpt_every": 1}}})
    train, val = split_records(load_features(p.features)["records"], lambda r: True)
    out = p.ckpt / "resume_test.pt"
    real_loss, calls = SymmCD.loss, {"n": 0}

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated node failure")
        return real_loss(self, *a, **k)

    model, _ = load_checkpoint(p.ckpt_a)
    monkeypatch.setattr(SymmCD, "loss", flaky)
    with pytest.raises(RuntimeError, match="node failure"):
        train_loop(model, train, val, cfg, cfg.train.b, out, StageReport("t", p.reports), False, "resume_test")
    assert out.with_suffix(".resume.pt").exists()
    monkeypatch.setattr(SymmCD, "loss", real_loss)
    model, _ = load_checkpoint(p.ckpt_a)
    rep = StageReport("t", p.reports)
    train_loop(model, train, val, cfg, cfg.train.b, out, rep, False, "resume_test")
    # loss calls: step 1 (train), step 1 (validation), step 2 (train) -> fails; last resume save was step 1
    assert any("resumed from" in n and n.endswith("at step 1") for n in rep.data["notes"]), rep.data["notes"]
    assert rep.data["counts"]["resume_test_steps"] == 4
    assert not out.with_suffix(".resume.pt").exists()


def test_enrich_regime_a_writes_a_new_checkpoint_and_b_can_start_from_it(smoke_run):
    import hashlib

    from src.pipeline.orchestrator import run
    from src.train.enrich_a import run as enrich
    from src.utils.logging import StageReport
    from src.utils.paths import Paths

    p = Paths.from_cfg(smoke_run)
    digest = lambda f: hashlib.sha1(f.read_bytes()).hexdigest()       # noqa: E731
    a_before = digest(p.ckpt_a)
    cfg = OmegaConf.merge(smoke_run, {"train": {"enrich": {"max_e_hull": None}}})
    enrich(cfg, p, StageReport("enrich_a", p.reports))
    out = p.ckpt / "symmcd_A_enriched.pt"
    assert out.exists() and digest(p.ckpt_a) == a_before                # original Regime A untouched
    enrich(cfg, p, StageReport("enrich_a", p.reports))                  # second run archives the first
    assert list((p.root / "archive").glob("*_enrich_a/ckpt/symmcd_A_enriched.pt"))
    b_old = digest(p.ckpt_b)
    cfg_b = OmegaConf.merge(cfg, {"train": {"b": {"init_ckpt": "ckpt/symmcd_A_enriched.pt"}}})
    run(cfg_b, ["train_b"], {"train_b"})
    assert any(digest(f) == b_old for f in (p.root / "archive").glob("*_train_b/ckpt/symmcd_B.pt"))
    with pytest.raises(ValueError):
        enrich(OmegaConf.merge(cfg, {"train": {"enrich": {"out_name": "symmcd_A.pt"}}}), p,
               StageReport("enrich_a", p.reports))


def test_tuning_writes_a_new_table(smoke_run):
    from src.eval.tune import run as tune
    from src.utils.paths import Paths

    p = Paths.from_cfg(smoke_run)
    out = tune(smoke_run, p)
    assert len(out) == 2 and {"guidance", "temperature", "usable_hits_per_1000", "v_err_relaxed"} <= set(out.columns)
    assert list((p.reports / "tuning").glob("*.md"))


def test_eval_report_has_paired_section(smoke_run):
    from src.utils.paths import Paths

    p = Paths.from_cfg(smoke_run)
    md = (p.reports / "eval.md").read_text(encoding="utf-8")
    assert "Paired comparison" in md and "V err (all relaxed)" in md
    import pandas as pd

    df = pd.read_csv(p.reports / "eval_requests.csv")
    assert {"v_err_relaxed", "n_unphysical"} <= set(df.columns)
