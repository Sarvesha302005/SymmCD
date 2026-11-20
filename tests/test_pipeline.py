"""Orchestration: stage list, selection, caching hash, dry-run (no execution)."""
import pytest

from src.pipeline.orchestrator import plan, select_stages
from src.pipeline.stages import BY_NAME, STAGE_NAMES, stage_hash

EXPECTED = ["download", "energy_check", "clean", "merge", "voltage_mining", "label", "split", "counts",
            "train_a", "train_b", "evaluate"]


def test_stage_names():
    assert STAGE_NAMES == EXPECTED


def test_select_stages():
    assert select_stages() == EXPECTED
    assert select_stages("clean", "split") == ["clean", "merge", "voltage_mining", "label", "split"]
    assert select_stages(only=["evaluate", "counts"]) == ["counts", "evaluate"]
    with pytest.raises(ValueError):
        select_stages("split", "clean")
    with pytest.raises(ValueError):
        select_stages(only=["nope"])


def test_hash_changes_propagate(cfg):
    from omegaconf import OmegaConf

    h1 = {}
    for s in EXPECTED:
        h1[s] = stage_hash(BY_NAME[s], cfg, h1)
    cfg2 = OmegaConf.merge(cfg, {"data": {"clean": {"min_dist": 0.6}}})
    h2 = {}
    for s in EXPECTED:
        h2[s] = stage_hash(BY_NAME[s], cfg2, h2)
    assert h1["download"] == h2["download"] and h1["energy_check"] == h2["energy_check"]
    assert all(h1[s] != h2[s] for s in EXPECTED[2:])     # clean and everything downstream


def test_dry_run_plan_lists_all_stages(cfg, tmp_path):
    from omegaconf import OmegaConf

    c = OmegaConf.merge(cfg, {"paths": {"root": str(tmp_path)}})
    rows = plan(c, select_stages(), set())
    assert [r["stage"] for r in rows] == EXPECTED
    assert all(r["action"] == "run" for r in rows)


def test_dry_run_cli(capsys, tmp_path):
    import run_pipeline

    rc = run_pipeline.main(["--dry-run", f"paths.root={tmp_path}"])
    out = capsys.readouterr().out
    assert rc == 0
    for s in EXPECTED:
        assert s in out
    assert not any(tmp_path.iterdir())                    # dry run creates nothing


def test_no_magic_numbers_in_thresholds(cfg):
    # thresholds from CLAUDE.md live in config
    assert cfg.infer.screen.max_e_hull == 0.03 and cfg.infer.screen.max_e_hull_charged == 0.1
    assert cfg.infer.screen.max_delta_vol == 0.05 and cfg.data.mining.max_delta_vol == 0.20
    assert cfg.data.clean.min_dist == 0.5 and cfg.data.clean.symprec == 0.1
    assert cfg.train.a.max_nsites == 20 and cfg.train.a.p_uncond == 0.15
    assert cfg.data.mining.matcher.ltol == 0.2 and cfg.data.mining.matcher.stol == 0.3
