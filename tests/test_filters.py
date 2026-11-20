"""Cleaning filters on the in-repo fixtures."""
import json
from collections import Counter

from conftest import FIX

from src.data.clean import check_structure, clean_lemat_record, filter_egnome_table
from src.data.ingest import load_egnome_table


def _lemat_records():
    import pandas as pd

    bulk = [json.loads(l) for l in (FIX / "lemat_bulk.jsonl").read_text().splitlines() if l.strip()]
    hull = pd.read_csv(FIX / "lemat_hull.csv").set_index("immutable_id")
    for r in bulk:
        h = hull.loc[r["immutable_id"]]
        r["dft_hull"] = float(h["dft_hull"])
        r["true_energy"] = float(h["true_energy"])
    return {r["immutable_id"]: r for r in bulk}


def test_lemat_clean_reasons(cfg):
    recs = _lemat_records()
    reasons = {k: clean_lemat_record(r, cfg.data.clean)[1] for k, r in recs.items()}
    assert reasons["mp-23154"] == "forbidden_elements"     # Ar
    assert reasons["mp-2511"] == "forbidden_elements"      # La (f-block)
    assert reasons["mp-9001"] == "sites_too_close"
    assert reasons["mp-9002"] == "hull_outlier"
    assert reasons["mp-9004"] == "not_3d"
    assert reasons["mp-2002"] == "ok"
    assert Counter(reasons.values())["ok"] == len(recs) - 5


def test_lemat_clean_record_content(cfg):
    raw = _lemat_records()["mp-2002"]           # LiCoO2 conventional cell (12 sites)
    rec, why = clean_lemat_record(raw, cfg.data.clean)
    assert why == "ok"
    assert rec["formula"] == "LiCoO2"
    assert rec["nsites"] == 4                    # primitive Niggli cell
    assert rec["spacegroup"] == 166
    assert rec["u_setting"] == "GGA+U"
    # energy is per atom of the ORIGINAL cell, so the primitive reduction cannot distort it
    assert rec["energy_per_atom"] == raw["energy"] / raw["nsites"]
    assert rec["volume_per_atom"] > 0


def test_check_structure(cfg, structs):
    assert check_structure(structs["LiCoO2"], cfg.data.clean) is None


def test_egnome_filters(cfg):
    df = load_egnome_table(FIX / "egnome", cfg.data.egnome)
    assert len(df) == 12
    out, log = filter_egnome_table(df, cfg.data.egnome)
    assert log["cathode_type"] == (12, 12)
    assert log["stability_charge"] == (12, 11)   # LiCrO2 row has stability charge 0.3
    assert log["confidence_quantile"][1] < 11    # bottom 25% of confidence dropped
    assert "a1b2c3d410" not in set(out["material_id"])   # low-confidence row
    assert (out["stability_charge"] <= 0.1).all()


def test_egnome_volume_expansion_is_ratio(cfg):
    df = load_egnome_table(FIX / "egnome", cfg.data.egnome)
    assert cfg.data.egnome.volume_expansion_unit == "ratio"
    assert df["max_volume_expansion"].max() < 1.0
