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


def test_egnome_real_json_layout(cfg, tmp_path):
    """The real repository layout: cathodes/<type>/<ion>/candidates.json + cif/<Material Id>.CIF."""
    import json as _json

    from pymatgen.core import Structure

    src = next((FIX / "egnome").rglob("*.cif"))
    ion_dir = tmp_path / "Energy-GNoME-main" / "data" / "final" / "cathodes" / "insertion" / "Li"
    (ion_dir / "cif").mkdir(parents=True)
    hdr = dict(cfg.data.egnome.columns)
    ids = ["0000123456", "0016db15c9"]          # the first would become a number under pd.read_json
    table = {hdr["material_id"]: {"0": ids[0], "1": ids[1]}}
    for k in ["composition", "formula", "crystal_system"]:
        table[hdr[k]] = {"0": "LiCoO2", "1": "LiCoO2"} if k != "crystal_system" else {"0": "trigonal", "1": "trigonal"}
    for k in ["voltage", "voltage_std", "confidence", "confidence_std", "max_volume_expansion",
              "max_volume_expansion_std", "stability_charge", "stability_charge_std", "stability_discharge",
              "stability_discharge_std", "capacity_grav", "formation_energy"]:
        table[hdr[k]] = {"0": 0.05, "1": 0.06}
    (ion_dir / "candidates.json").write_text(_json.dumps(table), encoding="utf-8")
    for i in ids:
        (ion_dir / "cif" / f"{i}.CIF").write_text(src.read_text(), encoding="utf-8")
    decoy = tmp_path / "Energy-GNoME-main" / "data" / "final" / "perovskites" / "pure_models"
    decoy.mkdir(parents=True)
    (decoy / "candidates.json").write_text(_json.dumps({hdr["material_id"]: {"0": "x"}}), encoding="utf-8")

    df = load_egnome_table(tmp_path, cfg.data.egnome)
    assert list(df["material_id"]) == ids                       # ids kept as strings; decoy ignored
    assert set(df["working_ion"]) == {"Li"} and set(df["cathode_type"]) == {"insertion"}
    for p in df["cif_path"]:
        assert p.endswith(".CIF") and Structure.from_file(p) is not None
    out, _ = filter_egnome_table(df, cfg.data.egnome)
    assert len(out) >= 1                                         # "insertion" passes the type filter


def test_egnome_volume_expansion_is_ratio(cfg):
    df = load_egnome_table(FIX / "egnome", cfg.data.egnome)
    assert cfg.data.egnome.volume_expansion_unit == "ratio"
    assert df["max_volume_expansion"].max() < 1.0
