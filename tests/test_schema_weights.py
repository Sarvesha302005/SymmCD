"""Master schema + per-row weights + labelling."""
import numpy as np
import pandas as pd
import pytest

from src.data.label import build_master, egnome_weight, lemat_cathode_weight
from src.data.schema import CLEAN_SCHEMA, MASTER_REQUIRED, validate_master_columns
from src.data.io import records_to_table


def test_master_schema_validation():
    assert validate_master_columns(MASTER_REQUIRED) == []
    missing = validate_master_columns([c for c in MASTER_REQUIRED if c != "weight"])
    assert missing == ["weight"]


def test_clean_schema_roundtrip():
    rec = {"id": "x", "source": "lemat_dft", "formula": "MgO", "elements": ["Mg", "O"], "nsites": 2,
           "lattice": [1.0] * 9, "frac_coords": [0.0] * 6, "atomic_numbers": [12, 8]}
    t = records_to_table([rec], CLEAN_SCHEMA)
    assert t.num_rows == 1 and t.schema == CLEAN_SCHEMA
    assert t.column("dft_hull").null_count == 1


def test_egnome_weight_monotone(cfg):
    w = cfg.data.label.weights
    hi = egnome_weight([0.95], [0.05], w, ref_std=0.1)[0]
    lo_conf = egnome_weight([0.6], [0.05], w, ref_std=0.1)[0]
    hi_spread = egnome_weight([0.95], [0.5], w, ref_std=0.1)[0]
    assert hi > lo_conf and hi > hi_spread
    assert hi <= w.egnome_base < w.lemat_dft          # ML rows always below DFT rows
    assert egnome_weight([0.0], [10.0], w, 0.1)[0] == pytest.approx(w.min_weight)


def test_lemat_cross_source_weight(cfg):
    w = cfg.data.label.weights
    out = lemat_cathode_weight([False, True], w)
    assert out[0] == w.lemat_dft and out[1] == pytest.approx(w.lemat_dft * w.cross_source_factor)


def _toy_frames():
    base = dict(nsites=4, spacegroup=166, eg_crystal_system=None, dft_hull=0.0, eg_working_ion=None,
                eg_voltage=np.nan, eg_voltage_std=np.nan, eg_capacity=np.nan, eg_stability_charge=np.nan,
                eg_stability_discharge=np.nan, eg_volume_expansion=np.nan, eg_confidence=np.nan)
    df = pd.DataFrame([
        {**base, "id": "mp-1", "source": "lemat_dft", "elements": ["Co", "Li", "O"]},           # mined pair
        {**base, "id": "mp-2", "source": "lemat_dft", "elements": ["Mg", "O"], "spacegroup": 225},  # plain
        {**base, "id": "eg-1", "source": "egnome_ml", "elements": ["Li", "Mn", "O"], "dft_hull": np.nan,
         "eg_working_ion": "Li", "eg_voltage": 3.2, "eg_voltage_std": 0.1, "eg_capacity": 160.0,
         "eg_stability_charge": 0.05, "eg_stability_discharge": 0.02, "eg_volume_expansion": 0.04,
         "eg_confidence": 0.9, "eg_crystal_system": "trigonal"},
    ])
    pairs = pd.DataFrame([{"discharged_id": "mp-1", "charged_id": "mp-0", "working_ion": "Li", "voltage": 3.95,
                           "capacity": 274.0, "e_hull_charged": 0.02, "delta_vol": 0.03, "cross_source": True,
                           "best_for_discharged": True}])
    return df, pairs


def test_build_master_labels(cfg):
    df, pairs = _toy_frames()
    m = build_master(df, pairs, cfg).set_index("id")
    assert m.loc["mp-1", "is_cathode"] and m.loc["mp-1", "label_source"] == "lemat_dft"
    assert m.loc["mp-1", "voltage"] == pytest.approx(3.95) and m.loc["mp-1", "e_hull"] == 0.0
    assert m.loc["mp-1", "weight"] == pytest.approx(cfg.data.label.weights.cross_source_factor)
    assert not m.loc["mp-2", "is_cathode"] and m.loc["mp-2", "weight"] == 1.0
    assert m.loc["eg-1", "label_source"] == "egnome_ml" and m.loc["eg-1", "e_hull"] == pytest.approx(0.02)
    assert m.loc["eg-1", "e_hull_charged"] == pytest.approx(0.05)
    assert m.loc["eg-1", "weight"] < 1.0
    assert m.loc["mp-1", "framework_chemsys"] == "Co-O"
    assert m.loc["mp-2", "crystal_system"] == "cubic"
    assert set(m["split"]) == {"unassigned"}
