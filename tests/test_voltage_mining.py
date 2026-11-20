"""Voltage mining protocol on fixture energies (incl. InsertionElectrode cross-check)."""
import pytest

from src.data.voltage_mining import build_pair, db_prefix, framework_info, insertion_electrode_voltage
from src.utils.chem import u_setting


def _row(rid, formula, epa, vpa, hull, ion):
    fw, x, atoms_fu, mass_fu = framework_info(formula, ion)
    els = sorted({e.symbol for e in __import__("pymatgen.core", fromlist=["Composition"]).Composition(formula).elements})
    return {"id": rid, "formula": formula, "framework": fw, "x": x, "atoms_fu": atoms_fu, "mass_fu": mass_fu,
            "e": epa, "vpa": vpa, "dft_hull": hull, "u_setting": u_setting(els), "elements": els}


def test_framework_info():
    fw, x, atoms, mass = framework_info("LiMn2O4", "Li")
    assert fw == "MnO2" and x == pytest.approx(0.5) and atoms == pytest.approx(3.5)
    assert framework_info("Li", "Li") is None
    fw, x, *_ = framework_info("FePO4", "Li")
    assert fw == "FePO4" and x == 0.0


def test_db_prefix():
    assert db_prefix("mp-1234") == "mp" and db_prefix("agm000123") == "agm" and db_prefix("oqmd-9") == "oqmd"


def _pair_rows(v_target=3.95, mu=-1.9):
    c = _row("mp-1", "CoO2", -6.10, 10.0, 0.02, "Li")   # 30.0 vs 32.8 A^3 per f.u.: 9% < 20%
    e_c = c["e"] * c["atoms_fu"]
    e_d = e_c + mu - v_target
    d = _row("oqmd-2", "LiCoO2", e_d / 4.0, 8.2, 0.0, "Li")
    return d, c, mu


def test_build_pair_voltage_and_tags(cfg):
    d, c, mu = _pair_rows()
    p = build_pair(d, c, "Li", 1, mu, cfg.data.mining)
    assert p["voltage_formula"] == pytest.approx(3.95, abs=1e-6)
    assert p["voltage"] == pytest.approx(3.95, abs=cfg.data.mining.crosscheck_tol)   # InsertionElectrode
    assert p["capacity"] == pytest.approx(273.8, abs=0.5)
    assert p["cross_source"] is True                        # mp vs oqmd
    assert not p["needs_inspection"]


def test_build_pair_rejects_large_volume_change(cfg):
    d, c, mu = _pair_rows()
    d["vpa"] = c["vpa"] * 1.6
    assert build_pair(d, c, "Li", 1, mu, cfg.data.mining) is None


def test_build_pair_flags_extreme_oxide_voltage(cfg):
    d, c, mu = _pair_rows(v_target=6.5)
    p = build_pair(d, c, "Li", 1, mu, cfg.data.mining)
    assert p is not None and p["needs_inspection"]


def test_insertion_electrode_matches_formula():
    d, c, mu = _pair_rows(3.45)
    assert insertion_electrode_voltage(d, c, "Li", mu) == pytest.approx(3.45, abs=1e-3)
