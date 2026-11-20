"""Voltage / capacity / volume formulas and element rules."""
import math

import pytest

from src.utils.chem import (average_voltage, framework_chemsys, gravimetric_capacity, has_forbidden_elements,
                            is_charge_balanced, subsystems, u_setting, volume_change)


def test_average_voltage_formula():
    # V = -[E(LiHost) - E(Host) - x E(Li)] / x
    mu, e_host = -1.9, -20.0
    e_lith = e_host + mu - 3.9          # 3.9 V for x = 1
    assert average_voltage(e_lith, e_host, 1.0, mu) == pytest.approx(3.9)
    # x = 2 (two ions per framework), same per-ion voltage
    assert average_voltage(e_host + 2 * mu - 2 * 3.5, e_host, 2.0, mu) == pytest.approx(3.5)


def test_average_voltage_multivalent():
    mu, e_host = -1.6, -30.0
    e_mg = e_host + mu - 2 * 2.9        # Mg2+: 2 electrons per ion
    assert average_voltage(e_mg, e_host, 1.0, mu, z_ion=2) == pytest.approx(2.9)


def test_average_voltage_rejects_nonpositive_dx():
    with pytest.raises(ValueError):
        average_voltage(-1.0, -1.0, 0.0, -1.9)


@pytest.mark.parametrize("formula,expected", [("LiCoO2", 273.8), ("LiFePO4", 169.9), ("LiMn2O4", 148.2)])
def test_theoretical_gravimetric_capacity(formula, expected):
    from pymatgen.core import Composition

    q = gravimetric_capacity(1.0, 1, Composition(formula).weight)
    assert q == pytest.approx(expected, abs=0.5)


def test_volume_change_is_ratio():
    assert volume_change(105.0, 100.0) == pytest.approx(0.05)
    assert volume_change(100.0, 105.0) == pytest.approx(0.05)


def test_u_setting_and_forbidden_elements():
    assert u_setting(["Li", "Co", "O"]) == "GGA+U"
    assert u_setting(["Li", "Co", "S"]) == "GGA"
    assert u_setting(["Mg", "O"]) == "GGA"
    assert has_forbidden_elements(["Ar"]) and has_forbidden_elements(["La", "N"])
    assert not has_forbidden_elements(["Li", "Co", "O"])
    assert has_forbidden_elements(["Li", "O"], extra=["Li"])


def test_chemsys_helpers():
    assert framework_chemsys(["Li", "Fe", "P", "O"], ["Li", "Na"]) == "Fe-O-P"
    assert framework_chemsys(["Li"], ["Li"]) == "Li"
    subs = subsystems("Co-Li-O")
    assert len(subs) == 7 and "Co-Li-O" in subs and "Li" in subs


def test_charge_balance():
    assert is_charge_balanced("LiCoO2")
    assert is_charge_balanced("LiFePO4")
    assert not is_charge_balanced("LiO3Na5Cl")
    assert not math.isnan(float(is_charge_balanced("Li")))
