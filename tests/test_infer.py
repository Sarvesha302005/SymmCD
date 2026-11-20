"""Screening physics: delithiation and BVS path dimensionality on known cathodes."""
import pytest

from src.infer.delith import ewald_orderings, redox_accessible_count
from src.infer.screen import tier1
from src.infer.softbv import path_dimension, percolation_dimension


def test_redox_accessible_count(cfg, structs):
    rmax = dict(cfg.infer.delith.redox_max_ox)
    assert redox_accessible_count(structs["LiCoO2"].get_primitive_structure(), "Li", 1, rmax) == 1
    assert redox_accessible_count(structs["LiFePO4"], "Li", 1, rmax) == 4
    assert redox_accessible_count(structs["MgO"], "Li", 1, rmax) == 0


def test_ewald_orderings_partial_removal(cfg, structs):
    rmax = dict(cfg.infer.delith.redox_max_ox)
    s = structs["LiFePO4"]                       # 4 Li: removing 2 gives C(4,2) = 6 orderings
    out = ewald_orderings(s, "Li", 2, 1, rmax, n_keep=3, max_enum=500)
    assert len(out) == 3
    assert all(o.composition["Li"] == 2 for o in out)


def test_percolation_dimension_synthetic():
    import numpy as np

    g = np.zeros((6, 6, 6), dtype=bool)
    assert percolation_dimension(g) == 0
    g[2, 2, :] = True                            # line along c
    assert percolation_dimension(g) == 1
    g[:, :, 3] = True                            # plus a plane
    assert percolation_dimension(g) == 3
    h = np.zeros((6, 6, 6), dtype=bool)
    h[:, :, 3] = True
    assert percolation_dimension(h) == 2
    k = np.zeros((6, 6, 6), dtype=bool)
    k[1:4, 1:4, 1:4] = True                      # isolated pocket
    assert percolation_dimension(k) == 0


@pytest.mark.parametrize("name,ion,z,expected", [
    ("LiCoO2", "Li", 1, 2),     # layered: 2D
    ("LiFePO4", "Li", 1, 1),    # olivine: 1D channels
])
def test_path_dimension_known_cathodes(cfg, structs, name, ion, z, expected):
    assert path_dimension(structs[name], ion, z, cfg.infer.softbv) == expected


def test_path_dimension_spinel_3d(cfg, structs):
    from omegaconf import OmegaConf

    sc = OmegaConf.merge(cfg.infer.softbv, {"grid_spacing": 0.35})   # coarser grid: faster, same topology
    assert path_dimension(structs["LiMn2O4"], "Li", 1, sc) == 3


def test_tier1(cfg, structs):
    s = cfg.infer.screen
    assert tier1(structs["LiCoO2"], "Li", s) == (True, "ok")
    assert tier1(structs["MgO"], "Li", s) == (False, "ion_absent")
    assert tier1(None, "Li", s) == (False, "undecodable")
    bad = structs["MgO"].copy()
    bad.append("O", [0.01, 0.0, 0.0])
    assert tier1(bad, None, s)[1] == "sites_too_close"
