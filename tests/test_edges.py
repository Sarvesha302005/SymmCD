"""The denoiser's periodic radius graph must see exactly the neighbours pymatgen finds."""
import numpy as np
import pytest
import torch

from src.model.symmcd.denoiser import build_edges, image_offsets
from src.model.symmcd.symmetry import all_ops_tensor, featurize, params_to_matrix, to_structure

CUTOFF = 6.0


def _edges_for(sc, cutoff=CUTOFF, max_images=4, dedup_tol=1e-3):
    R, T, n = (torch.from_numpy(a) for a in all_ops_tensor())
    lat = torch.tensor(params_to_matrix(sc.params), dtype=torch.float64)[None]
    frac = torch.tensor(np.asarray(sc.frac), dtype=torch.float64)[None]
    K = frac.shape[1]
    active = torch.ones(1, K, dtype=torch.bool)
    sg = torch.tensor([sc.sg])
    return build_edges(frac, active, sg, lat, R.double(), T.double(), n, cutoff, max_images, dedup_tol)


@pytest.mark.parametrize("name", ["LiCoO2", "LiFePO4", "LiMn2O4", "MgO"])
def test_neighbour_distances_match_pymatgen(structs, name):
    sc = featurize(*(lambda s: (s.lattice.matrix, s.frac_coords, s.atomic_numbers))(structs[name]))
    dst, _, _, dist, _ = _edges_for(sc)
    full = to_structure(sc.sg, sc.params, sc.species, sc.frac)
    for i, x in enumerate(sc.frac):
        cart = full.lattice.get_cartesian_coords(x)
        ref = sorted(nb.nn_distance for nb in full.get_sites_in_sphere(cart, CUTOFF) if nb.nn_distance > 1e-4)
        ours = sorted(dist[dst == i].tolist())
        assert len(ours) == len(ref), f"{name} site {i}: {len(ours)} edges vs {len(ref)} neighbours"
        assert np.allclose(ours, ref, atol=1e-6)


def test_small_cell_sees_translated_copies(structs):
    """LiCoO2 (a = 2.82 Å): each Co has 6 in-plane Co neighbours that differ only by a lattice translation."""
    sc = featurize(*(lambda s: (s.lattice.matrix, s.frac_coords, s.atomic_numbers))(structs["LiCoO2"]))
    co = [i for i, z in enumerate(sc.species) if z == 27][0]
    dst, src, _, dist, _ = _edges_for(sc)
    co_co = dist[(dst == co) & (src == co)]
    assert int(((co_co - 2.82).abs() < 1e-3).sum()) == 6


def test_image_offsets_cover_cutoff():
    lat = torch.diag(torch.tensor([2.5, 5.0, 20.0]))[None]
    offs = image_offsets(lat, 6.0, max_images=10)
    span = offs.abs().amax(0).tolist()
    assert span == [2, 1, 0]            # floor(6/h + 0.5) per axis
    capped = image_offsets(lat, 6.0, max_images=1)
    assert capped.abs().amax(0).tolist() == [1, 1, 0]
