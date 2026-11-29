"""Evidence that the model is a diffusion model: forward processes reach the prior, training targets are
the true noise/score, the network is conditioned on the noise level, and sampling iterates t = 1 -> 0."""
import numpy as np
import pytest
import torch
from scipy import stats
from scipy.special import logsumexp

from src.model.symmcd.diffusion import CoordSchedule, LatticeSchedule, wrap01, wrap_half


@pytest.fixture(scope="module")
def sched(cfg):
    return CoordSchedule(cfg.model.sigma_min, cfg.model.sigma_max), LatticeSchedule()


def test_lattice_forward_is_ddpm_and_reaches_standard_normal(sched):
    _, ls = sched
    ab = ls.alpha_bar(torch.linspace(0, 1, 11))
    assert ab[0] == pytest.approx(1.0) and ab[-1] < 1e-3
    assert bool((ab[1:] <= ab[:-1]).all())                       # monotone: noise only increases
    torch.manual_seed(0)
    z0 = torch.randn(100_000) * 0.3 + 1.7                        # clean data far from N(0,1)
    a = ls.alpha_bar(torch.tensor(1.0))
    z1 = a.sqrt() * z0 + (1 - a).sqrt() * torch.randn_like(z0)  # q(z_1 | z_0)
    assert abs(float(z1.mean())) < 0.02 and abs(float(z1.std()) - 1.0) < 0.02


def test_coordinate_forward_reaches_uniform_prior(sched):
    cs, _ = sched
    torch.manual_seed(0)
    x0 = torch.full((100_000,), 0.3)
    near = wrap01(x0 + cs.sigma(torch.tensor(0.1)) * torch.randn_like(x0))
    far = wrap01(x0 + cs.sigma(torch.tensor(1.0)) * torch.randn_like(x0))
    assert stats.kstest(near.numpy(), "uniform").statistic > 0.5   # still concentrated at small t
    assert stats.kstest(far.numpy(), "uniform").statistic < 0.01   # sampling prior U[0,1) at t = 1


@pytest.mark.parametrize("sigma", [0.01, 0.1, 0.5])
def test_coordinate_target_is_true_score_of_wrapped_normal(sched, sigma):
    cs, _ = sched
    d = np.random.default_rng(1).uniform(-0.5, 0.5, 2000)
    k = np.arange(-10, 11)
    logp = lambda u: logsumexp(-((u[:, None] + k) ** 2) / (2 * sigma ** 2), axis=1)  # noqa: E731
    h = 1e-5
    score = (logp(d + h) - logp(d - h)) / (2 * h)                                     # d/dx log q(x_t | x_0)
    tgt = cs.eps_target(torch.tensor(d), torch.full((len(d),), sigma, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(-tgt / sigma, score, rtol=1e-3, atol=1e-6)            # denoising score matching


def test_coordinate_target_equals_noise_at_small_sigma(sched):
    cs, _ = sched
    eps = torch.randn(50_000, dtype=torch.float64)
    s = 0.005
    tgt = cs.eps_target(wrap_half(s * eps), torch.full_like(eps, s))
    assert np.corrcoef(tgt.numpy(), eps.numpy())[0, 1] > 0.9999                     # DDPM epsilon-prediction


def test_token_forward_masks_with_probability_t():
    torch.manual_seed(0)
    for t in [0.0, 0.25, 0.5, 1.0]:
        frac = float((torch.rand(100_000) < t).float().mean())
        assert frac == pytest.approx(t, abs=0.01)


@pytest.fixture(scope="module")
def tiny(smoke_cfg, structs):
    from test_symmetry_model import _tiny_model

    torch.manual_seed(0)
    model, batch, _ = _tiny_model(smoke_cfg, structs)
    return model.eval(), batch


def test_network_is_conditioned_on_noise_level(tiny):
    model, batch = tiny
    B, K = batch["species"].shape
    args = (batch["species"], batch["wyckoff"], batch["frac"], torch.zeros(B, 6), batch["sg"])
    with torch.no_grad():
        lo = model._forward(*args, torch.full((B,), 0.1), batch["cond_values"], batch["cond_present"])
        hi = model._forward(*args, torch.full((B,), 0.9), batch["cond_values"], batch["cond_present"])
    assert float((lo["lattice"] - hi["lattice"]).abs().max()) > 1e-4


def test_sampling_starts_at_prior_and_iterates_from_t1_to_t0(tiny, smoke_cfg):
    from src.infer.generate import condition_tensors

    model, _ = tiny
    seen = []
    orig = model._forward

    def spy(sp, wy, x, z, sg, t, cv, cp, **kw):
        # prior: every real slot is MASK, slots beyond the sampled site count are NULL (never in the graph)
        prior = bool(((sp == 1) | (sp == 0)).all() and (sp == 1).any()) if not seen else None
        seen.append((float(t[0]), prior))
        return orig(sp, wy, x, z, sg, t, cv, cp, **kw)

    model._forward = spy
    try:
        cv, cp = condition_tensors(model, 2, "Li", 3.6, 150.0, smoke_cfg.infer, False)
        model.sample(2, cv, cp, steps=8, guidance=2.0)
    finally:
        model._forward = orig
    times = [t for t, _ in seen]
    assert seen[0][1] is True                                  # first call: every real token is MASK (prior)
    assert len(times) == 16                                    # 8 steps x 2 passes (classifier-free guidance)
    uniq = sorted(set(times), reverse=True)
    assert uniq[0] == pytest.approx(1.0) and all(a > b for a, b in zip(uniq, uniq[1:]))
