"""SymmCD: joint diffusion over space group, site count, Wyckoff sites, species, coordinates and lattice.

Generation order: space group -> number of asymmetric-unit sites -> joint denoising of
(Wyckoff tokens, species, coordinates, lattice). Slots beyond the site count are NULL from the
start and never enter the graph.

Loss (per crystal, then weighted by the row ``weight``):
    L = l_sg    * CE(space group | cond)
      + l_count * CE(number of sites | cond, space group)
      + l_wy    * CE(Wyckoff tokens of masked real sites)
      + l_sp    * CE(species of masked real sites)
      + l_x     * MSE(coordinate noise / its RMS at sigma, projected onto the Wyckoff subspace)
      + l_l     * MSE(lattice noise on the crystal system's free k components)

Tokens: a site's Wyckoff token is masked with probability mask_prob(t) (0 below ``unmask_end_t``);
its species is masked whenever its Wyckoff token is, and additionally with probability
``species_lag_mask`` so the network learns to pick an element for a known Wyckoff position. At
sampling a site's Wyckoff token is revealed first and its species one step later.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.model.cfg import drop_conditions, guide, null_like
from src.model.conditioning import ConditionEncoder, SinusoidalTime
from src.model.symmcd.denoiser import SymmCDDenoiser
from src.model.symmcd.diffusion import CoordSchedule, LatticeSchedule, mask_prob, wrap01, wrap_half
from src.model.symmcd.geometry import constraint_tables, k_to_matrix, matrix_to_params, project_z, z_to_k
from src.model.symmcd.symmetry import N_SPACEGROUPS, all_ops_tensor, centering_count
from src.model.symmcd.vocab import N_SPECIES, SPECIES_MASK, SPECIES_NULL, WY_MASK, WY_NULL, IonVocab, WyckoffVocab

NEG = -1e9
BIG = 1 << 30
Z0_CLIP = 5.0   # bound on the predicted clean lattice (standardized k units)


def ddim_lattice_step(z: torch.Tensor, eps: torch.Tensor, ab_t: torch.Tensor, ab_s: torch.Tensor) -> torch.Tensor:
    """One deterministic DDIM step on the standardized lattice, t -> s (ab = alpha_bar).

    The predicted clean lattice is clipped, and the noise is then RECOMPUTED from that clipped
    estimate (as in standard "clip x0" DDIM). Re-using the raw network noise instead lets an
    out-of-range prediction become the next input and grow every step (|z| ~ 27 -> 123 in four
    steps), until the cell overflows to 1e26 Å and graph construction fails.
    """
    sq_t, sq1_t = ab_t.sqrt(), (1 - ab_t).sqrt().clamp(min=1e-6)
    eps = torch.nan_to_num(eps, nan=0.0, posinf=0.0, neginf=0.0)
    z0 =((z - sq1_t * eps) / sq_t).clamp(-Z0_CLIP, Z0_CLIP)
    eps = (z - sq_t * z0) / sq1_t
    return ab_s.sqrt() * z0 + (1 - ab_s).sqrt() * eps


class SymmCD(nn.Module):
    def __init__(self, mcfg, vocab: WyckoffVocab, ion_vocab: IonVocab, lat_mean, lat_std, allowed_z: list[int]):
        super().__init__()
        self.mcfg = mcfg
        self.K = int(mcfg.max_asym_sites)
        self.vocab = vocab
        self.ion_vocab = ion_vocab
        self.unmask_end_t = float(mcfg.unmask_end_t)
        self.species_lag_mask = float(mcfg.species_lag_mask)
        D = int(mcfg.cond_dim)
        self.time = nn.Sequential(SinusoidalTime(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))
        self.cond = ConditionEncoder(D, len(ion_vocab), mcfg.conditioning)
        self.sg_head = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 230))
        self.count_sg_emb = nn.Embedding(N_SPACEGROUPS + 1, D)
        self.count_head = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, self.K))
        self.net = SymmCDDenoiser(mcfg, N_SPECIES, len(vocab), D)
        self.coord_sched = CoordSchedule(mcfg.sigma_min, mcfg.sigma_max)
        self.lat_sched = LatticeSchedule()

        R, T, n = all_ops_tensor()
        self.register_buffer("ops_R", torch.from_numpy(R), persistent=False)
        self.register_buffer("ops_T", torch.from_numpy(T), persistent=False)
        self.register_buffer("ops_n", torch.from_numpy(n), persistent=False)
        va = vocab.arrays()
        self.register_buffer("wy_P", torch.from_numpy(va["P"]))
        self.register_buffer("wy_p", torch.from_numpy(va["p"]))
        self.register_buffer("wy_allowed", torch.from_numpy(va["allowed"]))
        self.register_buffer("wy_mult", torch.from_numpy(va["mult"]), persistent=False)
        self.register_buffer("wy_dof", torch.from_numpy(va["dof"]), persistent=False)
        self.register_buffer("sg_has_tokens", torch.from_numpy(va["sg_has_tokens"]))
        mult_or_big = np.where(va["allowed"], va["mult"][None, :], BIG)
        self.register_buffer("sg_min_mult", torch.from_numpy(mult_or_big[:, 2:].min(1) if mult_or_big.shape[1] > 2
                                                             else np.full(N_SPACEGROUPS + 1, BIG)), persistent=False)
        # most sites a crystal of each group can hold: unlimited if a token has free coordinates,
        # otherwise one site per fixed point (two atoms can't share a fixed point)
        has_free = (va["allowed"] & (va["dof"] > 0)[None, :]).any(1)
        n_fixed = (va["allowed"] & (va["dof"] == 0)[None, :]).sum(1)
        self.register_buffer("sg_max_sites", torch.from_numpy(np.where(has_free, self.K, np.minimum(n_fixed, self.K))),
                             persistent=False)
        self.register_buffer("centering", torch.tensor([1] + [centering_count(s) for s in range(1, N_SPACEGROUPS + 1)]),
                             persistent=False)
        tabs = constraint_tables()
        for k, v in tabs.items():
            self.register_buffer(f"tab_{k}", torch.from_numpy(v), persistent=False)
        self.register_buffer("lat_mean", torch.as_tensor(lat_mean, dtype=torch.float32))
        self.register_buffer("lat_std", torch.as_tensor(lat_std, dtype=torch.float32))
        sp_ok = torch.zeros(N_SPECIES, dtype=torch.bool)
        sp_ok[[z + 1 for z in allowed_z]] = True             # real sites: allowed elements only (no NULL / MASK)
        self.register_buffer("species_allowed", sp_ok)

    # ------------------------------------------------------------------ helpers
    @property
    def tabs(self):
        return {"free": self.tab_free, "fixed_val": self.tab_fixed_val}

    def _ops(self):
        return self.ops_R, self.ops_T, self.ops_n

    def _lattice(self, z):
        """k-vector z -> lattice matrix, always in float32 (matrix_exp under bf16 autocast gives NaN cells)."""
        with torch.autocast(device_type=z.device.type, enabled=False):
            return k_to_matrix(z_to_k(z.float(), self.lat_mean, self.lat_std))

    def _project_disp(self, disp, wy, on_sub):
        """Project a fractional displacement onto the Wyckoff subspace (linear part of the projection)."""
        P = self.wy_P[wy]                                   # B,K,3,3
        proj = torch.einsum("bkxy,bky->bkx", P, disp)
        return torch.where(on_sub[..., None], proj, disp)

    def _place(self, x, wy, sel):
        """Move x onto its Wyckoff subspace (affine projection) where ``sel``."""
        y = wrap01(torch.einsum("bkxy,bky->bkx", self.wy_P[wy], x) + self.wy_p[wy])
        return torch.where(sel[..., None], y, x)

    def _lat_extra(self, sp, wy):
        real = sp != SPECIES_NULL
        known = real & (wy != WY_MASK) & (wy != WY_NULL)
        atoms = (self.wy_mult[wy] * known).sum(1).float()
        return torch.stack([torch.log1p(real.sum(1).float()), torch.log1p(atoms)], -1)

    def _forward(self, sp, wy, x, z, sg, t, cvals, cpres, graph=None):
        active = sp != SPECIES_NULL
        c = self.cond(cvals, cpres) + self.time(t)
        lat_mat = self._lattice(z) if graph is None else None
        if graph is None:
            graph = self.net.graph(x, active, sg, lat_mat, self._ops())
        return self.net(sp, wy, x, z, lat_mat, sg, active, c, self._ops(), self._lat_extra(sp, wy), graph=graph)

    def _count_logits(self, cvals, cpres, sg):
        return self.count_head(self.cond(cvals, cpres) + self.count_sg_emb(sg))

    # ------------------------------------------------------------------ training
    def token_masks(self, t: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Training masks for the discrete tokens (real sites only).

        Wyckoff labels are hidden with probability mask_prob(t); an element is hidden whenever its
        Wyckoff label is, plus an extra ``species_lag_mask`` chance, so m_sp is a superset of m_wy.
        """
        B, K = real.shape
        pm = mask_prob(t, self.unmask_end_t)[:, None]
        m_wy = (torch.rand(B, K, device=real.device) < pm) & real
        m_sp = (m_wy | (torch.rand(B, K, device=real.device) < self.species_lag_mask)) & real
        return m_wy, m_sp

    def loss(self, batch: dict, p_uncond: float, p_field: float, lw) -> tuple[torch.Tensor, dict]:
        species, wy, x0, sg = batch["species"], batch["wyckoff"], batch["frac"], batch["sg"]
        B, K = species.shape
        dev = species.device
        w_row = batch["weight"]
        t = torch.rand(B, device=dev) * (1 - 1e-3) + 1e-3
        real = species != SPECIES_NULL

        m_wy, m_sp = self.token_masks(t, real)
        sp_in = torch.where(m_sp, torch.full_like(species, SPECIES_MASK), species)
        wy_in = torch.where(m_wy, torch.full_like(wy, WY_MASK), wy)
        on_sub = (~m_wy) & real

        # coordinates: target = wrapped-normal eps / its RMS at sigma (unit scale at every noise level)
        sigma = self.coord_sched.sigma(t)[:, None, None]
        disp = self._project_disp(sigma * torch.randn_like(x0), wy, on_sub)
        x_t = wrap01(x0 + disp)
        tgt_x = self.coord_sched.eps_target(wrap_half(x_t - x0), sigma.expand_as(x_t))
        tgt_x = self._project_disp(tgt_x, wy, on_sub) / self.coord_sched.eps_norm(sigma)

        # lattice (k-vector)
        z0 = (batch["lattice"] - self.lat_mean) / self.lat_std
        free = self.tab_free[sg]
        ab = self.lat_sched.alpha_bar(t)[:, None]
        eps_l = torch.randn_like(z0) * free
        z_t = project_z(ab.sqrt() * z0 + (1 - ab).sqrt() * eps_l, sg, self.lat_mean, self.lat_std, self.tabs)

        cpres = drop_conditions(batch["cond_present"], p_uncond, p_field)
        out = self._forward(sp_in, wy_in, x_t, z_t, sg, t, batch["cond_values"], cpres)

        # losses (per crystal); padding slots never contribute
        msp, mwy = m_sp.float(), m_wy.float()
        sp_logits = out["species"].float().masked_fill(~self.species_allowed, NEG)
        sp_ce = F.cross_entropy(sp_logits.transpose(1, 2), species, reduction="none")
        l_sp = (sp_ce * msp).sum(1) / msp.sum(1).clamp(min=1.0)
        wy_logits = out["wyckoff"].float().masked_fill(~self.wy_allowed[sg][:, None, :], NEG)
        wy_ce = F.cross_entropy(wy_logits.transpose(1, 2), wy, reduction="none")
        l_wy = (wy_ce * mwy).sum(1) / mwy.sum(1).clamp(min=1.0)
        rf = real.float()
        sq_x = ((out["coords"].float() - tgt_x) ** 2).sum(-1)
        l_x = (sq_x * rf).sum(1) / rf.sum(1).clamp(min=1.0)
        l_l = (((out["lattice"].float() - eps_l) ** 2) * free).sum(1) / free.sum(1)
        l_sg = F.cross_entropy(self.sg_head(self.cond(batch["cond_values"], cpres)).float(), sg - 1, reduction="none")
        l_n = F.cross_entropy(self._count_logits(batch["cond_values"], cpres, sg).float(),
                              (batch["n_sites"] - 1).clamp(0, K - 1), reduction="none")

        per = (lw.sg * l_sg + lw.count * l_n + lw.wyckoff * l_wy + lw.species * l_sp
               + lw.coords * l_x + lw.lattice * l_l)
        loss = (per * w_row).sum() / w_row.sum().clamp(min=1e-8)
        stats = {k: float(v.mean()) for k, v in
                 {"sg": l_sg, "count": l_n, "wyckoff": l_wy, "species": l_sp, "coords": l_x, "lattice": l_l}.items()}
        stats.update(self._diagnostics(sp_logits, wy_logits, species, wy, m_sp, m_wy, sq_x, real))
        stats["edges_per_crystal"] = out["n_edges"] / B
        return loss, stats

    @torch.no_grad()
    def _diagnostics(self, sp_logits, wy_logits, species, wy, m_sp, m_wy, sq_x, real) -> dict:
        """Accuracy on masked real sites, and coordinate error split by Wyckoff degrees of freedom."""
        out = {}
        if m_sp.any():
            out["acc_species"] = float((sp_logits.argmax(-1) == species)[m_sp].float().mean())
        if m_wy.any():
            out["acc_wyckoff"] = float((wy_logits.argmax(-1) == wy)[m_wy].float().mean())
        dof = self.wy_dof[wy]
        for d in range(4):
            sel = real & (dof == d)
            if sel.any():
                out[f"coords_dof{d}"] = float(sq_x[sel].mean())
        return out

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, n: int, cvals: torch.Tensor, cpres: torch.Tensor, steps: int, guidance: float,
               temperature: float = 1.0, sg_temperature: float = 1.0, sg_guidance: float = 1.0,
               sg_override: int | None = None, max_primitive_atoms: int | None = None, ion_z: int | None = None,
               corrector_step_lr: float = 0.0, generator=None) -> list[dict]:
        """Generate ``n`` crystals. cvals/cpres: (n, n_fields).

        guidance     : CFG strength w for the denoiser (0 = unconditional, 1 = conditional, > 1 CFG)
        sg_guidance  : separate CFG strength for the space-group and site-count heads (1 = plain conditional)
        sg_override  : force this space group
        max_primitive_atoms : atom budget per primitive cell; Wyckoff choices that would exceed it are excluded
        ion_z        : atomic number of the working ion to guarantee in every crystal (None = don't enforce)
        corrector_step_lr : > 0 adds a Langevin corrector step on coordinates before each predictor step
        """
        dev = self.lat_mean.device
        K = self.K
        cvals, cpres = cvals.to(dev), cpres.to(dev)
        has_cond = bool(cpres.any())
        use_cfg = abs(guidance - 1.0) > 1e-6 and has_cond
        use_sg_cfg = abs(sg_guidance - 1.0) > 1e-6 and has_cond
        null = null_like(cpres)
        rand = lambda *shape: torch.rand(*shape, device=dev, generator=generator)  # noqa: E731

        def run(sp, wy, x, z, sg, t):
            g = self.net.graph(x, sp != SPECIES_NULL, sg, self._lattice(z), self._ops())
            oc = self._forward(sp, wy, x, z, sg, t, cvals, cpres, graph=g)
            if not use_cfg:
                return oc
            ou = self._forward(sp, wy, x, z, sg, t, cvals, null, graph=g)
            return {k: guide(oc[k], ou[k], guidance) if torch.is_tensor(oc[k]) else oc[k] for k in oc}

        # 1. space group
        if sg_override is not None:
            if not bool(self.sg_has_tokens[int(sg_override)]):
                raise ValueError(f"space group {sg_override} has no Wyckoff tokens in this model's vocabulary")
            sg = torch.full((n,), int(sg_override), dtype=torch.long, device=dev)
        else:
            lc = self.sg_head(self.cond(cvals, cpres))
            if use_sg_cfg:
                lc = guide(lc, self.sg_head(self.cond(cvals, null)), sg_guidance)
            lc = lc.masked_fill(~self.sg_has_tokens[1:][None], NEG)
            sg = torch.multinomial(torch.softmax(lc / sg_temperature, -1), 1, generator=generator).squeeze(-1) + 1

        # 2. number of asymmetric-unit sites (must fit the atom budget with the smallest orbits)
        budget = (torch.full((n,), BIG, device=dev, dtype=torch.long) if max_primitive_atoms is None
                  else int(max_primitive_atoms) * self.centering[sg])
        lnc = self._count_logits(cvals, cpres, sg)
        if use_sg_cfg:
            lnc = guide(lnc, self._count_logits(cvals, null, sg), sg_guidance)
        wy_ok_sg = self.wy_allowed[sg].clone()
        wy_ok_sg[:, WY_NULL] = False
        wy_ok_sg[:, WY_MASK] = False
        counts = torch.arange(1, K + 1, device=dev)
        fits = ((self._min_atoms(wy_ok_sg) <= budget[:, None])
                & (counts[None, :] <= self.sg_max_sites[sg][:, None]))
        fits[:, 0] = True
        lnc = lnc.masked_fill(~fits, NEG)
        n_sites = torch.multinomial(torch.softmax(lnc / sg_temperature, -1), 1, generator=generator).squeeze(-1) + 1

        # 3. joint denoising
        real = torch.arange(K, device=dev)[None, :] < n_sites[:, None]
        sp = torch.where(real, SPECIES_MASK, SPECIES_NULL).long()
        wy = torch.where(real, WY_MASK, WY_NULL).long()
        x = rand(n, K, 3)
        z = project_z(torch.randn(n, 6, device=dev, generator=generator) * self.tab_free[sg],
                      sg, self.lat_mean, self.lat_std, self.tabs)
        used = torch.zeros(n, dtype=torch.long, device=dev)
        used_fixed = torch.zeros(n, len(self.vocab), dtype=torch.bool, device=dev)
        ion_tok = None if ion_z is None else int(ion_z) + 1
        smin = self.coord_sched.smin
        ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)

        for i in range(steps):
            t, s = float(ts[i]), float(ts[i + 1])
            tt = torch.full((n,), t, device=dev).clamp(min=1e-3)
            last = i == steps - 1
            sig_t = self.coord_sched.sigma(tt)[:, None, None]
            on_sub = real & (wy != WY_MASK)

            if corrector_step_lr > 0 and not last:
                oc = run(sp, wy, x, z, sg, tt)
                score = -oc["coords"].float() * self.coord_sched.eps_norm(sig_t) / sig_t
                step = corrector_step_lr * (sig_t / smin) ** 2
                noise = torch.randn(x.shape, device=dev, generator=generator)
                x = wrap01(x + self._project_disp(step * score + (2 * step).sqrt() * noise, wy, on_sub))

            out = run(sp, wy, x, z, sg, tt)

            # coordinates: reverse VE SDE step (Euler-Maruyama), projected onto Wyckoff subspaces
            sig_s = self.coord_sched.sigma(torch.full_like(tt, s))[:, None, None] if not last else torch.zeros_like(sig_t)
            var = (sig_t ** 2 - sig_s ** 2).clamp(min=0)
            score = -out["coords"].float() * self.coord_sched.eps_norm(sig_t) / sig_t
            noise = torch.randn(x.shape, device=dev, generator=generator) if not last else torch.zeros_like(x)
            x = wrap01(x + self._project_disp(var * score + var.sqrt() * noise, wy, on_sub))

            # lattice: DDIM step
            ab_t = self.lat_sched.alpha_bar(tt)[:, None]
            ab_s = self.lat_sched.alpha_bar(torch.full_like(tt, s))[:, None] if not last else torch.ones_like(ab_t)
            eps = out["lattice"].float() * self.tab_free[sg]
            z = project_z(ddim_lattice_step(z, eps, ab_t, ab_s), sg, self.lat_mean, self.lat_std, self.tabs)

            # tokens (a): species of sites whose Wyckoff token was fixed on an earlier step
            sp = self._reveal_species(sp, wy, out["species"], real, ion_tok, temperature, generator)

            # tokens (b): reveal Wyckoff tokens on schedule, within the atom budget
            pm_t = float(mask_prob(torch.tensor(t), self.unmask_end_t))
            pm_s = float(mask_prob(torch.tensor(s), self.unmask_end_t))
            p_reveal = 1.0 if (pm_s <= 0.0 or last) else (1.0 - pm_s / pm_t if pm_t > 0 else 0.0)
            new = (wy == WY_MASK) & (rand(n, K) < p_reveal)
            if new.any():
                wy, used, used_fixed = self._reveal_wyckoff(wy, out["wyckoff"], new, wy_ok_sg, budget, used,
                                                            used_fixed, temperature, generator)
                x = self._place(x, wy, new)

        if (sp == SPECIES_MASK).any():                       # Wyckoff tokens revealed on the very last step
            out = run(sp, wy, x, z, sg, torch.full((n,), 1e-3, device=dev))
            sp = self._reveal_species(sp, wy, out["species"], real, ion_tok, temperature, generator)

        params = matrix_to_params(self._lattice(z))
        out_list = []
        for b in range(n):
            keep = (sp[b] != SPECIES_NULL).cpu().numpy()
            out_list.append({
                "sg": int(sg[b]), "params": params[b].cpu().numpy().astype(np.float64),
                "species": (sp[b].cpu().numpy()[keep] - 1).astype(int),
                "frac": x[b].cpu().numpy()[keep].astype(np.float64),
                "wyckoff": wy[b].cpu().numpy()[keep].astype(int),
                "n_sites": int(n_sites[b]),
            })
        return out_list

    def _reveal_species(self, sp, wy, logits, real, ion_tok, temperature, generator):
        todo = real & (sp == SPECIES_MASK) & (wy != WY_MASK)
        if not todo.any():
            return sp
        n, K = sp.shape
        spl = logits.float().masked_fill(~self.species_allowed[None, None], NEG) / temperature
        prob = torch.softmax(spl, -1)
        new_sp = torch.multinomial(prob.reshape(n * K, -1), 1, generator=generator).reshape(n, K)
        if ion_tok is not None:
            # guarantee the working ion: at a crystal's first species reveal without it, the slot most
            # likely to hold the ion gets it, and later choices condition on that
            has_ion = ((sp == ion_tok) & real).any(1)
            score = torch.where(todo, prob[..., ion_tok], torch.full_like(prob[..., ion_tok], -1.0))
            best = score.argmax(1)
            force = (~has_ion) & todo.any(1) & ~((new_sp == ion_tok) & todo).any(1)
            rows = torch.nonzero(force).squeeze(-1)
            new_sp[rows, best[rows]] = ion_tok
        return torch.where(todo, new_sp, sp)

    def _min_atoms(self, ok: torch.Tensor) -> torch.Tensor:
        """(n, K): fewest conventional-cell atoms that p = 1..K more sites can add, given allowed tokens ``ok``.

        Each fixed point (0 free coordinates) can hold one site; a token with free coordinates can be
        reused. So the cheapest p sites take the p smallest values of
        {multiplicity of each available fixed point} plus {smallest free-token multiplicity, repeated}.
        """
        K = self.K
        big = torch.full_like(self.wy_mult, BIG)[None, :]
        fixed = torch.where(ok & (self.wy_dof == 0)[None, :], self.wy_mult[None, :], big)
        free_min = torch.where(ok & (self.wy_dof > 0)[None, :], self.wy_mult[None, :], big).min(1, keepdim=True).values
        k_fix = min(K, fixed.shape[1])
        cand = torch.cat([fixed.topk(k_fix, dim=1, largest=False).values, free_min.expand(-1, K)], 1)
        return cand.sort(1).values[:, :K].cumsum(1)

    def _reveal_wyckoff(self, wy, logits, new, wy_ok_sg, budget, used, used_fixed, temperature, generator):
        """Reveal Wyckoff tokens slot by slot so every choice respects the atom budget and fixed points.

        A token is allowed if (a) it belongs to the crystal's space group, (b) after taking it, the
        still-masked sites can be filled within the budget (cheapest completion, ``_min_atoms``), and
        (c) it is not a fixed point already taken by another site of the same crystal. If nothing
        fits, the budget is dropped for that site (decode and screening still apply).
        """
        K = wy.shape[1]
        rows = torch.arange(wy.shape[0], device=wy.device)
        for k in range(K):
            sel = new[:, k]
            if not sel.any():
                continue
            pending = ((wy == WY_MASK) & ~(new & (torch.arange(K, device=wy.device)[None, :] <= k))).sum(1)
            ok = wy_ok_sg & ~(used_fixed & (self.wy_dof == 0)[None, :])
            # cheapest completion of the other pending sites (a fixed token taken now isn't available to them;
            # ignoring that keeps this a lower bound, so it never rejects a feasible choice)
            reserve = torch.where(pending > 0, self._min_atoms(ok)[rows, (pending - 1).clamp(min=0)],
                                  torch.zeros_like(pending))
            room = budget - used - reserve
            ok_budget = ok & (self.wy_mult[None, :] <= room[:, None])
            ok = torch.where(ok_budget.any(1, keepdim=True), ok_budget, ok)
            lg = logits[:, k].float().masked_fill(~ok, NEG) / temperature
            choice = torch.multinomial(torch.softmax(lg, -1), 1, generator=generator).squeeze(-1)
            wy[:, k] = torch.where(sel, choice, wy[:, k])
            used = used + torch.where(sel, self.wy_mult[choice], torch.zeros_like(used))
            is_fixed = sel & (self.wy_dof[choice] == 0)
            used_fixed[torch.nonzero(is_fixed).squeeze(-1), choice[is_fixed]] = True
        return wy, used, used_fixed
