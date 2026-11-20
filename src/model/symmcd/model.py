"""SymmCD: joint diffusion over space group, Wyckoff sites, species, coordinates and lattice.

Loss (per crystal, then weighted by the row ``weight``):
    L = l_sg * CE(space group | cond)
      + l_wy * CE(Wyckoff tokens of masked sites)
      + l_sp * CE(species of masked sites)
      + l_x  * MSE(coordinate noise, projected onto the Wyckoff subspace)
      + l_l  * MSE(lattice noise on the crystal system's free parameters)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.model.cfg import drop_conditions, guide, null_like
from src.model.conditioning import ConditionEncoder, SinusoidalTime
from src.model.symmcd.denoiser import SymmCDDenoiser
from src.model.symmcd.diffusion import CoordSchedule, LatticeSchedule, wrap01, wrap_half
from src.model.symmcd.geometry import (constraint_tables, lattice_matrix, natural_to_params, project_z,
                                       z_to_natural)
from src.model.symmcd.symmetry import all_ops_tensor
from src.model.symmcd.vocab import N_SPECIES, SPECIES_MASK, SPECIES_NULL, WY_MASK, WY_NULL, IonVocab, WyckoffVocab

NEG = -1e9


class SymmCD(nn.Module):
    def __init__(self, mcfg, vocab: WyckoffVocab, ion_vocab: IonVocab, lat_mean, lat_std, allowed_z: list[int]):
        super().__init__()
        self.mcfg = mcfg
        self.K = int(mcfg.max_asym_sites)
        self.vocab = vocab
        self.ion_vocab = ion_vocab
        D = int(mcfg.cond_dim)
        self.time = nn.Sequential(SinusoidalTime(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))
        self.cond = ConditionEncoder(D, len(ion_vocab), mcfg.conditioning)
        self.sg_head = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 230))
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
        self.register_buffer("sg_has_tokens", torch.from_numpy(va["sg_has_tokens"]))
        tabs = constraint_tables()
        for k, v in tabs.items():
            self.register_buffer(f"tab_{k}", torch.from_numpy(v), persistent=False)
        self.register_buffer("lat_mean", torch.as_tensor(lat_mean, dtype=torch.float32))
        self.register_buffer("lat_std", torch.as_tensor(lat_std, dtype=torch.float32))
        sp_ok = torch.zeros(N_SPECIES, dtype=torch.bool)
        sp_ok[SPECIES_NULL] = True
        sp_ok[[z + 1 for z in allowed_z]] = True
        self.register_buffer("species_allowed", sp_ok)

    # ------------------------------------------------------------------ helpers
    @property
    def tabs(self):
        return {k: getattr(self, f"tab_{k}") for k in ["tie_b", "tie_c", "fixed", "fixed_val", "free"]}

    def _ops(self):
        return self.ops_R, self.ops_T, self.ops_n

    def _lattice(self, z, sg):
        nat = z_to_natural(z, self.lat_mean, self.lat_std)
        params = natural_to_params(nat)
        return lattice_matrix(params), params

    def _project_disp(self, disp, wy, on_sub):
        """Project a fractional displacement onto the Wyckoff subspace (linear part of the projection)."""
        P = self.wy_P[wy]                                   # B,K,3,3
        proj = torch.einsum("bkxy,bky->bkx", P, disp)
        return torch.where(on_sub[..., None], proj, disp)

    def _place(self, x, wy, sel):
        """Move x onto its Wyckoff subspace (affine projection) where ``sel``."""
        y = wrap01(torch.einsum("bkxy,bky->bkx", self.wy_P[wy], x) + self.wy_p[wy])
        return torch.where(sel[..., None], y, x)

    def _forward(self, species, wy, x, z, sg, t, cvals, cpres):
        lat_mat, _ = self._lattice(z, sg)
        c = self.cond(cvals, cpres) + self.time(t)
        active = species != SPECIES_NULL
        return self.net(species, wy, x, z, lat_mat, sg, active, c, self._ops())

    # ------------------------------------------------------------------ training
    def loss(self, batch: dict, p_uncond: float, p_field: float, lw) -> tuple[torch.Tensor, dict]:
        species, wy, x0, sg = batch["species"], batch["wyckoff"], batch["frac"], batch["sg"]
        B, K = species.shape
        dev = species.device
        w_row = batch["weight"]
        t = torch.rand(B, device=dev) * (1 - 1e-3) + 1e-3

        # discrete masking (per node, species and Wyckoff together)
        m = torch.rand(B, K, device=dev) < t[:, None]
        sp_in = torch.where(m, torch.full_like(species, SPECIES_MASK), species)
        wy_in = torch.where(m, torch.full_like(wy, WY_MASK), wy)
        real = species != SPECIES_NULL
        on_sub = (~m) & real & (wy != WY_NULL)

        # coordinates
        sigma = self.coord_sched.sigma(t)[:, None, None]
        disp = self._project_disp(sigma * torch.randn_like(x0), wy, on_sub)
        x_t = wrap01(x0 + disp)
        tgt_x = self.coord_sched.eps_target(wrap_half(x_t - x0), sigma.expand_as(x_t))
        tgt_x = self._project_disp(tgt_x, wy, on_sub)

        # lattice
        z0 = (batch["lattice"] - self.lat_mean) / self.lat_std
        free = self.tab_free[sg]
        ab = self.lat_sched.alpha_bar(t)[:, None]
        eps_l = torch.randn_like(z0) * free
        z_t = project_z(ab.sqrt() * z0 + (1 - ab).sqrt() * eps_l, sg, self.lat_mean, self.lat_std, self.tabs)

        cpres = drop_conditions(batch["cond_present"], p_uncond, p_field)
        out = self._forward(sp_in, wy_in, x_t, z_t, sg, t, batch["cond_values"], cpres)

        # losses (per crystal)
        mf = m.float()
        n_m = mf.sum(1).clamp(min=1.0)
        sp_logits = out["species"].masked_fill(torch.arange(N_SPECIES, device=dev) == SPECIES_MASK, NEG)
        l_sp = (F.cross_entropy(sp_logits.transpose(1, 2), species, reduction="none") * mf).sum(1) / n_m
        wy_mask = self.wy_allowed[sg][:, None, :].expand(B, K, -1)
        wy_logits = out["wyckoff"].masked_fill(~wy_mask, NEG)
        l_wy = (F.cross_entropy(wy_logits.transpose(1, 2), wy, reduction="none") * mf).sum(1) / n_m
        rf = real.float()
        l_x = (((out["coords"] - tgt_x) ** 2).sum(-1) * rf).sum(1) / rf.sum(1).clamp(min=1.0)
        l_l = (((out["lattice"] - eps_l) ** 2) * free).sum(1) / free.sum(1)
        c_sg = self.cond(batch["cond_values"], cpres)
        l_sg = F.cross_entropy(self.sg_head(c_sg), sg - 1, reduction="none")

        per = lw.sg * l_sg + lw.wyckoff * l_wy + lw.species * l_sp + lw.coords * l_x + lw.lattice * l_l
        loss = (per * w_row).sum() / w_row.sum().clamp(min=1e-8)
        stats = {k: float(v.mean()) for k, v in
                 {"sg": l_sg, "wyckoff": l_wy, "species": l_sp, "coords": l_x, "lattice": l_l}.items()}
        stats["edges_per_crystal"] = out["n_edges"] / B
        return loss, stats

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, n: int, cvals: torch.Tensor, cpres: torch.Tensor, steps: int, guidance: float,
               temperature: float = 1.0, sg_temperature: float = 1.0, generator=None) -> list[dict]:
        """Generate ``n`` crystals. cvals/cpres: (n, n_fields). guidance w: 0=uncond, 1=cond, >1 CFG."""
        dev = self.lat_mean.device
        K = self.K
        cvals, cpres = cvals.to(dev), cpres.to(dev)
        use_cfg = abs(guidance - 1.0) > 1e-6 and bool(cpres.any())
        null = null_like(cpres)

        def run(sp, wy, x, z, sg, t):
            oc = self._forward(sp, wy, x, z, sg, t, cvals, cpres)
            if not use_cfg:
                return oc
            ou = self._forward(sp, wy, x, z, sg, t, cvals, null)
            return {k: guide(oc[k], ou[k], guidance) if torch.is_tensor(oc[k]) else oc[k] for k in oc}

        # space group
        lc = self.sg_head(self.cond(cvals, cpres))
        if use_cfg:
            lc = guide(lc, self.sg_head(self.cond(cvals, null)), guidance)
        lc = lc.masked_fill(~self.sg_has_tokens[1:][None], NEG)
        sg = torch.multinomial(torch.softmax(lc / sg_temperature, -1), 1, generator=generator).squeeze(-1) + 1

        sp = torch.full((n, K), SPECIES_MASK, dtype=torch.long, device=dev)
        wy = torch.full((n, K), WY_MASK, dtype=torch.long, device=dev)
        x = torch.rand(n, K, 3, device=dev, generator=generator)
        z = project_z(torch.randn(n, 6, device=dev, generator=generator) * self.tab_free[sg],
                      sg, self.lat_mean, self.lat_std, self.tabs)
        ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
        wy_allowed = self.wy_allowed[sg]
        wy_allowed_nonnull = wy_allowed.clone()
        wy_allowed_nonnull[:, WY_NULL] = False

        for i in range(steps):
            t, s = ts[i], ts[i + 1]
            tt = torch.full((n,), float(t), device=dev).clamp(min=1e-3)
            out = run(sp, wy, x, z, sg, tt)
            last = i == steps - 1

            # coordinates: reverse VE SDE step (Euler-Maruyama), projected onto Wyckoff subspaces
            sig_t = self.coord_sched.sigma(tt)[:, None, None]
            sig_s = self.coord_sched.sigma(torch.full_like(tt, float(s)))[:, None, None] if not last else torch.zeros_like(sig_t)
            var = (sig_t ** 2 - sig_s ** 2).clamp(min=0)
            score = -out["coords"] / sig_t
            on_sub = (sp != SPECIES_MASK) & (sp != SPECIES_NULL) & (wy != WY_NULL) & (wy != WY_MASK)
            noise = torch.randn(x.shape, device=dev, generator=generator) if not last else torch.zeros_like(x)
            x = wrap01(x + self._project_disp(var * score + var.sqrt() * noise, wy, on_sub))

            # lattice: DDIM step
            ab_t = self.lat_sched.alpha_bar(tt)[:, None]
            ab_s = self.lat_sched.alpha_bar(torch.full_like(tt, float(s)))[:, None] if not last else torch.ones_like(ab_t)
            eps = out["lattice"] * self.tab_free[sg]
            z0 = ((z - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-5, 5)
            z = project_z(ab_s.sqrt() * z0 + (1 - ab_s).sqrt() * eps, sg, self.lat_mean, self.lat_std, self.tabs)

            # tokens: unmask with prob (t - s) / t
            masked = sp == SPECIES_MASK
            p_unmask = 1.0 if last else float((t - s) / t)
            u = torch.rand(n, K, device=dev, generator=generator) < p_unmask
            new = masked & u
            if new.any():
                spl = out["species"].masked_fill(~self.species_allowed[None, None], NEG) / temperature
                sp_new = torch.multinomial(torch.softmax(spl.reshape(n * K, -1), -1), 1,
                                           generator=generator).reshape(n, K)
                wyl = out["wyckoff"].masked_fill(~wy_allowed_nonnull[:, None, :], NEG) / temperature
                wy_new = torch.multinomial(torch.softmax(wyl.reshape(n * K, -1), -1), 1,
                                           generator=generator).reshape(n, K)
                wy_new = torch.where(sp_new == SPECIES_NULL, torch.full_like(wy_new, WY_NULL), wy_new)
                sp = torch.where(new, sp_new, sp)
                wy = torch.where(new, wy_new, wy)
                x = self._place(x, wy, new & (wy != WY_NULL))

        _, params = self._lattice(z, sg)
        out_list = []
        for b in range(n):
            keep = (sp[b] != SPECIES_NULL).cpu().numpy()
            out_list.append({
                "sg": int(sg[b]), "params": params[b].cpu().numpy().astype(np.float64),
                "species": (sp[b].cpu().numpy()[keep] - 1).astype(int),
                "frac": x[b].cpu().numpy()[keep].astype(np.float64),
                "wyckoff": wy[b].cpu().numpy()[keep].astype(int),
            })
        return out_list
