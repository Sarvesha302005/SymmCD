"""Symmetry-aware denoiser: message passing on the periodic radius graph of the expanded cell.

Nodes are asymmetric-unit sites. Each node i receives messages from every symmetry image
g(x_j) of every node j (all ops of the space group) that lies within ``cutoff`` Å under
the minimum-image convention. Edge features are invariant: RBF(distance) + Fourier
features of the fractional displacement + lattice parameters, so the network is
E(3)-invariant and periodic; predicted coordinate noise lives in fractional space and
is projected onto each site's Wyckoff subspace by the model.
All layers are FiLM-modulated by (time + condition) embeddings.
"""
from __future__ import annotations

import torch
from torch import nn

from src.model.conditioning import FiLM
from src.model.symmcd.diffusion import wrap_half


def mlp(i: int, h: int, o: int, act=nn.SiLU) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, o))


class RBF(nn.Module):
    def __init__(self, n: int, cutoff: float):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0.0, cutoff, n))
        self.gamma = (n / cutoff) ** 2
        self.cutoff = cutoff

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        env = 0.5 * (torch.cos(torch.pi * d / self.cutoff) + 1.0) * (d < self.cutoff)
        return torch.exp(-self.gamma * (d[:, None] - self.mu) ** 2) * env[:, None]


def fourier(x: torch.Tensor, n_freq: int) -> torch.Tensor:
    k = torch.arange(1, n_freq + 1, device=x.device, dtype=x.dtype)
    a = 2 * torch.pi * x[..., None] * k
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


@torch.no_grad()
def build_edges(frac, active, sg, lat, R_all, T_all, n_ops, cutoff: float):
    """Dense candidate pairs (b, op, i, j) filtered by activity + radius cutoff.

    Returns dst (=i flat), src (=j flat), fractional displacement d (E,3), distance (E,).
    """
    B, K, _ = frac.shape
    O = int(n_ops[sg].max().item())
    R = R_all[sg, :O]                                    # B,O,3,3
    T = T_all[sg, :O]                                    # B,O,3
    img = torch.einsum("boxy,bky->boky", R, frac) + T[:, :, None, :]   # B,O,K(j),3
    d = wrap_half(img[:, :, None, :, :] - frac[:, None, :, None, :])   # B,O,K(i),K(j),3
    cart = torch.einsum("boijx,bxy->boijy", d, lat)
    dist = cart.norm(dim=-1)                             # B,O,K,K
    op_ok = torch.arange(O, device=frac.device)[None, :] < n_ops[sg][:, None]
    eye = torch.eye(K, dtype=torch.bool, device=frac.device)
    valid = (op_ok[:, :, None, None] & active[:, None, :, None] & active[:, None, None, :]
             & (dist < cutoff) & ~((dist < 1e-4) & eye[None, None]))
    b, o, i, j = valid.nonzero(as_tuple=True)
    return b * K + i, b * K + j, d[b, o, i, j], dist[b, o, i, j], b


class InteractionLayer(nn.Module):
    def __init__(self, H: int, edge_dim: int, cond_dim: int):
        super().__init__()
        self.msg = mlp(3 * H + edge_dim, H, H)
        self.upd = mlp(2 * H, H, H)
        self.norm = nn.LayerNorm(H, elementwise_affine=False)
        self.film = FiLM(cond_dim, H)

    def forward(self, h, dst, src, e, lat_e, c_node):
        m = self.msg(torch.cat([h[dst], h[src], e, lat_e], -1))
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        cnt = torch.zeros(h.shape[0], 1, device=h.device, dtype=h.dtype).index_add_(
            0, dst, torch.ones(dst.shape[0], 1, device=h.device, dtype=h.dtype))
        agg = agg / cnt.clamp(min=1.0)
        h = h + self.upd(torch.cat([h, agg], -1))
        return self.film(self.norm(h), c_node)


class SymmCDDenoiser(nn.Module):
    def __init__(self, mcfg, n_species: int, n_wyck: int, cond_dim: int):
        super().__init__()
        H = int(mcfg.hidden)
        self.cutoff = float(mcfg.cutoff)
        self.n_freq = int(mcfg.n_fourier)
        self.sp_emb = nn.Embedding(n_species, H)
        self.wy_emb = nn.Embedding(n_wyck, H)
        self.sg_emb = nn.Embedding(231, H)
        self.pos = nn.Linear(6 * self.n_freq, H)
        self.lat = mlp(6, H, H)
        self.rbf = RBF(int(mcfg.n_rbf), self.cutoff)
        edge_dim = int(mcfg.n_rbf) + 6 * self.n_freq
        self.layers = nn.ModuleList([InteractionLayer(H, edge_dim, cond_dim) for _ in range(int(mcfg.layers))])
        self.in_film = FiLM(cond_dim, H)
        self.head_sp = mlp(H, H, n_species)
        self.head_wy = mlp(H, H, n_wyck)
        self.head_x = mlp(H, H, 3)
        self.head_l = mlp(2 * H + cond_dim, H, 6)

    def forward(self, species, wyck, frac, lat_z, lat_mat, sg, active, c, ops):
        B, K = species.shape
        h = self.sp_emb(species) + self.wy_emb(wyck) + self.sg_emb(sg)[:, None] + self.pos(fourier(frac, self.n_freq))
        h = h.reshape(B * K, -1)
        c_node = c[:, None, :].expand(B, K, c.shape[-1]).reshape(B * K, -1)
        h = self.in_film(h, c_node)
        lat_h = self.lat(lat_z)
        dst, src, d, dist, eb = build_edges(frac, active, sg, lat_mat, *ops, cutoff=self.cutoff)
        e = torch.cat([self.rbf(dist), fourier(d, self.n_freq)], -1)
        lat_e = lat_h[eb]
        for layer in self.layers:
            h = layer(h, dst, src, e, lat_e, c_node)
        sp = self.head_sp(h).reshape(B, K, -1)
        wy = self.head_wy(h).reshape(B, K, -1)
        x = self.head_x(h).reshape(B, K, 3)
        hg = h.reshape(B, K, -1)
        w = active.float()[..., None]
        pooled = (hg * w).sum(1) / w.sum(1).clamp(min=1.0)
        lat = self.head_l(torch.cat([pooled, lat_h, c], -1))
        return {"species": sp, "wyckoff": wy, "coords": x, "lattice": lat, "n_edges": dst.shape[0]}
