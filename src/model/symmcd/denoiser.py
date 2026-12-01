"""Symmetry-aware denoiser: message passing on the periodic radius graph of the expanded cell.

Nodes are asymmetric-unit sites. Each node i receives messages from every distinct copy
g(x_j) + n of every node j (space-group op g, lattice translation n) that lies within
``cutoff`` Å; all periodic copies are included, not only the nearest one, and copies that
coincide (sites on special positions) are counted once. Edge features are invariant: RBF(distance) + Fourier
features of the fractional displacement + lattice parameters, so the network is
E(3)-invariant and periodic; predicted coordinate noise lives in fractional space and
is projected onto each site's Wyckoff subspace by the model.
All layers are FiLM-modulated by (time + condition) embeddings.
"""
from __future__ import annotations

import torch
import torch.utils.checkpoint
from torch import nn

from src.model.conditioning import FiLM
from src.model.symmcd.diffusion import wrap_half


def mlp(i: int, h: int, o: int, act=nn.SiLU) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, o))


def envelope(d: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Cosine cutoff: 1 at d = 0, falls smoothly to exactly 0 at d = cutoff."""
    return 0.5 * (torch.cos(torch.pi * d / cutoff) + 1.0) * (d < cutoff)


class RBF(nn.Module):
    def __init__(self, n: int, cutoff: float):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0.0, cutoff, n))
        self.gamma = (n / cutoff) ** 2
        self.cutoff = cutoff

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (d[:, None] - self.mu) ** 2) * envelope(d, self.cutoff)[:, None]


def fourier(x: torch.Tensor, n_freq: int) -> torch.Tensor:
    k = torch.arange(1, n_freq + 1, device=x.device, dtype=x.dtype)
    a = 2 * torch.pi * x[..., None] * k
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def unique_images(img: torch.Tensor, ok: torch.Tensor, tol: float) -> torch.Tensor:
    """Mask (B,O,K) keeping one op per distinct symmetry image of each site.

    A site on a special position is mapped to the same point by every op of its stabilizer;
    without this, each of its neighbours would appear |stabilizer| times. Images are hashed
    on a 1/tol grid (mod 1); a point that straddles a grid boundary may survive twice, which
    only double-weights that one edge.
    """
    B, O, K, _ = img.shape
    q = int(round(1.0 / tol))
    g = torch.remainder(torch.round(img * q).long(), q)                       # B,O,K,3
    bk = (torch.arange(B, device=img.device)[:, None, None] * K
          + torch.arange(K, device=img.device)[None, None, :]).expand(B, O, K)
    key = ((bk * q + g[..., 0]) * q + g[..., 1]) * q + g[..., 2]
    idx = torch.arange(B * O * K, device=img.device).view(B, O, K)
    _, inv = torch.unique(key[ok], return_inverse=True)
    first = torch.full((int(inv.max()) + 1 if inv.numel() else 0,), B * O * K, device=img.device, dtype=torch.long)
    first = first.scatter_reduce(0, inv, idx[ok], reduce="amin")
    keep = torch.zeros(B * O * K, dtype=torch.bool, device=img.device)
    keep[first] = True
    return keep.view(B, O, K)


def image_offsets(lat: torch.Tensor, cutoff: float, max_images: int) -> torch.Tensor:
    """Integer cell offsets n (N,3) so that every periodic copy within ``cutoff`` is reached.

    For a displacement already wrapped to [-0.5, 0.5) along each axis, copies within r need
    |n_i| <= floor(r / h_i + 0.5), with h_i the cell height perpendicular to the other two axes.
    The batch maximum is used per axis and capped at ``max_images`` (noisy lattices early in
    sampling can be nearly flat).
    """
    out_dtype = lat.dtype
    lat = lat.double()   # float32 overflows (volume = a^3) long before a cell is absurd enough to be rejected
    vol = torch.det(lat).abs()                                                # B
    cross = torch.stack([torch.linalg.cross(lat[:, 1], lat[:, 2]),
                         torch.linalg.cross(lat[:, 2], lat[:, 0]),
                         torch.linalg.cross(lat[:, 0], lat[:, 1])], 1)        # B,3,3
    h = vol[:, None] / cross.norm(dim=-1).clamp(min=1e-6)                      # B,3
    n = torch.floor(cutoff / h.clamp(min=1e-6) + 0.5)
    # a non-finite cell (one runaway sample) must not break the whole batch: give it the cap
    n = torch.where(torch.isfinite(n), n, torch.full_like(n, float(max_images)))
    m = n.amax(0).clamp(min=0, max=max_images).long().tolist()
    rng = [torch.arange(-k, k + 1, device=lat.device, dtype=out_dtype) for k in m]
    return torch.cartesian_prod(*rng).reshape(-1, 3)


@torch.no_grad()
def build_edges(frac, active, sg, lat, R_all, T_all, n_ops, cutoff: float, max_images: int, dedup_tol: float):
    """Periodic radius graph over all symmetry images of the asymmetric unit.

    Node i receives an edge from every distinct copy g(x_j) + n (space-group op g, lattice
    translation n) that lies within ``cutoff`` Å, excluding i itself. Every copy is found,
    not only the nearest one, so cells smaller than 2 x cutoff are handled correctly.

    Returns dst (=i flat), src (=j flat), fractional displacement d (E,3), distance (E,), batch index (E,).
    """
    K = frac.shape[1]
    dev = frac.device
    O = int(n_ops[sg].max().item())
    R = R_all[sg, :O]                                                         # B,O,3,3
    T = T_all[sg, :O]                                                         # B,O,3
    img = torch.remainder(torch.einsum("boxy,bky->bokx", R, frac) + T[:, :, None, :], 1.0)   # B,O,K(j),3: R·x + t
    op_ok = torch.arange(O, device=dev)[None, :] < n_ops[sg][:, None]         # B,O
    ok = op_ok[:, :, None] & active[:, None, :]                               # B,O,K(j)
    src_ok = unique_images(img, ok, dedup_tol) & ok

    pair = src_ok[:, :, None, :] & active[:, None, :, None]                   # B,O,K(i),K(j)
    b, o, i, j = pair.nonzero(as_tuple=True)
    d0 = wrap_half(img[b, o, j] - frac[b, i])                                 # P,3
    offs = image_offsets(lat, cutoff, max_images)                             # N,3
    d = d0[:, None, :] + offs[None, :, :]                                     # P,N,3
    dist = torch.einsum("pnx,pxy->pny", d, lat[b]).norm(dim=-1)               # P,N
    valid = (dist < cutoff) & ~((dist < 1e-4) & (i == j)[:, None])
    p, n = valid.nonzero(as_tuple=True)
    bb = b[p]
    return bb * K + i[p], bb * K + j[p], d[p, n], dist[p, n], bb


class InteractionLayer(nn.Module):
    def __init__(self, H: int, edge_dim: int, cond_dim: int):
        super().__init__()
        self.msg = mlp(3 * H + edge_dim, H, H)
        self.upd = mlp(2 * H + 1, H, H)
        self.norm = nn.LayerNorm(H, elementwise_affine=False)
        self.film = FiLM(cond_dim, H)

    def forward(self, h, dst, src, e, lat_e, env, deg, c_node):
        """Envelope-weighted message passing.

        Each message is scaled by the cosine envelope of its edge, and the sum is divided by
        (1 + sum of envelopes). A neighbour crossing the cutoff therefore fades out smoothly
        instead of switching off. log(1 + sum of envelopes) is passed on as a soft coordination
        number, which a plain mean would hide. Messages are accumulated in float32 so the layer
        also works under bf16 autocast (index_add_ needs matching dtypes).
        """
        m = self.msg(torch.cat([h[dst], h[src], e, lat_e], -1)).float() * env[:, None]
        agg = torch.zeros(h.shape, device=h.device, dtype=torch.float32).index_add_(0, dst, m)
        agg = agg / (1.0 + deg)[:, None]
        h = h + self.upd(torch.cat([h, agg.to(h.dtype), torch.log1p(deg)[:, None].to(h.dtype)], -1))
        return self.film(self.norm(h), c_node)


N_LAT_EXTRA = 2   # lattice-head inputs: log(1 + real sites), log(1 + estimated atoms per conventional cell)


class SymmCDDenoiser(nn.Module):
    def __init__(self, mcfg, n_species: int, n_wyck: int, cond_dim: int):
        super().__init__()
        H = int(mcfg.hidden)
        self.cutoff = float(mcfg.cutoff)
        self.max_images = int(mcfg.max_cell_images)
        self.dedup_tol = float(mcfg.image_dedup_tol)
        self.n_freq = int(mcfg.n_fourier)
        self.grad_checkpoint = bool(mcfg.get("grad_checkpoint", False))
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
        self.head_l = mlp(2 * H + cond_dim + N_LAT_EXTRA, H, 6)

    def graph(self, frac, active, sg, lat_mat, ops) -> dict:
        """Edges and edge features, always computed in float32 (outside autocast).

        Depends only on positions, lattice, space group and which slots are real, so it can be
        shared by the conditional and unconditional passes of classifier-free guidance.
        """
        with torch.autocast(device_type=frac.device.type, enabled=False):
            frac, lat_mat = frac.float(), lat_mat.float()
            dst, src, d, dist, eb = build_edges(frac, active, sg, lat_mat, *ops, cutoff=self.cutoff,
                                                max_images=self.max_images, dedup_tol=self.dedup_tol)
            e = torch.cat([self.rbf(dist), fourier(d, self.n_freq)], -1)
            env = envelope(dist, self.cutoff)
            deg = torch.zeros(frac.shape[0] * frac.shape[1], device=frac.device).index_add_(0, dst, env)
        return {"dst": dst, "src": src, "e": e, "env": env, "deg": deg, "eb": eb}

    def forward(self, species, wyck, frac, lat_z, lat_mat, sg, active, c, ops, lat_extra, graph=None):
        B, K = species.shape
        g = graph if graph is not None else self.graph(frac, active, sg, lat_mat, ops)
        h = self.sp_emb(species) + self.wy_emb(wyck) + self.sg_emb(sg)[:, None] + self.pos(fourier(frac, self.n_freq))
        h = h.reshape(B * K, -1)
        c_node = c[:, None, :].expand(B, K, c.shape[-1]).reshape(B * K, -1)
        h = self.in_film(h, c_node)
        lat_h = self.lat(lat_z)
        lat_e = lat_h[g["eb"]]
        for layer in self.layers:
            args = (h, g["dst"], g["src"], g["e"], lat_e, g["env"], g["deg"], c_node)
            if self.grad_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(layer, *args, use_reentrant=False)
            else:
                h = layer(*args)
        sp = self.head_sp(h).reshape(B, K, -1)
        wy = self.head_wy(h).reshape(B, K, -1)
        x = self.head_x(h).reshape(B, K, 3)
        hg = h.reshape(B, K, -1)
        w = active.to(hg.dtype)[..., None]
        pooled = (hg * w).sum(1) / w.sum(1).clamp(min=1.0)
        lat = self.head_l(torch.cat([pooled, lat_h, c, lat_extra.to(pooled.dtype)], -1))
        return {"species": sp, "wyckoff": wy, "coords": x, "lattice": lat, "n_edges": g["dst"].shape[0], "graph": g}
