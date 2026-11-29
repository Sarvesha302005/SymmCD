# Four published crystal diffusion models vs ours: a code-level comparison, focused on training

Everything in this report was read from the source code of the four official repositories, cloned into
[`external/baselines/`](../external/baselines/). Paper claims are not used where the code says otherwise. The repos were
cloned **without their `data/` folders and large binaries** (no datasets, no checkpoints), and **none of their code was
run**. `external/` is in `.gitignore`.

| Folder | Model | Paper | Repo @ commit | Files read |
|---|---|---|---|---|
| `cdvae/` | **CDVAE** | Xie et al., ICLR 2022 | `txie-93/cdvae` @ `f857f59` | `cdvae/pl_modules/model.py`, `conf/model/vae.yaml`, `conf/optim/default.yaml` |
| `diffcsp/` | **DiffCSP** | Jiao et al., NeurIPS 2023 | `jiaor17/DiffCSP` @ `7121d15` | `diffcsp/pl_modules/diffusion_w_type.py`, `cspnet.py`, `diff_utils.py`, `conf/**` |
| `mattergen/` | **MatterGen** | Zeni et al., Nature 2025 | `microsoft/mattergen` @ `9242366` | `diffusion/diffusion_module.py`, `common/loss.py`, `common/diffusion/corruption.py`, `property_embeddings.py`, `adapter.py`, `common/gemnet/gemnet_ctrl.py`, `scripts/finetune.py`, `conf/**`, `sampling_conf/**` |
| `symmcd/` | **SymmCD** | Levy et al., ICLR 2025 | `sibasmarak/SymmCD` @ `56c2166` | `symmcd/pl_modules/discrete_diffusion_w_site_symm.py`, `cspnet.py`, `conf/**`, `scripts/generation.py` |
| (this repo) | **Ours** | – | – | [`src/model/symmcd/model.py`](../src/model/symmcd/model.py), [`diffusion.py`](../src/model/symmcd/diffusion.py), [`src/train/common.py`](../src/train/common.py), [`regime_b.py`](../src/train/regime_b.py), [`configs/train/default.yaml`](../configs/train/default.yaml) |

For SymmCD, the model its README trains for generation is `model=discrete_diffusion_w_site_symm`, so that is the file
compared here. Paths below are relative to `external/baselines/`.

**Contents**

1. [The family tree, in one picture](#1-the-family-tree-in-one-picture)
2. [Architecture of each model](#2-architecture-of-each-model)
3. [Training: the single training step, side by side](#3-training-the-single-training-step-side-by-side) ← main section
4. [Training: corruption of each variable](#4-training-how-each-variable-is-corrupted)
5. [Training: loss terms and weights](#5-training-loss-terms-and-weights)
6. [Training: optimisation recipe](#6-training-the-optimisation-recipe)
7. [Training: conditioning and fine-tuning](#7-training-conditioning-classifier-free-guidance-and-fine-tuning)
8. [Sampling (short)](#8-sampling-short)
9. [What this means for our training: findings and recommendations](#9-what-this-means-for-our-training)
10. [Corrections to earlier docs](#10-corrections-to-earlier-documents)

---

## 1. The family tree, in one picture

```
 2022  CDVAE ─── VAE + score-matching decoder (only coordinates and types are "diffused";
   │             lattice and atom count come from the VAE latent, in one shot)
   │
 2023  DiffCSP ─ first *joint* diffusion of lattice + fractional coords (+ types).
   │             Introduced: wrapped-normal score on the torus, CSPNet denoiser.
   │       ├───────────────────────────────┐
 2025  SymmCD                         MatterGen
       = DiffCSP code base              = new code base (Microsoft)
       + asymmetric unit + site-        + GemNet-T denoiser, D3PM masked types,
         symmetry tokens + k-lattice      density-aware lattice prior,
       + space group as condition         property adapters + classifier-free guidance
                 │                                   │
                 └──────────────┬────────────────────┘
                              Ours
              SymmCD's *representation* (asymmetric unit, Wyckoff, space group)
            + MatterGen's *training ideas* (masked discrete diffusion, CFG dropout,
              pretrain → conditional fine-tune, zero-init conditioning layers)
            + battery conditions (ion, voltage, capacity, e_hull, ΔV) and row weights
```

The direct code lineage is checkable: SymmCD's `discrete_diffusion_w_site_symm.py` keeps DiffCSP's `CSPDiffusion` class
name, `BaseModule`, `SinusoidalTimeEmbeddings`, `d_log_p_wrapped_normal` coordinate target and predictor-corrector loop
almost line for line. Our code shares **no lines** with any of the four (it is a separate implementation), but it
reuses their ideas, as listed in §9.

---

## 2. Architecture of each model

### 2.1 What the network sees and outputs

| | CDVAE | DiffCSP | SymmCD | MatterGen | Ours |
|---|---|---|---|---|---|
| Unit generated | full cell | full cell | **asymmetric unit** | full cell | **asymmetric unit** |
| Encoder | DimeNet++ → latent z (256) | – | – | – | – |
| Denoiser | GemNet (decoder) | CSPNet, 6 layers × 512 | CSPNet, **8 × 1024** (`conf/model/decoder/cspnet.yaml`) | GemNet-T, 4 blocks × 512 | own message-passing net, 8 × 1024 (~80M params) |
| Graph | radius 7 Å, ≤ 20 neighbours | **fully connected** (`edge_style: fc`) | fully connected over representatives | radius 7 Å, ≤ 50 neighbours, up to 5 cell images per axis | radius 6 Å over **every symmetry copy** of every site |
| Edge features | distances + angles (GemNet) | Fourier of fractional difference (128 freqs) + lattice inner products L·Lᵀ | Fourier of fractional difference + k-vector | distances, angles, triplets (GemNet-T) | RBF distances + Fourier of fractional offsets + lattice |
| Time input | noise level σ | sinusoidal t (256) | sinusoidal t (10) ⊕ space-group MLP (512) | noise-level encoding | sinusoidal t, through FiLM |
| Condition input | optional property head on z | – | **space group** (397-dim descriptor → MLP) | property embeddings added through **adapter layers** | ion, voltage, capacity, e_hull, ΔV (+ source) → **FiLM in every layer** |
| Outputs | coord score (Cartesian), type logits | ε for lattice (3×3), coord score, ε for types (100) | ε for k (6), coord score, type logits (94 + dummy), site-symmetry logits (15 × 13) | lattice score (as a stress-like 3×3), coord score, type logits | ε for lattice (6), coord ε (projected), species logits, Wyckoff logits, + separate **space-group head** |

### 2.2 Block diagrams

```
CDVAE                                    DiffCSP / SymmCD                          MatterGen / Ours
─────                                    ────────────────                          ───────────────
crystal ─▶ DimeNet++ ─▶ μ, σ ─▶ z        (L_t, X_t, A_t [, S_t], t [, G])         (L_t, X_t, A_t [, W_t], t, y)
                                 │                    │                                    │
          MLP(z) ─▶ N atoms      │          CSPNet layer × 6 (8)                 GemNet-T block × 4      ┐ ours:
          MLP(z) ─▶ lengths,ang. │          h_i ← h_i + MLP(h_i,                 h ← h + mixin(adapt(h,y))│ h ← FiLM(h, c(y,t))
          MLP(z) ─▶ composition  │              mean_j φ(h_i,h_j,L,Δx_ij))       h ← interaction(h, rbf…) │ h ← MP(h, rbf, Δx)
                                 ▼                    │                                    │                ┘
          GemNet(z, X̃, Ã) ─▶ score_X,       heads: ε_L, s_X, ε_A [, S]          heads: s_L, s_X, logits_A [, W, G]
                              logits_A
```

### 2.3 Methodology in one line each

- **CDVAE:** learn a latent space with a VAE; decode lattice and composition in one shot, then denoise coordinates and
  types with annealed Langevin dynamics (NCSN-style score matching, 50 noise levels).
- **DiffCSP:** joint DDPM over lattice matrix and one-hot types plus a score-based wrapped-normal process on fractional
  coordinates; predictor-corrector sampler.
- **SymmCD:** DiffCSP's process applied to the asymmetric unit, plus a discrete (DiGress-style) diffusion over atom
  types and site symmetries, conditioned on a space group sampled from the training set; the full cell is rebuilt by
  symmetry at the end.
- **MatterGen:** score-based SDEs for lattice (VP, density-aware) and coordinates (wrapped VE), absorbing-mask D3PM for
  types; pretrain unconditionally, then fine-tune with property adapters and classifier-free guidance.
- **Ours:** SymmCD-style asymmetric unit + Wyckoff tokens, MatterGen-style masked discrete diffusion and CFG, with
  symmetry projection applied at every training and sampling step, trained in two regimes (A: unconditional-ish
  pretrain; B: battery-conditioned fine-tune).

---

## 3. Training: the single training step, side by side

Every diffusion model's training step has the same five beats. The table names the code that does each beat; the
excerpts follow.

| Beat | CDVAE | DiffCSP | SymmCD | MatterGen | Ours |
|---|---|---|---|---|---|
| ① sample noise level | `torch.randint(0, 50)` per crystal | `uniform_sample_t` → integer 1..1000 | same as DiffCSP | `UniformTimestepSampler(min_t=1e-5, max_t=1)` (continuous) | `torch.rand(B)·(1−1e-3)+1e-3` (continuous) |
| ② corrupt data | Gaussian on Cartesian coords; types blended with predicted composition | DDPM on L and one-hot A; wrapped VE on X | DDPM on k (masked); wrapped VE on X; categorical noise on A, S | `corruption.sample_marginal` (3 SDEs/D3PM) | mask tokens; projected wrapped VE on X; DDPM on z-lattice |
| ③ network call | `decoder(z, X̃, Ã, …)` | `decoder(time_emb, A_t, X_t, L_t, …)` | `decoder(time_emb⊕sg_emb, A_t, X_t, k_t, L_t, …, S_t)` | `self.model(noisy_batch, t)` | `self._forward(sp_in, wy_in, x_t, z_t, sg, t, cvals, cpres)` |
| ④ target | displacement / σ² | ε (lattice, types), wrapped score / √σ_norm (coords) | ε on free k, wrapped score, **clean** A and S | `score_times_std` (coords, cell), clean logits (types) | ε (lattice), σ·score (coords, projected), clean tokens |
| ⑤ reduce | weighted sum, mean over batch | weighted sum of MSEs | weighted sum of MSE + CE | weighted **sum**, per-field | per-crystal weighted sum, then **× row weight**, normalised |

### 3.1 DiffCSP: `diffcsp/diffcsp/pl_modules/diffusion_w_type.py:83`

```python
times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)            # ① integer t
c0 = torch.sqrt(alphas_cumprod); c1 = torch.sqrt(1. - alphas_cumprod)
input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l        # ② DDPM on 3×3 L
input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.                # ② wrapped VE
atom_type_probs = (c0... * gt_atom_types_onehot + c1... * rand_t)                # ② DDPM on one-hot types
pred_l, pred_x, pred_t = self.decoder(time_emb, atom_type_probs, input_frac_coords, input_lattice, ...)  # ③
tar_x = d_log_p_wrapped_normal(sigmas_per_atom * rand_x, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)  # ④
loss = cost_lattice * mse(pred_l, rand_l) + cost_coord * mse(pred_x, tar_x) + cost_type * mse(pred_t, rand_t)  # ⑤
```

Types are treated as **continuous** vectors and denoised with MSE (no cross-entropy). The coordinate target is the
wrapped-normal score, normalised by its expected magnitude (`sigmas_norm`) so that every noise level has a similar loss
scale.

### 3.2 SymmCD: `symmcd/symmcd/pl_modules/discrete_diffusion_w_site_symm.py:504`

```python
spacegroup_emb = self.spacegroup_embedding(batch.sg_condition.reshape(-1, SG_CONDITION_DIM))
time_emb = torch.cat([self.time_embedding(times), spacegroup_emb], dim=-1)      # space group = condition
input_ks = c0[:, None] * ks + c1[:, None] * rand_ks
input_ks = mask_ks(input_ks, ks_mask, ks_add)                                    # ② lattice: constrained k
input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.                # ② same wrapped VE as DiffCSP
atom_type_noised_probs = self.discrete_noise.apply_atom_noise(onehot, times)     # ② x·Q̄_t (DiGress)
site_symm_noised_probs = self.discrete_noise.apply_site_symm_noise(ss, times, batch.spacegroup)
atom_types_noised, site_symms_noised = self.discrete_noise.sample_discrete_features(...)
pred_lattice, pred_x, pred_t_logit, pred_symm_logit = self.decoder(time_emb, atom_types_t, input_frac_coords,
                                              lattice_feats, input_lattice, ..., site_symm_probs=symm_t)   # ③
loss_lattice = F.mse_loss(pred_lattice, ks_mask * rand_ks)                       # ④ ε only on free k
loss_type, loss_symm = self.discrete_noise.discrete_loss(atom_types, site_symm.argmax(-1), pred_t, pred_symm)  # CE on x0
loss = 5·loss_lattice + 1·loss_coord + 0.1·loss_type + 10·loss_symm              # ⑤ (weights from config)
```

The discrete noise is `Q̄_t = ᾱ_t·I + (1−ᾱ_t)·1·mᵀ` (`q_t_bar`, line 98), where `m` is the **training-set marginal** of
atom types, and for site symmetry a **per-space-group** marginal (`site_symm_prior_per_sg`). A masked prior exists
(`DiscreteNoiseMasked`, `prior: masked`), but the shipped config uses `prior: marginal`.

### 3.3 CDVAE: `cdvae/cdvae/pl_modules/model.py:310`

```python
mu, log_var, z = self.encode(batch)                                              # VAE encoder
(pred_num_atoms, pred_lengths_and_angles, ..., pred_composition_per_atom) = self.decode_stats(z, ..., teacher_forcing)
noise_level = torch.randint(0, self.sigmas.size(0), (B,))                        # ① one of 50 σ levels
atom_type_probs = one_hot(types) + pred_composition_probs * type_sigma           # ② blend with predicted composition
cart_coords = frac_to_cart(frac, pred_lengths, pred_angles) + randn * sigma      # ② Gaussian in Cartesian space
pred_cart_coord_diff, pred_atom_types = self.decoder(z, noisy_frac, rand_types, ...)  # ③
target = min_image_displacement(clean, noisy) / sigma**2                         # ④ (coord_loss, line 490)
loss = 1·natom + 10·lattice + 10·coord + 1·type + 0.01·KL + 1·composition         # ⑤ (line 566)
```

Only coordinates and types are "diffused". The lattice is regressed from z (teacher-forced early in training:
`teacher_forcing_max_epoch`), which is why CDVAE is usually described as a VAE with a score-matching decoder.

### 3.4 MatterGen: `mattergen/mattergen/diffusion/diffusion_module.py:60`

```python
batch = self.pre_corruption_fn(batch)          # CFG: SetEmbeddingType(p_unconditional=0.2) picks cond/uncond embedding
noisy_batch, t = self._corrupt_batch(batch)    # ① t ~ U(1e-5, 1); ② corruption.sample_marginal(batch, t)
score_model_output = self.model(noisy_batch, t)                                   # ③ GemNetTDenoiser
loss, metrics = self.loss_fn(multi_corruption=self.corruption, batch=batch,
                             noisy_batch=noisy_batch, score_model_output=score_model_output, t=t)  # ④⑤ MaterialsLoss
```

The corruption is fully declarative (`conf/lightning_module/diffusion_module/corruption/default.yaml`):

```yaml
pos:   NumAtomsVarianceAdjustedWrappedVESDE   {wrapping_boundary: 1.0, sigma_max: 5.0}   # σ scaled by N^(-1/3)
cell:  LatticeVPSDE {beta_min: 0.1, beta_max: 20, limit_density: <dataset avg>, limit_var_scaling_constant: 0.25}
atomic_numbers: D3PMCorruption → MaskDiffusion {dim: 101, num_steps: 1000}             # absorbing mask
```

and the loss (`common/loss.py`, `diffusion_module/default.yaml`) is `reduce: sum`, weights
`cell 1.0 / pos 0.1 / atomic_numbers 1.0`, with a D3PM hybrid term `λ = 0.01`.

### 3.5 Ours: [`src/model/symmcd/model.py:94`](../src/model/symmcd/model.py#L94)

```python
t = torch.rand(B, device=dev) * (1 - 1e-3) + 1e-3                                # ① continuous, like MatterGen
m = torch.rand(B, K, device=dev) < t[:, None]                                    # ② absorbing mask, like MatterGen
sp_in = torch.where(m, SPECIES_MASK, species); wy_in = torch.where(m, WY_MASK, wy)    #    …species AND Wyckoff together
disp = self._project_disp(sigma * torch.randn_like(x0), wy, on_sub)              # ② wrapped VE, projected onto site
x_t = wrap01(x0 + disp)
tgt_x = self._project_disp(self.coord_sched.eps_target(wrap_half(x_t - x0), sigma), wy, on_sub)   # ④
eps_l = torch.randn_like(z0) * free                                              # ② DDPM on free lattice params only
z_t = project_z(ab.sqrt() * z0 + (1 - ab).sqrt() * eps_l, sg, ...)
cpres = drop_conditions(batch["cond_present"], p_uncond, p_field)                # CFG dropout (0.15 all, 0.05 per field)
out = self._forward(sp_in, wy_in, x_t, z_t, sg, t, batch["cond_values"], cpres)  # ③
l_sg = F.cross_entropy(self.sg_head(self.cond(cvals, cpres)), sg - 1)            # extra: p(space group | conditions)
per = lw.sg*l_sg + lw.wyckoff*l_wy + lw.species*l_sp + lw.coords*l_x + lw.lattice*l_l   # ⑤ all weights 1.0
loss = (per * w_row).sum() / w_row.sum()                                         #    × per-row data-quality weight
```

### 3.6 Reading the five excerpts together

- **Beats ①–⑤ are identical in all four diffusion models and ours.** This is the strongest evidence that our training
  is a standard crystal diffusion objective, not a bespoke one.
- **Coordinates:** DiffCSP, SymmCD, MatterGen and ours all use the *same* object, a wrapped normal on the unit torus
  with a VE schedule. The differences are only in scaling (DiffCSP/SymmCD `sigmas_norm`; MatterGen N^(-1/3); ours
  `σ·score`, i.e. an ε-like target) and in our **projection** onto the Wyckoff subspace.
- **Discrete variables:** three generations are visible. DiffCSP treats one-hot types as continuous (MSE); SymmCD uses
  categorical noise toward the data marginal (CE on x₀); MatterGen and ours use the absorbing mask (CE on masked
  positions only).
- **Lattice:** DiffCSP noises the raw 3×3 matrix; SymmCD noises a 6-number k and masks the constrained ones; MatterGen
  uses a VP SDE whose limit is a cube of the dataset's average density; ours noises 6 standardised
  `[ln a, ln b, ln c, α, β, γ]` and masks the constrained ones (closest to SymmCD).

---

## 4. Training: how each variable is corrupted

| Variable | CDVAE | DiffCSP | SymmCD | MatterGen | Ours |
|---|---|---|---|---|---|
| Time | 50 discrete σ levels | 1000 discrete steps | 1000 discrete steps | continuous [1e-5, 1] | continuous [1e-3, 1] |
| Lattice | **not diffused** (MLP from z) | DDPM, cosine (s = 0.008), full 3×3 | DDPM, cosine, 6-number k, constrained entries masked (`mask_ks`) | VP SDE β 0.1→20, symmetric noise, prior mean set by **average density × N** | DDPM, cosine (s = 0.008), z-scored 6 params, constrained entries masked + `project_z` |
| Coordinates | Gaussian in Cartesian Å, σ 10 → 0.01 (geometric, 50) | wrapped VE on fractional, σ 0.005 → 0.5 (geometric) | **same as DiffCSP** | wrapped VE, σ_max 5.0 × **N^(-1/3)** | wrapped VE, σ 0.005 → 0.5 (geometric, like DiffCSP), **projected onto the Wyckoff subspace** |
| Atom types | one-hot + σ·(predicted composition), resampled | continuous DDPM on one-hot (100 dims) | categorical, toward training marginal | absorbing mask (D3PM, 101 classes) | absorbing mask |
| Site symmetry | – | – | categorical toward **per-space-group** marginal, 15 axes × 13 classes | – | absorbing mask on a **Wyckoff token**, same mask as species |
| Space group | – | – | **condition**, not diffused | optional condition | **predicted** by a classifier head from conditions (not diffused) |
| Number of atoms | predicted from z | taken from data / sampled from p(N) | sampled from p(N ∣ G), plus "dummy" representatives that can vanish | sampled from p(N) | 24 slots; `NULL` slots are learned and vanish |

---

## 5. Training: loss terms and weights

| Term | CDVAE | DiffCSP | SymmCD | MatterGen | Ours |
|---|---|---|---|---|---|
| Lattice | MSE on lengths/angles **× 10** | MSE on ε **× 1** | MSE on masked ε_k **× 5** | DSM on cell score **× 1.0** | MSE on masked ε **× 1** |
| Coordinates | σ²-weighted DSM **× 10** | MSE on normalised score **× 1** | same **× 1** | wrapped-normal DSM **× 0.1** | MSE on projected σ·score **× 1** |
| Atom types | CE / σ **× 1** (+ composition CE × 1) | MSE on ε **× 20** | CE on x₀ **× 0.1** | D3PM CE + 0.01·VB **× 1.0** | CE on masked slots **× 1** |
| Site symmetry | – | – | CE on x₀, mean of 15 axes, **× 10** | – | CE on masked slots, restricted to the group's tokens, **× 1** |
| Space group | – | – | – | – | CE of `sg_head` **× 1** |
| Other | N atoms CE × 1, KL × 0.01 | – | – | – | – |
| Per-sample weight | none | none | none | none | **row `weight`** (DFT 1.0, cross-db pair 0.5, Energy-GNoME 0.3 × confidence) |
| Reduction | mean per crystal → mean | `F.mse_loss` mean over all elements | mean | **sum** per sample over fields | per-crystal mean, then weighted mean over batch |

Two things stand out. **First, every published model tunes its loss weights, and the weights differ by up to 200×**
(DiffCSP types × 20 vs SymmCD types × 0.1). That is because each model's terms have different natural scales: MSE on a
100-dim ε vs CE on 94 classes. **Second, ours is the only one with all weights at 1.0** and the only one with
per-sample weights. See §9.

---

## 6. Training: the optimisation recipe

All four published models train with **PyTorch Lightning**: `trainer.fit(...)` in their `run.py`, configured by Hydra
YAML. Ours uses a hand-written PyTorch loop ([`train_loop`, `src/train/common.py:90`](../src/train/common.py#L90)) with
the same pieces called explicitly.

| Setting | CDVAE | DiffCSP | SymmCD | MatterGen | Ours (Regime A / B) |
|---|---|---|---|---|---|
| Optimiser | Adam | Adam | Adam | Adam | **AdamW** (weight decay 0.0, so Adam in effect) |
| Peak LR | 1e-3 | 1e-3 | 1e-3 | 1e-4 | 3e-4 / 1e-4 |
| LR schedule | ReduceLROnPlateau (×0.6, patience 30, min 1e-4) on `val_loss` | same | same, min 1e-6 | ReduceLROnPlateau (×0.6, patience 100, min 1e-6) on `loss_train` | **linear warmup (5 k / 1 k steps) + cosine to 5%** |
| Batch size | 256 | 256 | 512 | 512 (global, split over GPUs) | **64 / 32** |
| Length | 1000 epochs | 1000 epochs (MP-20) | 2000 epochs | 2200 epochs (Alex-MP-20) | 300 k / 50 k **steps** |
| Approx. optimiser steps* | ~100 k | ~100 k | ~100 k | ~2.6 M | 300 k / 50 k |
| Gradient clipping | by value 0.5 | **by value 0.5** | by value 0.5 | by value 0.5 | **by norm 1.0** |
| Precision | fp32 | fp32 | fp32 | fp32 | bf16 autocast on CUDA |
| EMA of weights | no | no | no | no (none found in code) | **yes, 0.999** (sampling uses EMA) |
| Checkpoint kept | best `val_loss` | best `val_loss` | best **sampled validity** (`monitor_metric: valid`, max) + last | best `loss_val` + last | **latest only** (val loss logged, not used) |
| In-training generation check | no | no | **yes**, `simple_gen_evaluation()` every `eval_every_epoch` | no | once, after training (256 samples) |
| Resume | Lightning | Lightning | Lightning | `auto_resume: True` | not implemented (restarts) |
| Seed | 42 | 42 | 42, `deterministic: True` | – | `cfg.seed` (+1 for B) |

\* Estimated as epochs × (training crystals / batch). MP-20 has ~27 k training crystals; Alex-MP-20 has ~600 k. Ours
assumes LeMat after cleaning; the real count comes from `reports/counts.md` after the `counts` stage.

---

## 7. Training: conditioning, classifier-free guidance and fine-tuning

This is where MatterGen is the only published model comparable to ours. CDVAE has an optional property head on z,
DiffCSP has none, and SymmCD conditions only on the space group.

### 7.1 How conditions enter the network

| | MatterGen | Ours |
|---|---|---|
| Condition encoding | per property: `NoiseLevelEncoding` (sinusoidal) for scalars, embeddings for categorical; scaled by `StandardScalerTorch` | ion → learned embedding; voltage, capacity, e_hull, ΔV → Gaussian RBF over a fixed range; `ConditionEncoder` sums them |
| Injection point | before each GemNet-T block: `h = h + mixin(adapt([h, cond]))` (`gemnet_ctrl.py:195`) | inside each layer: `h = h·(1+γ(c)) + β(c)` ([`FiLM`, `conditioning.py:74`](../src/model/conditioning.py#L74)) |
| Zero-init | **yes**: `nn.init.zeros_(mixin_layers[-1].weight)` (`gemnet_ctrl.py:64`) | **yes**: FiLM weights and biases zeroed |
| Effect of zero-init | fine-tuning starts as the exact pretrained model | Regime B starts as the exact Regime A model |

Both designs follow the same rule ("ControlNet / adaLN-Zero"): a new condition must not change the pretrained model
until training teaches it to.

### 7.2 Classifier-free guidance dropout during training

| | MatterGen (`property_embeddings.py:125`, `SetEmbeddingType`) | Ours ([`drop_conditions`, `src/model/cfg.py:7`](../src/model/cfg.py#L7)) |
|---|---|---|
| Probability | `p_unconditional = 0.2` | `p_uncond = 0.15` for all fields at once, plus `p_field_drop = 0.05` per field |
| Field-wise dropout | off (`dropout_fields_iid: false`): all fields dropped together | **on**: lets sampling with only some conditions (e.g. ion + voltage, no capacity) stay in distribution |
| Missing values | NaN → always unconditional embedding | `cond_present = 0` → null embedding |
| Guidance at sampling | `guidance_scale` γ (default 0.0 in `sampling_conf/default.yaml`, i.e. set per run) | `w = 2.5` ([`configs/infer/default.yaml`](../configs/infer/default.yaml)) |

### 7.3 Two-stage training

| | MatterGen | Ours |
|---|---|---|
| Stage 1 | `mattergen_base`: unconditional, Alex-MP-20, 2200 epochs, LR 1e-4 | Regime A: all LeMat rows with nsites ≤ 20, LR 3e-4, 300 k steps, cathode conditions absent (null) |
| Stage 2 | `finetune.yaml`: load pretrained (`scripts/finetune.py`), add `GemNetTAdapter` with new property embeddings, **LR 5e-6**, **200 epochs** | Regime B: load **EMA** weights of A ([`regime_b.py`](../src/train/regime_b.py)), cathode rows only, **LR 1e-4**, 50 k steps, warmup 1 k |
| What trains in stage 2 | everything (`full_finetuning: true`); option to freeze all pretrained weights (`finetune.py:102`) | everything; no freeze option |
| New parameters in stage 2 | yes, adapter + mixin layers per property | none; the FiLM layers already exist from Regime A |
| Data in stage 2 | same structures, now with property labels | a **different, smaller** subset (~25 k cathode rows) |

---

## 8. Sampling (short)

| | CDVAE | DiffCSP | SymmCD | MatterGen | Ours |
|---|---|---|---|---|---|
| Sampler | annealed Langevin, 50 σ levels | predictor-corrector, 1000 steps (2 network calls per step) | same as DiffCSP | predictor-corrector, 1000 steps, Langevin corrector (snr 0.4 coords / 0.2 cell) | 500 steps; Euler-Maruyama (coords), DDIM (lattice), unmasking (tokens); no corrector |
| Prior | z ~ N(0, I) → lattice/composition | L ~ N, X ~ U, A ~ N | sg ~ p(G); N ~ p(N ∣ G); k ~ N masked; A, S ~ marginals | cell from density prior, X wrapped Gaussian, A all masked | sg ~ `sg_head` (with CFG); all tokens masked; X ~ U; z ~ N masked |
| Symmetry at the end | none | none | `modify_frac_coords`: snap each representative to its Wyckoff position, replicate | none | already exact; `decode` replicates |
| Guidance | – | – | – | CFG with γ | CFG with w, also applied to `sg_head` |

---

## 9. What this means for our training

### 9.1 What we inherited, and from whom

| Our component | Inherited from | Evidence in their code |
|---|---|---|
| Wrapped-normal VE coordinates, σ 0.005 → 0.5, geometric | DiffCSP → SymmCD | `conf/model/sigma_scheduler/wrapped.yaml` (identical numbers) |
| Cosine ᾱ with s = 0.008 for the lattice | DiffCSP → SymmCD | `diff_utils.py: cosine_beta_schedule(timesteps, s=0.008)` |
| Asymmetric unit + site symmetry + space group | SymmCD | `discrete_diffusion_w_site_symm.py` |
| Masking constrained lattice parameters | SymmCD | `mask_ks(input_ks, ks_mask, ks_add)` |
| Absorbing-mask discrete diffusion | MatterGen | `MaskDiffusion` in `corruption/default.yaml` |
| Continuous t | MatterGen | `UniformTimestepSampler(min_t=1e-5, max_t=T)` |
| CFG dropout during training | MatterGen | `SetEmbeddingType(p_unconditional=0.2)` |
| Pretrain → conditional fine-tune, zero-init conditioning | MatterGen | `finetune.yaml`, `gemnet_ctrl.py:64` |
| Gradient clipping, Adam-family optimiser, sinusoidal time | all four | `trainer/default.yaml`, `optim/default.yaml` |

### 9.2 What is ours alone

1. **Symmetry projection during training**, not just at the end: the noise, the target and the sampler updates are all
   projected onto each site's Wyckoff subspace (`_project_disp`). SymmCD lets coordinates drift and snaps them after
   sampling.
2. **Per-group Wyckoff tokens with an allowed-token mask in the loss** (`wy_logits.masked_fill(~wy_mask, NEG)`), so the
   model cannot even be trained toward a site the space group lacks.
3. **Space group predicted from the conditions** (`sg_head`) rather than sampled from p(G). With conditions dropped
   it learns p(G), which is SymmCD's choice, as a special case.
4. **Row weights** mixing DFT and ML labels.
5. **Field-wise CFG dropout** (0.05 per field on top of 0.15 for all).
6. **EMA weights.** None of the four uses EMA; it is standard in image diffusion (DDPM, EDM) and harmless here.

### 9.3 Findings: where our training differs in ways that may matter

Ordered by expected impact. None has been changed; each is a proposal.

| # | Finding | Why it matters | Published reference point | Suggested change |
|---|---|---|---|---|
| T1 | **All loss weights are 1.0** | The terms have very different scales (MSE on 6 lattice ε vs CE over hundreds of Wyckoff tokens). The published models all retune: SymmCD 5/1/0.1/10 after a 150-config sweep. | SymmCD `discrete_diffusion_w_site_symm.yaml` | Start from SymmCD's ratios (lattice 5, coords 1, species 0.1, Wyckoff 10) and sweep briefly on validity |
| T2 | **Checkpoint = latest step**, not best | Every published model keeps the best by validation (SymmCD: by sampled validity) | `trainer/default.yaml` `ModelCheckpoint(monitor=...)` | Keep `best.pt` by val loss; optionally by the validity check |
| T3 | **Regime B LR 1e-4 is 20× MatterGen's fine-tune LR (5e-6)**, on a much smaller dataset | Risk of forgetting Regime A's structural knowledge (validity drops) | `finetune.yaml: lr: 5e-6` | Lower B's LR to 1e-5…2e-5, or add a "freeze backbone, train FiLM + heads" option like `full_finetuning: false` |
| T4 | **Batch 64 / 32** vs 256–512 everywhere else | Noisier gradients; the per-crystal t sampling spreads few samples over noise levels | `data/mp_20.yaml batch_size.train: 256 / 512` | Raise to 256 where memory allows, or add gradient accumulation |
| T5 | **No validity check during training** | SymmCD selects its checkpoint by validity; we only check at the end, so a bad run is found late | `simple_gen_evaluation()` | Run `structural_validity` every N `val_every` |
| T6 | **No resume** | MatterGen sets `auto_resume: True`; a 300 k-step run that crashes restarts at 0 | `default.yaml: auto_resume` | Save optimiser + scheduler + EMA state and resume from `ckpt` |
| T7 | Coordinate noise not scaled by atom count | MatterGen scales σ by N^(-1/3) so that big and small cells are equally corrupted. Less important for us because the asymmetric unit is small (≤ 24 sites). | `NumAtomsVarianceAdjustedWrappedVESDE` | Optional; low priority |
| T8 | 500 sampling steps, no corrector | DiffCSP, SymmCD and MatterGen use 1000 steps with a Langevin corrector. Affects sampling quality, not training. | `sampling_conf/default.yaml` | Try 1000 steps / a corrector step at evaluation |

What is **not** a problem: gradient clipping by norm (1.0) vs by value (0.5), and a cosine schedule vs
ReduceLROnPlateau. Both are standard choices with no known effect on crystal-generation metrics.

### 9.4 Bottom line

- **Methodology:** ours is a member of the DiffCSP → SymmCD / MatterGen family. The five training beats, the
  coordinate process and the lattice schedule are directly comparable, often with identical constants.
- **Architecture:** ours is SymmCD's representation on a smaller, distance-aware graph network, with MatterGen-style
  conditioning (zero-init, CFG).
- **Training:** the procedure is sound, but it has not been tuned the way every published model was. The four
  changes most likely to matter are T1–T4.

---

## 10. Corrections to earlier documents

Reading SymmCD's code (instead of the paper) showed three statements in earlier answers and docs were wrong:

| Earlier statement | What the code shows | Fixed in |
|---|---|---|
| SymmCD's coordinates use a variance-*preserving* wrapped normal | `input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.` (line 547): **variance-exploding**, identical to DiffCSP and to ours | [`model_comparison.md`](model_comparison.md) |
| SymmCD fixes the number of sites from p(M ∣ G) only | It samples N from p(N ∣ G) **and** trains "dummy" representatives (atom type index 94) that are dropped after sampling (`dummy_ind`, `sample()`), a mechanism similar to our `NULL` slots | [`model_comparison.md`](model_comparison.md) |
| SymmCD sampling steps "not stated" | 1000 steps, predictor-corrector (`timesteps: 1000`) | [`model_comparison.md`](model_comparison.md) |
