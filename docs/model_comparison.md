# Model comparison: basic diffusion vs ours, and SymmCD vs ours

This report compares our cathode generator with two reference points:

1. **A basic diffusion model** — the standard DDPM recipe (Ho et al., 2020) as packaged in `denoising-diffusion-pytorch` (`Unet` + `GaussianDiffusion`), the usual starting point for image generation.
2. **SymmCD** — the published symmetry-aware crystal diffusion model (Levy et al., *SymmCD: Symmetry-Preserving Crystal Generation with Diffusion Models*, arXiv:2502.03638), which our architecture is based on.

In short:
- **vs basic diffusion:** same recipe, different data. The training and sampling procedure is the same, but every part that touches the data had to change for crystals.
- **vs SymmCD:** same core idea (generate the asymmetric unit under a space group), different design in most components, plus property conditioning that SymmCD doesn't have.

Our side is described from this repository's code (`src/model/`, `src/train/`, `configs/`). SymmCD's side comes from its paper; its code repository was not inspected, so details the paper doesn't give are marked "not stated". Neither model has been trained in this project beyond a 2-step smoke test, so the comparison is about design, not measured results.

---

## Contents

**Part 1 — Basic diffusion model vs ours**
- [1.1 What the basic model is](#11-what-the-basic-model-is)
- [1.2 Side by side in code](#12-side-by-side-in-code)
- [1.3 What is the same](#13-what-is-the-same)
- [1.4 What is different, and why](#14-what-is-different-and-why)
- [1.5 Summary table](#15-summary-table)

**Part 2 — SymmCD vs ours**
- [2.1 Shared foundation](#21-shared-foundation)
- [2.2 Component-by-component comparison](#22-component-by-component-comparison)
- [2.3 The main differences explained](#23-the-main-differences-explained)
- [2.4 SymmCD's published results](#24-symmcds-published-results)
- [2.5 Strengths and weaknesses of our design](#25-strengths-and-weaknesses-of-our-design)

**Part 3 — All three at a glance**
- [3. Three-way table](#3-three-way-table)
- [4. How to describe our model](#4-how-to-describe-our-model)

---

# Part 1 — Basic diffusion model vs ours

## 1.1 What the basic model is

The standard diffusion recipe introduced by DDPM:

1. Take a clean image `x₀`, pick a random step `t` between 1 and T (typically 1,000).
2. Add Gaussian noise: `x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε`.
3. Train a U-Net `ε_θ(x_t, t)` to predict the noise `ε`, with mean-squared error.
4. To generate, start from pure noise and apply the network T times, removing a little noise each step.

`denoising-diffusion-pytorch` packages this in two objects: `Unet` (the network) and `GaussianDiffusion` (the noise schedule, loss and sampler).

## 1.2 Side by side in code

**Basic diffusion (`denoising-diffusion-pytorch`):**
```python
model = Unet(dim=64, dim_mults=(1, 2, 4, 8))
diffusion = GaussianDiffusion(model, image_size=128, timesteps=1000)

loss = diffusion(training_images)        # noise + predict + MSE
loss.backward()

sampled_images = diffusion.sample(batch_size=4)
```

**Ours** (equivalent calls; see `src/model/symmcd/io.py`, `model.py`, `src/train/common.py`):
```python
model = build_model(cfg.model, vocab, lat_mean, lat_std)    # SymmCD = noise maths + SymmCDDenoiser network

loss, stats = model.loss(batch, p_uncond=0.15, p_field=0.05, lw=cfg.train.common.loss_weights)
loss.backward()                                              # inside train_loop()

samples = model.sample(n=4, cvals=cond_values, cpres=cond_present, steps=500, guidance=2.5)
structures = [decode(s) for s in samples]                    # symmetric form → full crystal
```

| Basic | Ours | Role |
|---|---|---|
| `Unet` | `SymmCDDenoiser` (`denoiser.py`) | the network that predicts noise |
| `GaussianDiffusion` | `SymmCD` (`model.py`) | owns the noise schedule, the loss and the sampler |
| `diffusion(x)` | `model.loss(batch, ...)` | one training loss |
| `diffusion.sample(...)` | `model.sample(...)` | generation from pure noise |
| library `Trainer` | `train_loop()` (`common.py`) | optimizer, LR schedule, EMA, checkpoints |

## 1.3 What is the same

| Ingredient | Basic diffusion | Ours |
|---|---|---|
| Fixed forward noising process | Gaussian noise grows with t | yes, for every part of the crystal |
| Pure-noise starting point | Gaussian image | Gaussian lattice, uniform positions, all-masked atom types |
| Random noise level per training example | integer t | continuous t |
| Network told the noise level | sinusoidal time embedding | same sinusoidal embedding |
| Predict the noise, MSE loss | yes | yes, for lattice and positions |
| Cosine noise schedule | available | used for the lattice (same 0.008 constant) |
| Step-by-step denoising at generation | yes | yes |
| Classifier-free guidance | in its conditional variant | yes |
| EMA of weights for sampling | yes | yes |

So ours **is** a diffusion model in exactly the sense the basic one is. `docs/diffusion_evidence.md` gives the line-by-line proof.

## 1.4 What is different, and why

**1. The data object.**
- **Basic:** a fixed-size block of numbers, `(3, 128, 128)`.
- **Ours:** a crystal, made of:
  - a space group (one of 230)
  - 6 lattice numbers
  - up to 24 atom sites, each with an element, a Wyckoff position and a 3D position

The basic library has no way to represent this.

**2. Positions wrap around.**
- **Basic:** a pixel value is just a number, so Gaussian noise is fine.
- **Ours:** atom positions repeat every unit cell: 0.99 and 0.01 are neighbours. Ours adds noise that **wraps around the cell**. The basic model would treat that one small step as a huge jump.

**3. Atom types are categories.**
- **Basic:** only handles numbers.
- **Ours:** "Li", "Co", "O" can't have Gaussian noise added, so ours **masks** them (hides them and trains the model to fill them in), as in masked discrete diffusion.

**4. Three noise processes at once.**
- **Basic:** one Gaussian process.
- **Ours:** three, sharing one t:

| Crystal part | Noise process |
|---|---|
| Lattice | ordinary DDPM |
| Positions | wrapped, variance-exploding noise |
| Atom and Wyckoff types | masking |

**5. Symmetry is enforced.**
- **Basic:** nothing is constrained.
- **Ours:** at every step, atoms are kept on their Wyckoff positions and the lattice is kept true to its crystal system (a cubic cell stays cubic). The output is exactly symmetric, as real crystals are.

**6. The network.**
- **Basic:** a U-Net, whose convolutions assume a grid where pixel (i, j) sits next to (i+1, j).
- **Ours:** atoms have no grid. A **graph network** connects each atom to every atom within 6 Å, including copies in neighbouring cells, and gives it the real distances.

**7. Compression.**
- **Basic:** none. (Stable Diffusion adds a learned autoencoder.)
- **Ours:** stores only the asymmetric unit, about 4× fewer atoms on average, and expands it back exactly with symmetry operations. No learning is needed.

**8. Conditioning.**
- **Basic:** unconditional, or a class label in its conditional variant.
- **Ours:**
  - **inputs:** ion, voltage and capacity
  - **hidden conditions:** stability (e_hull) and volume change (ΔV)
  - **mechanism:** FiLM in every layer, with guidance

**9. Output and checking.**
- **Basic:** the sampled image is the result.
- **Ours:** a sample becomes a crystal, then goes through physics screening (relaxation, stability, voltage, ion path) before it is returned.

## 1.5 Summary table

| Aspect | Basic diffusion | Ours |
|---|---|---|
| Data | fixed image tensor | variable crystal (space group, lattice, atom sites) |
| Values | continuous only | continuous + categorical |
| Noise | one Gaussian process | DDPM (lattice) + wrapped VE (positions) + masking (types) |
| Time | 1,000 integer steps | continuous t; 500 sampling steps |
| Constraints | none | exact symmetry at every step |
| Network | U-Net | graph network over 3D neighbours |
| Conditioning | none / class label | ion, voltage, capacity, e_hull, ΔV via FiLM |
| Loss | one MSE | 2 MSE + 3 cross-entropy, weighted by data quality |
| Training code | library `Trainer` | `train_loop()` (same ingredients) |
| Output | image | symmetric crystal, then physics screening |

---

# Part 2 — SymmCD vs ours

## 2.1 Shared foundation

Both models are built on the same idea: **generate the asymmetric unit under a space group**, rather than every atom in the cell, and rebuild the full crystal with symmetry operations. Both diffuse the lattice and positions continuously and atom types discretely, and both treat the space group as fixed before denoising starts.

## 2.2 Component-by-component comparison

| Component | SymmCD (paper) | Ours | Effect |
|---|---|---|---|
| What is generated | asymmetric unit (G, k, X′, S, A′) | asymmetric unit (space group, lattice, positions, Wyckoff token, element) | same idea |
| Site-symmetry encoding | 15 axes × 13 operations, one-hot per axis, **shared across all space groups** | one token per Wyckoff position of each space group, built from training data | SymmCD's transfers between groups; ours can't, and can't produce unseen positions |
| Space-group input | 397-number structured descriptor through an MLP | learned embedding per group | rare groups get less signal in ours |
| Choosing the space group | sampled from the training-data frequencies | predicted from the conditions by a classifier head | ours lets ion/voltage influence the crystal family |
| Number of sites | sampled from its distribution given the space group, plus "dummy" representatives that are dropped after sampling | 24 slots with "empty" padding; the model decides | similar mechanism; ours has no separate count step; capped at 24 |
| Lattice | L = Q·exp(Σ kᵢBᵢ), 6-number k with crystal-family mask | log lengths + angles, standardized; constraints reapplied every step | both constrained; ours simpler |
| Lattice noise | DDPM, cosine | DDPM, cosine, DDIM sampling | equivalent |
| Position noise | wrapped normal, variance-exploding, σ 0.005 → 0.5 (code: `(frac_coords + sigmas * rand_x) % 1.`) | wrapped normal, variance-exploding, σ 0.005 → 0.5 | identical process; ours also projects onto the site |
| Keeping atoms on their sites | **once, after sampling**: snap to the nearest Wyckoff position | **at every step**: noise and updates projected onto the site | ours keeps geometry valid throughout |
| Atom-type noise | blends toward data frequencies (DiGress-style) | masking | both standard |
| Site-symmetry noise | 15 separate per-axis categories | one Wyckoff token, limited to the chosen group | ours can never produce a site the group doesn't have |
| Network graph | **every representative connected to every other** | every symmetry copy within **6 Å** | ours sees real neighbours |
| Edge information | fractional offsets only, **no distances** | distances in Å + offsets + lattice | SymmCD names missing distances as a cause of invalid structures |
| Rotation handling | "not equivariant"; uses cell axes as a frame | rotation-invariant edge features | similar in practice |
| Conditioning | **none** (space group only) | ion, voltage, capacity, e_hull, ΔV, optional source; FiLM + guidance | ours is a conditional generator |
| Loss weights | 5 / 1 / 0.1 / 10 (lattice / position / type / symmetry), tuned for validity | all 1, plus space-group term; each row × data-quality weight | ours untuned |
| Network size | 8 layers × 1024 width, chosen from a 150-config sweep | 6 layers × 256 width, ≈ 4.8 M parameters | ours much smaller |
| Training data | MP-20: 40,476 crystals | LeMat (~0.6–1 M after cleaning) + Energy-GNoME; Regime A then Regime B | ours has far more pretraining data |
| Training stages | one | two: pretrain (A), then fine-tune on ~25 k cathodes (B) | ours specializes for batteries |
| Sampling steps | 1000, predictor-corrector (from the code) | 500 | ours uses half the steps and no corrector |

## 2.3 The main differences explained

**1. How site symmetry is described.**
- **SymmCD:** describes each atom's site with a shared vocabulary of symmetry elements: "mirror perpendicular to c", "3-fold axis along [111]". The same description means the same thing in every space group, so what the model learns about one group helps others. This matters because many space groups have few training examples: in MP-20, 113 of 169 have fewer than 100.
- **Ours:** gives each (space group, Wyckoff position) pair its own token. In exchange, each token carries an exact projection formula, which is what lets ours keep atoms on their site at every step. The cost is that groups don't share learning, and positions missing from training can't be generated.

**2. When symmetry is enforced.**
- **SymmCD:** lets atom positions move freely while denoising, then snaps them onto the nearest valid Wyckoff position at the very end. That last snap can move atoms noticeably and occasionally push them too close together.
- **Ours:** projects every update onto the site's allowed subspace, so the structure is valid at every step and the network always sees correct geometry.

**3. What the network can see.**
- **SymmCD:** connects every representative atom to every other but gives the network only fractional offsets, never real distances. The authors suggest this is why its structural validity (90.3%) trails some baselines.
- **Ours:** builds the graph from real 3D neighbours within 6 Å, including all symmetry copies, with distances on the edges. The cost is memory: high-symmetry groups have up to 192 copies per atom.

**4. Conditioning.**
- **SymmCD:** generates crystals given only a space group.
- **Ours:** is built to generate battery cathodes for a requested ion, voltage and capacity. That is the purpose of this project, and SymmCD has nothing equivalent.

**5. Scale and tuning.**
- **SymmCD:** its network and loss weights were chosen by extensive search on MP-20.
- **Ours:** smaller and not yet tuned, but pretrained on much more data.

## 2.4 SymmCD's published results

On MP-20, for 10,000 generated crystals (from the paper's tables). These are the numbers our design would need to match or beat in a like-for-like benchmark.

| Metric | SymmCD (all space groups) | Best other model in the paper |
|---|---|---|
| Structural validity (no atoms within 0.5 Å) | 90.34 ± 3.39% | 99.44% (DiffCSP++) |
| Compositional validity (SMACT) | 85.81 ± 0.87% | – |
| Stable after relaxation (CHGNet, MP hull) | 9.34% | 11.32% (DiffCSP) |
| Stable, unique and novel after relaxation | 6.86% | 8.92% (DiffCSP) |
| Unique symmetry templates generated | 2,794 (1,654 new) | – |

CLAUDE.md sets our Regime A targets at more than 98% validity and 15–20% S.U.N. Stability is measured differently in the two projects: our stability uses an MLIP on the LeMat hull rather than CHGNet on the Materials Project hull, and our S.U.N. is measured after screening. So the numbers aren't directly comparable, but our targets are ambitious next to the paper.

## 2.5 Strengths and weaknesses of our design

**Likely stronger than SymmCD**
- **Structural validity:** the network sees real distances, and atoms stay on their sites throughout.
- **Exact space-group membership:** Wyckoff tokens are always valid for the chosen group, with no final correction step.
- **Conditioning:** generation steered by ion, voltage and capacity.
- **Pretraining data:** roughly 15–25× more crystals than MP-20.

**Likely weaker than SymmCD**
- **No sharing across space groups:** the per-group Wyckoff tokens and plain group embedding lose the shared structure SymmCD's encoding provides.
- **Coverage:** only Wyckoff positions seen in training, at most 24 sites.
- **Capacity and tuning:** about a quarter of the width, with untuned loss weights.
- **Cost:** building edges over all symmetry copies uses much more memory than a fully connected asymmetric-unit graph.

**Ways to close the gap**
1. Add SymmCD's per-axis site-symmetry descriptors as extra inputs alongside our Wyckoff tokens. pyxtal, which is installed, provides them.
2. Sweep the loss weights, starting from SymmCD's ratios.
3. Try a wider network (8 layers × 512–1024) once the data is ready.
4. Benchmark Regime A on MP-20 with the paper's metrics to measure the effect of our changes directly.

---

# Part 3 — All three at a glance

## 3. Three-way table

| Aspect | Basic diffusion (DDPM / `denoising-diffusion-pytorch`) | SymmCD | Ours |
|---|---|---|---|
| Domain | images | crystals | battery cathode crystals |
| Representation | pixel grid | asymmetric unit + space group | asymmetric unit + space group |
| Symmetry handling | none | encoded per site; atoms snapped at the end | Wyckoff tokens; atoms projected every step |
| Continuous noise | Gaussian | DDPM (lattice), wrapped normal (positions) | DDPM (lattice), wrapped VE (positions) |
| Discrete noise | none | blend toward data frequencies | masking |
| Network | U-Net | fully connected graph over representatives | radius graph over all symmetry copies |
| Distances visible to network | n/a | no | yes |
| Space group | n/a | sampled from data frequencies | predicted from the conditions |
| Conditioning | none / class label | space group only | ion, voltage, capacity + hidden stability and ΔV |
| Guidance | classifier-free (optional) | none | classifier-free, w = 2.5 |
| Loss | MSE on noise | 4 weighted terms, tuned | 5 terms, × data-quality weight |
| Training | one stage | one stage (MP-20) | two stages (broad pretraining, cathode fine-tuning) |
| Post-processing | none | snap to Wyckoff positions | expand by symmetry, then physics screening |

## 4. How to describe our model

For a report or presentation:

> "Our generator is a symmetry-aware crystal diffusion model inspired by SymmCD. Like a standard denoising diffusion model, it is trained to remove noise at random noise levels and generates by denoising from pure noise. Like SymmCD, it generates only the asymmetric unit of a crystal under a chosen space group, so every output is exactly symmetric. We extend this with conditioning on the working ion, target voltage and target capacity, continuous enforcement of Wyckoff-site constraints, and a distance-aware graph network, and train it in two stages on LeMat and Energy-GNoME data."

Call it **"SymmCD-inspired"** rather than "SymmCD". Our representation, network, discrete noise process and conditioning all differ from the published model, so cite the SymmCD paper for the core asymmetric-unit idea.

---

## Sources

- **Basic diffusion:**
  - Ho, Jain & Abbeel (2020), *Denoising Diffusion Probabilistic Models*.
  - `denoising-diffusion-pytorch` (lucidrains), usage as in its README.
- **SymmCD:** Levy, Panigrahi, Kaba, Zhu, Lee, Galkin, Miret & Ravanbakhsh, *SymmCD: Symmetry-Preserving Crystal Generation with Diffusion Models*, arXiv:2502.03638 (v3). The paper was read in full; its code repository was not inspected.
- **Ours:** this repository, `src/model/`, `src/train/`, `configs/`, as of 22 Nov 2026.
- **Related reports in this folder:**
  - `diffusion_evidence.md`: line-by-line proof of the diffusion properties.
  - `train_folder_report.md`: training code.
  - `pipeline_sequence.md`: full pipeline order.
