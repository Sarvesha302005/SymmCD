# Is the cathode generator a diffusion model? Code evidence

**Verdict: yes.** The generator meets all five defining properties of a diffusion model, and also implements classifier-free guidance. This report shows each property in our code, puts it next to the same operation in established diffusion codebases, and records the measurement that confirms it.

The reference codebases are:

| Short name | Repository | What it is |
|---|---|---|
| **diffusers** | `huggingface/diffusers` | Hugging Face library: DDPM, DDIM and score-SDE schedulers, Stable Diffusion |
| **DiT** | `facebookresearch/DiT` | Diffusion Transformer (Peebles & Xie, 2023) |
| **DiffCSP** | `jiaor17/DiffCSP` | Crystal-structure diffusion (Jiao et al., 2023), the codebase SymmCD builds on |
| **MDLM** | `kuleshov-group/mdlm` | Masked (absorbing-state) discrete diffusion (Sahoo et al., 2024) |

All reference excerpts are copied verbatim from the files on each repository's default branch (fetched 22 Nov 2026). `...` marks lines removed for brevity, such as tensor-reshaping loops. Our excerpts are verbatim from this repository with file and line numbers.

---

## Contents

1. [What defines a diffusion model](#1-what-defines-a-diffusion-model)
2. [D1 — Fixed forward noising process](#2-d1--fixed-forward-noising-process)
3. [D2 — Forward process ends in a known prior](#3-d2--forward-process-ends-in-a-known-prior)
4. [D3 — Network conditioned on the noise level](#4-d3--network-conditioned-on-the-noise-level)
5. [D4 — Denoising training objective](#5-d4--denoising-training-objective)
6. [D5 — Iterative reverse (sampling) process](#6-d5--iterative-reverse-sampling-process)
7. [Classifier-free guidance](#7-classifier-free-guidance)
8. [Summary table](#8-summary-table)
9. [Measurements](#9-measurements)
10. [What this does and does not prove](#10-what-this-does-and-does-not-prove)
11. [Sources](#11-sources)

---

## 1. What defines a diffusion model

Across DDPM (Ho et al., 2020), score-based SDE models (Song et al., 2021) and discrete diffusion (Austin et al., 2021), a generative model is a diffusion model when it has:

| ID | Property | Meaning |
|---|---|---|
| **D1** | Forward process | A fixed, non-learned corruption `q(x_t | x_0)` that destroys data gradually as noise level `t` rises |
| **D2** | Known prior | At maximum noise the data follows a simple distribution that can be sampled directly |
| **D3** | Noise-conditioned network | One network `f_θ(x_t, t)` that receives the noise level as input |
| **D4** | Denoising objective | Trained at random noise levels to predict the noise, the score `∇ log q(x_t | x_0)`, or the clean data |
| **D5** | Iterative reverse process | Generation starts from the prior and applies the network step by step from high to low noise |

A crystal has three kinds of data, so our model runs **three diffusion processes on one shared `t`**:

| Crystal part | Our process | Reference family |
|---|---|---|
| Lattice (6 numbers) | Gaussian, variance-preserving (DDPM), cosine schedule | diffusers `DDPMScheduler` / `DDIMScheduler` |
| Atom coordinates | Wrapped Gaussian on the periodic cell, variance-exploding, score matching | diffusers `ScoreSdeVeScheduler`; DiffCSP |
| Species and Wyckoff tokens | Absorbing state (MASK) | MDLM / D3PM |

---

## 2. D1 — Fixed forward noising process

### 2a. Lattice: variance-preserving DDPM

**Ours** — cosine schedule, [src/model/symmcd/diffusion.py:36-38](../src/model/symmcd/diffusion.py#L36-L38)
```python
    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        f = lambda u: torch.cos((u + self.s) / (1 + self.s) * math.pi / 2) ** 2  # noqa: E731
        return (f(t) / f(torch.zeros_like(t))).clamp(1e-5, 1.0)
```
(`self.s = 0.008`, line 33.)

**diffusers** — `src/diffusers/schedulers/scheduling_ddpm.py`, `betas_for_alpha_bar`
```python
    if alpha_transform_type == "cosine":

        def alpha_bar_fn(t):
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
```

**Ours** — adding noise, [src/model/symmcd/model.py:116-120](../src/model/symmcd/model.py#L116-L120)
```python
        z0 = (batch["lattice"] - self.lat_mean) / self.lat_std
        free = self.tab_free[sg]
        ab = self.lat_sched.alpha_bar(t)[:, None]
        eps_l = torch.randn_like(z0) * free
        z_t = project_z(ab.sqrt() * z0 + (1 - ab).sqrt() * eps_l, sg, self.lat_mean, self.lat_std, self.tabs)
```

**diffusers** — `scheduling_ddpm.py`, `DDPMScheduler.add_noise`
```python
        sqrt_alpha_prod = alphas_cumprod[timesteps] ** 0.5
        ...
        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]) ** 0.5
        ...
        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
```

**Same:** the schedule is the identical cosine formula with the same constant (0.008), and the noising is the identical expression `√ᾱ·x₀ + √(1−ᾱ)·ε`.

**Different:**
- **Continuous time.** Ours evaluates ᾱ at continuous `t ∈ (0, 1]`; diffusers precomputes it on integer steps.
- **Constraints.** Ours multiplies the noise by `free` (only the crystal system's free lattice parameters get noise) and then re-applies the crystal-system constraints with `project_z`.

### 2b. Coordinates: variance-exploding, wrapped on the unit cell

**Ours** — schedule, [src/model/symmcd/diffusion.py:19-20](../src/model/symmcd/diffusion.py#L19-L20)
```python
    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.smin ** (1 - t) * self.smax ** t
```

**diffusers** — `src/diffusers/schedulers/scheduling_sde_ve.py`, `ScoreSdeVeScheduler.set_sigmas`
```python
        self.sigmas = torch.tensor([sigma_min * (sigma_max / sigma_min) ** t for t in self.timesteps])
```

**Ours** — adding noise, [src/model/symmcd/model.py:109-111](../src/model/symmcd/model.py#L109-L111)
```python
        sigma = self.coord_sched.sigma(t)[:, None, None]
        disp = self._project_disp(sigma * torch.randn_like(x0), wy, on_sub)
        x_t = wrap01(x0 + disp)
```

**DiffCSP** — `diffcsp/pl_modules/diffusion.py`, `CSPDiffusion.forward`
```python
        rand_l, rand_x = torch.randn_like(lattices), torch.randn_like(frac_coords)
        ...
        input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.
```

**Same:**
- **Schedule.** σ(t) is the same geometric interpolation as diffusers' VE scheduler: `σ_min^(1−t)·σ_max^t` is the same as `σ_min·(σ_max/σ_min)^t`.
- **Noising.** It is the same as DiffCSP's: add `σ·ε` to fractional coordinates, then wrap into [0, 1). Our `wrap01` is `torch.remainder(x, 1.0)`, the same as DiffCSP's `% 1.`.

**Different:** ours projects the noise onto each atom's Wyckoff subspace (`_project_disp`), so atoms on special positions stay on them. DiffCSP has no symmetry constraint.

### 2c. Species and Wyckoff tokens: absorbing (masking)

**Ours** — [src/model/symmcd/model.py:102-104](../src/model/symmcd/model.py#L102-L104)
```python
        m = torch.rand(B, K, device=dev) < t[:, None]
        sp_in = torch.where(m, torch.full_like(species, SPECIES_MASK), species)
        wy_in = torch.where(m, torch.full_like(wy, WY_MASK), wy)
```

**MDLM** — `diffusion.py`, `Diffusion.q_xt`
```python
  def q_xt(self, x, move_chance):
    ...
    move_indices = torch.rand(
      * x.shape, device=x.device) < move_chance
    xt = torch.where(move_indices, self.mask_index, x)
    return xt
```

**Same:** the operation is line-for-line the same: draw uniform random numbers, compare with the masking probability, and replace with the MASK token.

**Different:**
- **Schedule.** Ours uses `move_chance = t` directly (a linear schedule).
- **Joint masking.** Species and Wyckoff of a slot are masked together, so a slot is either fully known or fully hidden.

**Measured (D1):**
- ᾱ(t) at t = 0, 0.1 … 1.0 = 1.000, 0.972, 0.899, 0.787, 0.647, 0.494, 0.341, 0.203, 0.094, 0.024, 0.00001 (strictly decreasing).
- σ rises from 0.005 to 0.5.
- The masked fraction equals t: 0.000, 0.250, 0.498, 1.000 at t = 0, 0.25, 0.5, 1.

---

## 3. D2 — Forward process ends in a known prior

A diffusion sampler must start from the distribution the forward process reaches at `t = 1`. Ours starts from exactly those three priors.

**Ours** — sampler initialization, [src/model/symmcd/model.py:171-175](../src/model/symmcd/model.py#L171-L175)
```python
        sp = torch.full((n, K), SPECIES_MASK, dtype=torch.long, device=dev)
        wy = torch.full((n, K), WY_MASK, dtype=torch.long, device=dev)
        x = torch.rand(n, K, 3, device=dev, generator=generator)
        z = project_z(torch.randn(n, 6, device=dev, generator=generator) * self.tab_free[sg],
                      sg, self.lat_mean, self.lat_std, self.tabs)
```

| Part | Prior at t = 1 | Reference equivalent |
|---|---|---|
| Tokens | all MASK | MDLM / D3PM absorbing state |
| Coordinates | uniform on [0, 1)³ | DiffCSP's initial `torch.rand_like` coordinates (a wrapped normal with large σ is uniform) |
| Lattice | standard normal N(0, I) | diffusers pipelines start from `randn` latents |

**Measured (D2):**
- **Lattice:** data with mean 1.70 and std 0.30, noised to t = 1, ends at mean 0.006 and std 0.998, which is N(0, 1).
- **Coordinates:** all starting at 0.3, noised to t = 1, they are uniform. The Kolmogorov–Smirnov distance to Uniform[0,1) is 0.005, against 0.676 at t = 0.1.
- **Tokens:** all masked at t = 1.

---

## 4. D3 — Network conditioned on the noise level

### 4a. Timestep embedding

**Ours** — [src/model/conditioning.py:36-40](../src/model/conditioning.py#L36-L40)
```python
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        a = 1000.0 * t[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)
```

**diffusers** — `src/diffusers/models/embeddings.py`, `get_timestep_embedding`
```python
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)

    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]

    # scale embeddings
    emb = scale * emb

    # concat sine and cosine embeddings
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
```

**Same:** the transformer-style sinusoidal embedding, with frequencies `exp(−log(10000)·i/half)` and sine and cosine concatenated. `max_period` defaults to 10000 in diffusers.

**Different:** our `t` is continuous in (0, 1], so it is multiplied by 1000 to cover the same frequency range as diffusers' integer timesteps 0…999.

### 4b. Injecting the embedding into every layer

**Ours** — time is added to the condition vector, [src/model/symmcd/model.py:89](../src/model/symmcd/model.py#L89)
```python
        c = self.cond(cvals, cpres) + self.time(t)
```

**Ours** — FiLM modulation, zero-initialized, [src/model/conditioning.py:77-85](../src/model/conditioning.py#L77-L85)
```python
    def __init__(self, cond_dim: int, hidden: int):
        super().__init__()
        self.lin = nn.Linear(cond_dim, 2 * hidden)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g, b = self.lin(c).chunk(2, dim=-1)
        return h * (1 + g) + b
```
It is applied at the input ([denoiser.py:107](../src/model/symmcd/denoiser.py#L107)) and at the end of every interaction layer ([denoiser.py:79](../src/model/symmcd/denoiser.py#L79)).

**DiT** — `models.py`, `modulate`, `DiTBlock.__init__`, `DiT.initialize_weights`
```python
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
```
```python
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
```
```python
        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
```

**Same:**
- **Modulation.** Ours is DiT's adaLN-Zero: `h·(1 + scale) + shift`, computed from the time + condition vector by a linear layer whose weights and bias start at zero, so every block starts as an identity.
- **Condition vector.** In DiT, as in ours, the timestep embedding and the class or condition embedding are summed into one vector `c`.

**Different:** DiT computes 6 modulation vectors per block (shift, scale and gate for attention and for the MLP). Ours computes 2 (shift and scale) after each layer norm.

**Measured (D3):** the same noisy crystal passed through the network at t = 0.1 and t = 0.9 gives different predictions. The lattice output differs by up to 0.04 on a freshly built model.

---

## 5. D4 — Denoising training objective

### 5a. Random noise level per sample

**Ours** — [src/model/symmcd/model.py:99](../src/model/symmcd/model.py#L99)
```python
        t = torch.rand(B, device=dev) * (1 - 1e-3) + 1e-3
```

**diffusers** — `examples/text_to_image/train_text_to_image.py`, training loop in `main()`
```python
                noise = torch.randn_like(latents)
                ...
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                timesteps = timesteps.long()
                ...
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                ...
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states, return_dict=False)[0]
                ...
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
```
In diffusers `target` is `noise` for ε-prediction.

**Same:** one random noise level per training example, noise added with the fixed forward process, and the network predicts the noise.

**Different:** our t is continuous and uniform on (0.001, 1]; diffusers draws integers from 0…999.

### 5b. Lattice: ε-prediction MSE (DDPM)

**Ours** — [src/model/symmcd/model.py:135](../src/model/symmcd/model.py#L135)
```python
        l_l = (((out["lattice"] - eps_l) ** 2) * free).sum(1) / free.sum(1)
```
It is the same loss as diffusers' `F.mse_loss(model_pred, noise)`, averaged over the free lattice parameters only.

### 5c. Coordinates: denoising score matching on the wrapped normal

**Ours** — target, [src/model/symmcd/diffusion.py:22-29](../src/model/symmcd/diffusion.py#L22-L29)
```python
    def eps_target(self, d: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """-sigma * score of the wrapped normal at displacement d (≈ d/sigma for small sigma)."""
        k = torch.arange(-self.n_wrap, self.n_wrap + 1, device=d.device, dtype=d.dtype)
        dk = d[..., None] + k
        s = sigma[..., None]
        logw = -(dk ** 2) / (2 * s ** 2)
        w = torch.softmax(logw, dim=-1)
        return (w * dk).sum(-1) / sigma
```

**Ours** — loss, [src/model/symmcd/model.py:112-113, 134](../src/model/symmcd/model.py#L112-L134)
```python
        tgt_x = self.coord_sched.eps_target(wrap_half(x_t - x0), sigma.expand_as(x_t))
        tgt_x = self._project_disp(tgt_x, wy, on_sub)
        ...
        l_x = (((out["coords"] - tgt_x) ** 2).sum(-1) * rf).sum(1) / rf.sum(1).clamp(min=1.0)
```

**DiffCSP** — `diffcsp/pl_modules/diff_utils.py` and `diffusion.py`
```python
def p_wrapped_normal(x, sigma, N=10, T=1.0):
    p_ = 0
    for i in range(-N, N + 1):
        p_ += torch.exp(-(x + T * i) ** 2 / 2 / sigma ** 2)
    return p_

def d_log_p_wrapped_normal(x, sigma, N=10, T=1.0):
    p_ = 0
    for i in range(-N, N + 1):
        p_ += (x + T * i) / sigma ** 2 * torch.exp(-(x + T * i) ** 2 / 2 / sigma ** 2)
    return p_ / p_wrapped_normal(x, sigma, N, T)
```
```python
        tar_x = d_log_p_wrapped_normal(sigmas_per_atom * rand_x, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)
        ...
        loss_coord = F.mse_loss(pred_x, tar_x)
```

**Same:** both compute the same quantity: a sum over periodic images `k` of `(d + k)`, weighted by the Gaussian weight of each image and normalized by the total weight. That is, up to sign and scale, the score of the wrapped normal, which is the denoising score-matching target.

**Different:**
- **Arithmetic.** Ours uses `softmax` over the log-weights, which is numerically more stable at small σ than DiffCSP's direct sum of exponentials.
- **Scaling.** Ours multiplies by σ, so the target is ε-scaled: `eps_target = σ · DiffCSP's d_log_p_wrapped_normal`. DiffCSP instead divides by `√E[score²]`. Both are normalizations of the same score.
- **Number of images.** Ours sums over 7 images (k = −3…3); DiffCSP over 21 (k = −10…10). At our σ_max = 0.5 the weight of an image at |k| = 3 is about e⁻¹⁸, so the extra images contribute nothing.
- **Projection.** Ours projects the target onto the Wyckoff subspace.

### 5d. Tokens: predict the clean category (discrete diffusion)

**Ours** — [src/model/symmcd/model.py:126-132](../src/model/symmcd/model.py#L126-L132)
```python
        mf = m.float()
        n_m = mf.sum(1).clamp(min=1.0)
        sp_logits = out["species"].masked_fill(torch.arange(N_SPECIES, device=dev) == SPECIES_MASK, NEG)
        l_sp = (F.cross_entropy(sp_logits.transpose(1, 2), species, reduction="none") * mf).sum(1) / n_m
        wy_mask = self.wy_allowed[sg][:, None, :].expand(B, K, -1)
        wy_logits = out["wyckoff"].masked_fill(~wy_mask, NEG)
        l_wy = (F.cross_entropy(wy_logits.transpose(1, 2), wy, reduction="none") * mf).sum(1) / n_m
```
This is the masked-diffusion objective used by D3PM's absorbing variant and MDLM: cross-entropy of the clean token, computed only on positions that were masked (`* mf`). MDLM also weights each term by a factor depending on t; ours uses an unweighted mean over masked positions.

**Measured (D4):**
- **Matches the true score.** Compared with a numerical derivative of the wrapped-normal log-density, our coordinate target matches the true score within 7×10⁻⁴ relative error at σ = 0.01, 9×10⁻⁸ at σ = 0.1, and 5×10⁻⁶ at σ = 0.5.
- **Equals the noise at small σ.** It has a correlation of 1.000000 with the injected noise ε, which is DDPM's ε-prediction.

---

## 6. D5 — Iterative reverse (sampling) process

### 6a. Loop from t = 1 to t = 0

**Ours** — [src/model/symmcd/model.py:176, 181-184](../src/model/symmcd/model.py#L176-L184)
```python
        ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
        ...
        for i in range(steps):
            t, s = ts[i], ts[i + 1]
            tt = torch.full((n,), float(t), device=dev).clamp(min=1e-3)
            out = run(sp, wy, x, z, sg, tt)
```

**diffusers** — `pipeline_stable_diffusion.py`, `StableDiffusionPipeline.__call__`
```python
                latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
```
This line runs inside a loop over `timesteps`, which runs from high noise to low noise.

### 6b. Lattice: DDIM step

**Ours** — [src/model/symmcd/model.py:197-201](../src/model/symmcd/model.py#L197-L201)
```python
            ab_t = self.lat_sched.alpha_bar(tt)[:, None]
            ab_s = self.lat_sched.alpha_bar(torch.full_like(tt, float(s)))[:, None] if not last else torch.ones_like(ab_t)
            eps = out["lattice"] * self.tab_free[sg]
            z0 = ((z - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-5, 5)
            z = project_z(ab_s.sqrt() * z0 + (1 - ab_s).sqrt() * eps, sg, self.lat_mean, self.lat_std, self.tabs)
```

**diffusers** — `scheduling_ddim.py`, `DDIMScheduler.step`
```python
        if self.config.prediction_type == "epsilon":
            pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
            pred_epsilon = model_output
        ...
        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2) ** (0.5) * pred_epsilon
        ...
        prev_sample = alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction
```

**Same:** ours is DDIM with η = 0 (`std_dev_t = 0`), term for term:

| DDIM (diffusers) | Ours |
|---|---|
| `beta_prod_t = 1 − alpha_prod_t` | `1 - ab_t` |
| `pred_original_sample = (sample − √β·ε̂)/√ᾱ` | `z0 = (z - (1-ab_t).sqrt()*eps) / ab_t.sqrt()` |
| `pred_sample_direction = √(1 − ᾱ_prev)·ε̂` | `(1 - ab_s).sqrt() * eps` |
| `prev_sample = √ᾱ_prev·x̂₀ + direction` | `ab_s.sqrt() * z0 + ...` |

**Different:** ours clamps `z0` to ±5, much as diffusers clips the predicted sample when `clip_sample` is enabled, and then re-applies the crystal-system constraints.

### 6c. Coordinates: reverse variance-exploding SDE step

**Ours** — [src/model/symmcd/model.py:188-194](../src/model/symmcd/model.py#L188-L194)
```python
            sig_t = self.coord_sched.sigma(tt)[:, None, None]
            sig_s = self.coord_sched.sigma(torch.full_like(tt, float(s)))[:, None, None] if not last else torch.zeros_like(sig_t)
            var = (sig_t ** 2 - sig_s ** 2).clamp(min=0)
            score = -out["coords"] / sig_t
            on_sub = (sp != SPECIES_MASK) & (sp != SPECIES_NULL) & (wy != WY_NULL) & (wy != WY_MASK)
            noise = torch.randn(x.shape, device=dev, generator=generator) if not last else torch.zeros_like(x)
            x = wrap01(x + self._project_disp(var * score + var.sqrt() * noise, wy, on_sub))
```

**diffusers** — `scheduling_sde_ve.py`, `ScoreSdeVeScheduler.step_pred`
```python
        drift = torch.zeros_like(sample)
        diffusion = (sigma**2 - adjacent_sigma**2) ** 0.5
        ...
        drift = drift - diffusion**2 * model_output
        ...
        prev_sample_mean = sample - drift  # subtract because `dt` is a small negative timestep
        prev_sample = prev_sample_mean + diffusion * noise  # add impact of diffusion field g
```

**Same:** it is the same reverse VE update, term for term:

| VE SDE step (diffusers) | Ours |
|---|---|
| `diffusion² = σ² − σ_adj²` | `var = sig_t**2 - sig_s**2` |
| `prev_sample_mean = sample + diffusion²·score` | `x + var * score` |
| `+ diffusion·noise` | `+ var.sqrt() * noise` |

In diffusers `model_output` is the score. Ours converts its ε-scaled output back to the score with `score = -out["coords"] / sig_t`.

**Different:** ours wraps the result into the unit cell and projects the update onto the Wyckoff subspace. diffusers' VE pipeline also runs an optional corrector step (`step_correct`), which ours does not.

### 6d. Tokens: reverse masking (progressive unmasking)

**Ours** — [src/model/symmcd/model.py:204-217](../src/model/symmcd/model.py#L204-L217)
```python
            masked = sp == SPECIES_MASK
            p_unmask = 1.0 if last else float((t - s) / t)
            u = torch.rand(n, K, device=dev, generator=generator) < p_unmask
            new = masked & u
            if new.any():
                spl = out["species"].masked_fill(~self.species_allowed[None, None], NEG) / temperature
                sp_new = torch.multinomial(torch.softmax(spl.reshape(n * K, -1), -1), 1,
                                           generator=generator).reshape(n, K)
                ...
                sp = torch.where(new, sp_new, sp)
```
This is the exact reverse of the linear masking schedule. A token still masked at time t was masked independently with probability t, so it becomes unmasked between t and s with probability (t − s)/t, and its value is drawn from the network's prediction of the clean token. This is the reverse step of absorbing-state diffusion (D3PM, MDLM): masked positions are revealed progressively, and revealed positions stay fixed.

**Measured (D5):**
- **Order.** In an instrumented 10-step sampling run, the network was called at t = 1.0, 0.9, 0.8 … 0.1, in strictly decreasing order.
- **Two passes per step.** 20 calls in total, the second pass of each step being for guidance.
- **Start.** The first call received a fully masked crystal.

---

## 7. Classifier-free guidance

**Ours** — condition dropout in training, [src/model/cfg.py:7-17](../src/model/cfg.py#L7-L17)
```python
def drop_conditions(present: torch.Tensor, p_uncond: float, p_field: float, generator=None) -> torch.Tensor:
    ...
    B, F = present.shape
    dev = present.device
    drop_all = torch.rand(B, 1, device=dev, generator=generator) < p_uncond
    drop_f = torch.rand(B, F, device=dev, generator=generator) < p_field
    return present & ~drop_all & ~drop_f
```
(`p_uncond = 0.15`, `p_field = 0.05` in `configs/train/default.yaml`.)

**Ours** — combining at sampling, [src/model/cfg.py:20-22](../src/model/cfg.py#L20-L22) and [model.py:157-162](../src/model/symmcd/model.py#L157-L162)
```python
def guide(cond: torch.Tensor, uncond: torch.Tensor, w: float) -> torch.Tensor:
    """out = uncond + w * (cond - uncond). w=1 -> conditional, w=0 -> unconditional."""
    return uncond + w * (cond - uncond)
```
```python
        def run(sp, wy, x, z, sg, t):
            oc = self._forward(sp, wy, x, z, sg, t, cvals, cpres)
            if not use_cfg:
                return oc
            ou = self._forward(sp, wy, x, z, sg, t, cvals, null)
            return {k: guide(oc[k], ou[k], guidance) if torch.is_tensor(oc[k]) else oc[k] for k in oc}
```

**diffusers** — `pipeline_stable_diffusion.py`, `StableDiffusionPipeline.__call__`
```python
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)
```

**Same:**
- **Formula.** `uncond + w·(cond − uncond)`, with the same convention: w = 1 means no extra guidance.
- **Dropout in training.** Dropping the condition for a fraction of training examples, so one network learns both predictions, is the method of Ho & Salimans (2022).

**Different:**
- **Batching.** diffusers runs both passes in one batched call and splits the result with `chunk(2)`; ours makes two calls.
- **Which outputs are guided.** Ours guides every output head, including the token logits.
- **Dropout scheme.** Ours also drops individual condition fields (5%) as well as all conditions together (15%).

---

## 8. Summary table

| Property | Our code | Matching reference code | Status |
|---|---|---|---|
| D1 lattice noising | `model.py:116-120`, `diffusion.py:36-38` | diffusers `DDPMScheduler.add_noise`, `betas_for_alpha_bar` (cosine) | same formula and constants |
| D1 coordinate noising | `model.py:109-111`, `diffusion.py:19-20` | DiffCSP `forward` (`(x + σ·ε) % 1`); diffusers `ScoreSdeVeScheduler.set_sigmas` | same, plus Wyckoff projection |
| D1 token masking | `model.py:102-104` | MDLM `q_xt` | same operation |
| D2 priors | `model.py:171-175` | diffusers `randn` latents; DiffCSP uniform coordinates; MDLM all-mask | same priors |
| D3 time embedding | `conditioning.py:36-40`, `model.py:89` | diffusers `get_timestep_embedding` | same sinusoidal form |
| D3 injection | `conditioning.py:77-85`, `denoiser.py:79, 107` | DiT `modulate` + zero-init `adaLN_modulation` | same adaLN-Zero idea |
| D4 random t | `model.py:99` | diffusers training loop `torch.randint(...)` | continuous instead of integer |
| D4 lattice loss | `model.py:135` | diffusers `F.mse_loss(model_pred, noise)` | same ε-MSE |
| D4 coordinate loss | `model.py:112-113, 134`, `diffusion.py:22-29` | DiffCSP `d_log_p_wrapped_normal`, `loss_coord` | same score, σ-scaled |
| D4 token loss | `model.py:126-132` | D3PM / MDLM masked cross-entropy | same objective, unweighted |
| D5 loop t = 1 → 0 | `model.py:176-184` | diffusers pipeline loop + `scheduler.step` | same |
| D5 lattice step | `model.py:197-201` | diffusers `DDIMScheduler.step` (η = 0) | term-for-term match |
| D5 coordinate step | `model.py:188-194` | diffusers `ScoreSdeVeScheduler.step_pred` | term-for-term match |
| D5 token step | `model.py:204-217` | absorbing-diffusion reverse (D3PM / MDLM) | exact reverse of linear masking |
| Guidance | `cfg.py:7-22`, `model.py:157-162` | diffusers SD pipeline CFG | same formula |

---

## 9. Measurements

These were measured on 22 Nov 2026 by running the code above directly, with no training. The checks are kept in `tests/test_diffusion_properties.py`. That file was not run as part of preparing this report.

| Check | Expected for a diffusion model | Measured |
|---|---|---|
| ᾱ(0), ᾱ(1) | 1 and ≈ 0 | 1.000, 0.00001 |
| ᾱ monotone | decreasing | yes |
| Lattice at t = 1 | N(0, 1) | mean 0.006, std 0.998 |
| σ(0), σ(1) | small, large | 0.005, 0.500 |
| Coordinates at t = 1 | Uniform[0, 1) | KS distance 0.005 (0.676 at t = 0.1) |
| Coordinate target vs true score | equal | relative error ≤ 7×10⁻⁴ |
| Coordinate target vs ε, small σ | equal | correlation 1.000000 |
| Masked fraction at t | equals t | 0.000 / 0.250 / 0.498 / 1.000 |
| Network output vs t | depends on t | lattice output differs by up to 0.04 |
| Sampling order | t = 1 → 0 from the prior | 1.0, 0.9 … 0.1; first call all-MASK |
| Network calls per step | 2 with guidance | 20 calls in 10 steps |

To reproduce:
```bash
pytest tests/test_diffusion_properties.py -v
```

---

## 10. What this does and does not prove

- **Proves:** the model is a diffusion model by construction. Every defining component is present, and each one is the same operation as in established diffusion code (diffusers, DiT, DiffCSP, MDLM), adapted to crystals.
- **What the crystal adaptations are:**
  - continuous time
  - wrapping coordinates into the periodic cell
  - projecting noise and updates onto Wyckoff subspaces
  - lattice constraints by crystal system
  - per-space-group masks on Wyckoff tokens

  None of these changes the diffusion structure.
- **Does not prove:** that the model generates good crystals. It has only been trained for two steps on test fixtures, so sample quality is unknown until Regime A training and evaluation are done.
- **Rules out other model families:**
  - not a VAE: no encoder and no learned latent prior
  - not a GAN: no discriminator or adversarial loss
  - not autoregressive: all sites are generated together and refined over many steps

---

## 11. Sources

**Reference code** (fetched 22 Nov 2026, default branch):
- https://raw.githubusercontent.com/huggingface/diffusers/main/src/diffusers/schedulers/scheduling_ddpm.py
- https://raw.githubusercontent.com/huggingface/diffusers/main/src/diffusers/schedulers/scheduling_ddim.py
- https://raw.githubusercontent.com/huggingface/diffusers/main/src/diffusers/schedulers/scheduling_sde_ve.py
- https://raw.githubusercontent.com/huggingface/diffusers/main/examples/text_to_image/train_text_to_image.py
- https://raw.githubusercontent.com/huggingface/diffusers/main/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py
- https://raw.githubusercontent.com/huggingface/diffusers/main/src/diffusers/models/embeddings.py
- https://raw.githubusercontent.com/facebookresearch/DiT/main/models.py
- https://raw.githubusercontent.com/jiaor17/DiffCSP/main/diffcsp/pl_modules/diff_utils.py
- https://raw.githubusercontent.com/jiaor17/DiffCSP/main/diffcsp/pl_modules/diffusion.py
- https://raw.githubusercontent.com/kuleshov-group/mdlm/master/diffusion.py

diffusers is Apache-2.0 licensed. The DiT, DiffCSP and MDLM licences were not checked; the excerpts here are short quotations for comparison only.

**Papers:**
- Ho, Jain & Abbeel (2020) — DDPM
- Nichol & Dhariwal (2021) — Improved DDPM (cosine schedule)
- Song, Meng & Ermon (2021) — DDIM
- Song et al. (2021) — score-based generative modelling through SDEs
- Austin et al. (2021) — D3PM
- Ho & Salimans (2022) — classifier-free guidance
- Peebles & Xie (2023) — DiT
- Jiao et al. (2023) — DiffCSP
- Sahoo et al. (2024) — MDLM
- Levy et al. (2025) — SymmCD
