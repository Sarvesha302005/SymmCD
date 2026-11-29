# Model review: issues and fixes

Status as of 2026-11-24. This combines three sources:

- **R1**: comparison with DiffCSP (11 issues)
- **R2**: static code review (13 issues + 5 cathode-specific risks)
- **Own**: problems found while working on the code

Every item was checked against the current code. Where a claim could be measured, it was. Each item records its source, a verdict, the evidence, the proposed fix and its size.

Status values: **Fixed** (done and tested), **Open** (agreed, not implemented), **Test** (needs training/sampling evidence before deciding), **Invalid** (claim doesn't hold).

Fixes were approved on 2026-11-24 for every item verified as a real issue; see "Implementation".

---

## Priority summary

| Status | Items |
|---|---|
| **Fixed 2026-11-24** (see "Implementation" below) | G1, G2, G3 (a, b, d), L1, L2, L3, C1, C2, C3, D1, D2, D3, D4 (logging), D5, D6 (logging), E1, E4 |
| **Fixed earlier** | F1–F5 |
| **Still open** | G3 (c) edge-budget batching (only needed if real training runs out of memory); D4 loss-weight tuning (needs training runs) |
| **Decide with ablations** (need training evidence) | C4, G4, G5, E2, E3 |

---

## Implementation (2026-11-24)

Every item below has a regression test in `tests/test_review_fixes.py` (plus updates to `test_symmetry_model.py`, `test_diffusion_properties.py` and `test_dedup_split_rank.py`). `pytest`: 90 passed. `--smoke` runs end to end.

| ID | What changed | Where |
|---|---|---|
| G1 | Messages accumulated in float32. Edge geometry and the k → lattice conversion run outside autocast: `matrix_exp` in bf16 produced NaN cells, which the new test caught. | `denoiser.py` `InteractionLayer`, `SymmCDDenoiser.graph`; `model.py` `_lattice` |
| G2 | Messages × cosine envelope, divided by (1 + Σ envelope). log(1 + Σ envelope) goes to each layer as a soft coordination number. | `denoiser.py` |
| G3 | (a) The dense float tensors were already removed by F2. (b) Edges are built once per network step and shared by both guidance passes. (d) New `model.grad_checkpoint` option. | `model.py` `sample.run`, `denoiser.py` |
| L1 | k-vector lattice, L = expm(Σ kᵢBᵢ): every k gives a valid cell. Crystal-system constraints are masks on k (monoclinic with unique axis b; hexagonal axes for trigonal). The network and the CIF writer use one conversion. | `geometry.py` (rewritten), `dataset.py`, `model.py` |
| L2 | Tier 1 lattice check on the Niggli cell (volume per atom, thinnest height, aspect), thresholds in `infer.screen.lattice`. Every decode failure carries a reason. `lattice_sane_rate` reported in the training validity check and the eval gate. | `screen.py` `lattice_check`, `io.py` `decode_with_reason`, `train/common.py`, `evaluate.py` |
| L3 | The lattice head gets log(1 + real sites) and log(1 + atoms from known Wyckoff tokens). | `denoiser.py` `N_LAT_EXTRA`, `model.py` `_lat_extra` |
| C1 | Langevin corrector before each predictor step (`infer.corrector_step_lr`, default 1e-5; 0 disables). | `model.py` `sample` |
| C2 | Coordinate target divided by its RMS at σ (quadrature table, `CoordSchedule.eps_norm`); the sampler multiplies it back. The target std is now 1.00 ± 0.02 at every σ. | `diffusion.py`, `model.py` |
| C3 | Wyckoff tokens are masked with probability `mask_prob(t)`, which is 0 below `model.unmask_end_t` (0.3, σ ≈ 0.02). The sampler follows the same schedule. | `diffusion.py` `mask_prob`, `model.py` |
| D1 | Explicit site-count head, conditioned on the conditions and the space group. Padding slots are NULL from the start, so they never enter the graph or the loss (this fixes the phantom atoms). The per-primitive-cell atom budget (`infer.max_primitive_atoms`) applies to the count and to every Wyckoff choice, using the cheapest way to fill the remaining sites. 2,560 stress samples: 0 over budget. | `model.py` `_count_logits`, `_min_atoms`, `_reveal_wyckoff` |
| D2 | (a) A fixed point already taken can't be chosen again (0 violations in the same stress run). (b) The Wyckoff token is revealed first and the species one step later, conditioned on it; training additionally masks species with probability `model.species_lag_mask`. | `model.py` |
| D3 | `infer.sg_guidance` (default 1.0) for space group and site count, separate from the denoiser's w; `infer.sg_override`; space-group entropy reported per method and in the gate. | `model.py`, `generate.py`, `evaluate.py`, `metrics.py` |
| D4 | The training log now has `acc_species` and `acc_wyckoff` (masked real sites only; padding is no longer in either loss) and `coords_dof0..3`. | `model.py` `_diagnostics` |
| D5 | Vocabulary built from training rows. Val/held-out rows with unseen tokens are dropped and counted (`featurize_reason_wyckoff_token_not_in_train`). | `features.py` |
| D6 | `featurize_with_reason`; every featurize drop is counted by reason. | `symmetry.py`, `features.py` |
| E1 | `infer.enforce_ion`: at a crystal's first species reveal without the ion, the slot most likely to hold it gets it. Applied to the unconditional baseline too, so the comparison stays fair. Training and sampling use the same element allowlist; rows with other elements are dropped at featurize. Ion presence reported per method. | `model.py` `_reveal_species`, `generate.py`, `features.py`, `evaluate.py` |
| E4 | Verdict = more usable candidates within ±0.2 V per 1,000 generated AND hit rate not worse. MAE is reported as secondary. | `metrics.py`, `evaluate.py` |

**Checkpoints:** the lattice representation, the count head and the layer inputs changed, so checkpoints from before 2026-11-24 can't be loaded. None exist beyond smoke runs.

---

## F. Already fixed

| ID | Issue | Source | Fix | Evidence |
|---|---|---|---|---|
| F1 | Symmetry operations applied wrongly. The einsum was `boxy,bky->boky` (column sums × x), not R·x, so images were wrong for every operation that mixes axes: all hexagonal/trigonal groups and the axis-swapping cubic operations. Featurisation, loss and decoding were unaffected, so earlier tests passed. | Own | `bokx` ([denoiser.py:99](../src/model/symmcd/denoiser.py#L99)) | `tests/test_edges.py` |
| F2 | Only the nearest periodic copy was used, so cells smaller than 2 × cutoff missed neighbours (LiCoO₂, a = 2.82 Å). | Own, R2#2 | Enumerate lattice translations from the cell heights; distances measured in Cartesian space | LiCoO₂, LiFePO₄, LiMn₂O₄, MgO match pymatgen's neighbour list exactly |
| F3 | Coinciding symmetry images on special positions were counted up to the stabiliser order. | Own, R2#3 | `unique_images` keeps one copy per distinct point and keeps distinct translated copies | same tests |
| F4 | Network too small for ~1M training rows (6 × 256, 5.2M params). | Own | 8 × 1024 (80.6M), SymmCD's tuned size; smoke config stays 2 × 32 | `configs/model/symmcd.yaml` |
| F5 | `import torchw` typo broke every model import. | Own | restored | pytest |

R2#2's description (axis-by-axis rounding picking the wrong image in skewed cells, one displacement per operation) applied to the old code. The new search covers every translation inside the cutoff for any cell shape: the bound uses perpendicular heights, so it holds for skewed and triclinic cells too.

---

## G. Graph and network

### G1 · bf16 training crashes on the first batch — **Fixed**
- **Source:** R2#1. **Verdict:** valid, reproduced.
- **Evidence:** under `torch.autocast(dtype=bfloat16)` the message MLP outputs bf16, while `agg = zeros_like(h)` is fp32. `index_add_` raises `self (Float) and source (BFloat16) must have the same scalar type`. `train.common.amp: true` is the default on CUDA, so the first real Regime A batch fails. CPU smoke runs use `amp: false`, which is why this was never seen.
- **Fix:** accumulate messages in fp32 (`m.float()` before `index_add_`, then cast back); compute the edge geometry (distances, lattice) outside autocast in fp32. Add a test that runs one layer under CPU bf16 autocast.
- **Size:** small.

### G2 · Messages jump at the cutoff — **Fixed**
- **Source:** R2#11. **Verdict:** valid.
- **Evidence:** the RBF features fade to zero at 6 Å, but the message also uses node features and Fourier(d), so a neighbour crossing the cutoff makes its whole message vanish at once. The mean's denominator (edge count) also jumps.
- **Fix:** multiply each message by the cosine envelope and use an envelope-weighted mean: Σ env·m / Σ env. A mean also hides how many neighbours a site has, which carries coordination information, so add log(1 + Σ env) as a node feature in each layer.
- **Size:** small.

### G3 · Graph memory and repeated work — **Fixed (a, b, d); (c) open**
- **Source:** R1#10, R2#11. **Verdict:** valid.
- **Evidence:** `build_edges` still allocates a dense B × O × K × K mask before filtering. With guidance, the conditional and unconditional passes rebuild identical geometry, doubling edge construction every step.
- **Fix:** (a) build candidate pairs sparsely from active sites only; (b) compute edges once per sampling step and pass them to both guidance passes; (c) batch by an edge budget instead of a fixed crystal count; (d) optional activation checkpointing for 8 × 1024.
- **Size:** medium.

### G4 · Rare Wyckoff tokens share no information — **Test**
- **Source:** R2#9 (and the earlier SymmCD comparison). **Verdict:** valid.
- **Evidence:** each (space group, letter, stabiliser, offsets) token has its own embedding and output class. SymmCD encodes site symmetry per axis, shared across groups.
- **Fix:** keep exact tokens for decoding; add shared input features to the token embedding: site-symmetry point group, multiplicity, number of free coordinates (an MLP added to `wy_emb`).
- **Size:** medium.

### G5 · Absolute fractional coordinates as node input — **Test**
- **Source:** R2#10. **Verdict:** partly valid.
- **Evidence:** nodes get `Fourier(frac)`. In groups with symmetry elements the absolute position is meaningful (it says where the site sits relative to mirrors and axes), and standardisation fixes the origin. In P1 and along polar axes the origin is arbitrary, so equivalent descriptions look different.
- **Fix:** first measure: run the model on symmetry-equivalent descriptions (allowed origin shifts, other orbit representatives) and compare outputs. If they differ materially, augment training with allowed origin shifts.
- **Size:** small test, medium fix.

---

## L. Lattice

### L1 · Impossible boxes, silent squashing, two box calculations — **Fixed**
- **Source:** R1#1, #2, #4; R2#4. **Verdict:** valid. Only triclinic crystals (space groups 1–2) can produce impossible angle sets; the other crystal systems have at most one free angle.
- **Evidence:** angles are clamped independently to 20–160° ([geometry.py:49-53](../src/model/symmcd/geometry.py#L49-L53)). For a = b = c = 5 Å and α = β = γ = 150°, the network's `lattice_matrix` clamps a negative square root and builds a different box of 1.25 Å³ (instead of ~125). pymatgen builds a 0-volume box for the CIF, which `decode` silently drops (`volume < 1`). It also happens in training on noisy triclinic lattices.
- **Fix:** switch to the k-vector lattice used by SymmCD/DiffCSP++: L = expm(Σ kᵢBᵢ). It always gives positive volume, crystal-system constraints become masks on k, and the network and the CIF writer share one conversion. Tests: lattice → k → lattice round trip on fixtures; random k always gives positive volume; masked k keeps the crystal system.
- **Size:** about half a day (`geometry.py`, `dataset.py`, `model.py`, `symmetry.py`).

### L2 · No check for absurd but possible boxes — **Fixed**
- **Source:** R1#3. **Verdict:** valid.
- **Evidence:** `decode` only checks for finite volume ≥ 1 Å³ ([io.py:67](../src/model/symmcd/io.py#L67)). The tier 1 minimum distance catches some flat cells, not long thin ones.
- **Fix:** tier 1 checks for volume per atom within a configured range, minimum perpendicular height, and Niggli-reduced angles within limits (thresholds in `configs/infer/`). `decode` returns a rejection reason. Log `lattice_sane_rate` in training validity and `reports/eval.md`.
- **Size:** small.

### L3 · Lattice head doesn't know the atom count — **Fixed (inputs); density prior not needed yet**
- **Source:** R2#12. **Verdict:** valid.
- **Evidence:** the lattice head sees mean-pooled site features, the lattice embedding and the condition. Cell size scales with atom count, which it has to infer indirectly.
- **Fix:** add the number of real sites and the estimated full atom count (sum of multiplicities of revealed Wyckoff tokens) as lattice-head inputs. If generated densities drift, scale the initial lattice noise by atom count (MatterGen's density-aware prior).
- **Size:** small.

---

## C. Coordinate diffusion and sampling

### C1 · No corrector step — **Fixed**
- **Source:** R1#5. **Verdict:** valid.
- **Evidence:** our sampler is predictor-only; DiffCSP and SymmCD add a Langevin corrector each step.
- **Fix:** add a DiffCSP-style corrector (`corrector_step_lr` in config). It doubles network calls, so compare 500 predictor–corrector steps with 1,000 predictor-only steps on validation.
- **Size:** small.

### C2 · Weak coordinate training signal at high noise — **Fixed**
- **Source:** R1#8. **Verdict:** valid, measured.
- **Evidence:** the spread (std) of our coordinate target is 1.00 at σ ≤ 0.1, 0.87 at σ = 0.2, 0.46 at σ = 0.3 and 0.03 at σ = 0.5. The noisiest ~quarter of training contributes almost nothing to the loss. DiffCSP divides its target by `sigma_norm` so the spread is 1 at every σ.
- **Fix:** precompute a `sigma_norm(σ)` table, divide the target by √sigma_norm in the loss, and multiply back when sampling. Test: target std ≈ 1 at every σ.
- **Size:** small.

### C3 · Late-revealed sites get little cleanup — **Fixed**
- **Source:** R1#7, R2#8 (switch from unconstrained to constrained motion). **Verdict:** valid.
- **Evidence:** a site unmasks with probability (t − s)/t per step, so reveal times are spread evenly over t. About 10% of sites are revealed at t < 0.1 (σ < 0.008), then snapped onto their Wyckoff position with almost no denoising left, so they can end up too close to another atom. Before reveal a site moves freely; after reveal it moves only within its Wyckoff subspace.
- **Fix:** reveal every token by `unmask_end_t` (e.g. 0.3, σ ≈ 0.02), so every site has ≥ 30% of the trajectory under its constraint. Optionally add a few corrector-only steps at the end.
- **Size:** small.

### C4 · Approximate score on Wyckoff sites with coupled coordinates — **Test**
- **Source:** R2#8. **Verdict:** valid as an approximation; its impact is unknown.
- **Evidence:** noise is projected onto the Wyckoff subspace, but the wrapped-normal target is computed one axis at a time. For constraints that couple axes (e.g. x, x, x or x, 2x, z) the components are correlated. The approximation is exact at small σ and only matters where wrapping matters (large σ).
- **Options:**
  1. Diffuse the free Wyckoff parameters directly (the exact approach; larger change).
  2. Diffuse unconstrained and project at the end, as SymmCD does (simplest; reintroduces SymmCD's final snapping).
- **Recommendation:** apply C3 first, then compare option 2 against the current method as an ablation. Move to option 1 only if constrained diffusion clearly helps.
- **Size:** option 2 small, option 1 large.

---

## D. Discrete choices: sites, species, Wyckoff, space group

### D1 · Site count comes from 24 padded slots — **Fixed (options 1 and 2)**
- **Source:** R1#6, R2#6. **Verdict:** valid.
- **Evidence:** nothing limits the total atom count while sampling. The only check is `max_atoms: 200` at decode, counted in the conventional cell, while Regime A trains on ≤ 20 atoms per primitive cell (≤ ~80 conventional). A sample can also end up empty (all NULL). Padding slots take part in the masked-token loss as easy NULL predictions.
- **Phantom atoms (verified):** `active = species != SPECIES_NULL` is computed from the *masked* input ([model.py:90](../src/model/symmcd/model.py#L90), [model.py:103](../src/model/symmcd/model.py#L103)). A masked padding slot reads as MASK, not NULL, so it enters the graph as an atom at its random padding position. In training this happens with probability t per padding slot. In sampling all 24 slots start masked, so every crystal begins with 24 graph nodes until the empty ones are revealed as NULL. Real atoms therefore receive messages from neighbours that don't exist.
- **Fix:**
  1. *Short term:* atom budget during sampling. Track the running sum of Wyckoff multiplicities and only allow tokens that fit `max_atoms_primitive`. Compare per primitive cell in `decode`, and report the generated size distribution against the training data.
  2. *Next:* an explicit site-count head, conditioned on the space group and the conditions (SymmCD samples this count from the data), so the model generates exactly that many real sites. This also removes the phantom atoms: padding slots become NULL and inactive from the start, in both training and sampling.
  3. *If 2 is deferred:* keep masked padding slots out of the graph during training, and give masked slots a learned "possibly empty" weight on their outgoing messages during sampling.
- **Size:** 1 medium, 2 medium, 3 small.

### D2 · Species and Wyckoff drawn independently, then frozen — **Fixed (a, b)**
- **Source:** R2#7. **Verdict:** valid.
- **Evidence:** at reveal, the element and the Wyckoff token of a site are sampled separately from the same output ([model.py:208-215](../src/model/symmcd/model.py#L208-L215)) and never revised. Two sites can take the same fixed-point position (a 0-degree-of-freedom orbit), which places two atoms on top of each other.
- **Fix:** (a) forbid reusing a 0-DOF Wyckoff position already occupied in the same crystal; (b) reveal the Wyckoff token first and the species on a later step, so the species is conditioned on it. Tier 1's 0.5 Å check stays as a backstop. Allowing revealed tokens to be revised (remasking) is a later option.
- **Size:** small (a), medium (b).

### D3 · Space-group guidance can collapse diversity — **Fixed**
- **Source:** R1#11, R2 cathode risk 2. **Verdict:** valid.
- **Evidence:** the same guidance w = 2.5 is applied to the space-group logits ([model.py:165-167](../src/model/symmcd/model.py#L165-L167)), which sharpens the distribution toward a few groups. The head chooses the group from the conditions alone, so it can learn "voltage range → dominant group".
- **Fix:** a separate `sg_guidance` (default 1.0); an explicit space-group override for users; report space-group entropy and coverage against the held-out set, and how they change when voltage is swept at fixed ion and capacity.
- **Size:** small.

### D4 · Equal loss weights and padding-inflated accuracy — **Fixed (logging); weight tuning needs runs**
- **Source:** R2#13. **Verdict:** valid.
- **Evidence:** all five loss weights are 1. Masked padding slots count in the species and Wyckoff losses as easy NULL predictions. SymmCD's tuned weights are very different (lattice 5, species 0.1, symmetry 10).
- **Fix:** log real-site and padding accuracy separately, and coordinate error by Wyckoff degrees of freedom. Tune the weights on validity and composition validity, using SymmCD's weights as one candidate.
- **Size:** small (logging), tuning needs runs.

### D5 · Held-out structures shape the Wyckoff vocabulary — **Fixed (training-split vocabulary)**
- **Source:** R2#5. **Verdict:** valid.
- **Evidence:** `build_features` builds the vocabulary from every featurised row, held-out included ([features.py:56-63](../src/model/symmcd/features.py#L56-L63)), before training selects its split. Held-out structures therefore decide which site types the generator can express. The effect is mild, but it is a leak.
- **Fix:** build the vocabulary from the crystallographic tables (every Wyckoff position of the 230 groups, with the same canonical key), so it doesn't depend on the data. Report how many held-out sites fall outside the tokens seen in training.
- **Size:** small to medium.

### D6 · Training structures in a non-standard setting — **Invalid as stated; logging gap fixed**
- **Source:** R1#9.
- **Evidence:** `featurize` re-standardises every structure with spglib, requires the default Hall setting, and rejects any structure whose orbits don't rebuild the cell exactly. A structure in a non-standard setting is dropped, not mislabelled.
- **Remaining gap:** drops aren't counted by reason. Return a reason from `featurize` and log the counts, as `clean` does. Tiny.

---

## E. Cathode conditioning and evaluation

### E1 · The working ion is only a soft condition — **Fixed**
- **Source:** R2 cathode risk 1. **Verdict:** valid.
- **Evidence:** nothing forces the requested ion into the composition; screening rejects samples without it. Element masks also differ: training only masks `MASK`, while sampling applies an element allowlist.
- **Fix:** measure the ion-presence rate first. If it's low, enforce it at sampling (when no site holds the ion after reveal, give the ion to the slot most likely to hold it, or resample). Apply the same allowlist in the training loss and in sampling.
- **Size:** small.

### E2 · Combined condition targets may be rare in the data — **Test**
- **Source:** R2 cathode risk 3. **Verdict:** valid.
- **Evidence:** every request adds fixed hidden targets `e_hull = 0.0` and `delta_vol = 0.02` ([configs/infer/default.yaml:12-13](../configs/infer/default.yaml#L12-L13)) to ion, voltage and capacity. Each value is plausible, but the combination may be rare.
- **Fix:** staged ablation. Show control with ion, voltage and capacity alone first, then add each hidden target and measure its effect.
- **Size:** evaluation runs only.

### E3 · Full fine-tuning may erode the pretrained model — **Test**
- **Source:** R2 cathode risk 4. **Verdict:** valid risk.
- **Evidence:** Regime B fine-tunes every weight on ~25k cathode rows.
- **Fix:** compare against freezing the backbone and training only the condition encoder and FiLM layers (MatterGen's adapter approach). Track Regime A validity during Regime B.
- **Size:** medium.

### E4 · The final verdict can reward answering fewer requests — **Fixed**
- **Source:** R2 cathode risk 5. **Verdict:** valid.
- **Evidence:** `conditioning_beats_baseline` compares only `voltage_mae` ([metrics.py:63-71](../src/eval/metrics.py#L63-L71)), and MAE ignores requests with no returned candidate. A model can win on MAE while answering fewer requests. `hit_rate` counts misses as failures but isn't used in the verdict.
- **Fix:** with the same screening budget for both methods, base the verdict on **usable candidates per 1,000 generated** that fall within ±0.2 V and meet the requested capacity, together with hit rate (misses count as failures) and answered rate. Report MAE as secondary. This separates a better generator from a lucky ranker.
- **Size:** small.

---

## Things the reviews agree on keeping

- The asymmetric-unit representation and FiLM conditioning on ion, voltage and capacity.
- Wyckoff tokens for exact decoding (G4 adds shared features rather than replacing them).
- Fixing geometry correctness (graph, lattice, site count) matters more than adding depth or copying another denoiser.
