# Ion- and Voltage-Conditioned Cathode Generator (SymmCD)

Give it a working ion, a target voltage and a target capacity. It returns the top-5 novel, stable cathode structures as CIF files.

```python
import cathode_gen
cifs = cathode_gen.generate(ion="Li", voltage=3.6, capacity=150, n=1000, top_k=5)
```

The model is a symmetry-aware crystal diffusion model (SymmCD) trained **from scratch** on two datasets:

- **LeMat**: DFT structures and hulls.
- **Energy-GNoME**: cathodes with ML-predicted labels.

Li is the primary target. Na, K, Mg, Ca and other ions are accepted, but their results are less accurate. [CLAUDE.md](CLAUDE.md) is the full specification.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# plus ONE MLIP backend for screening, e.g.  pip install orb-models   (see reports/energy_check.md)
```

Python 3.10+ is required (tested on 3.13). For real training, install the CUDA build of PyTorch that matches your driver.

### Baseline reference code (optional)

`external/baselines/` holds the published CDVAE, DiffCSP, MatterGen and SymmCD code as git submodules, pinned to the commits used for the design comparison in [docs/](docs/). The pipeline does not import them. To fetch them after cloning:

```bash
git submodule update --init
```

## One command

```bash
python run_pipeline.py --config configs/default.yaml        # download -> ... -> evaluate
```

| flag | meaning |
|---|---|
| `--dry-run` | print the stage plan, resolved paths and config; execute nothing |
| `--smoke` | whole pipeline on in-repo fixtures (`tests/fixtures/`, 50 structures), CPU, 2 training steps, toy MLIP; about 1 min |
| `--from S --to S` / `--only S [S..]` | stage selection |
| `--force S [S..]` (or `all`) | rerun stages even if they are cached |
| `key=value ...` | OmegaConf overrides, e.g. `train.a.max_steps=1000 data.num_workers=8` |

**Caching.** A stage is skipped when its outputs exist and its hash is unchanged. The hash covers the stage's config sub-tree plus the hashes of the stages before it, so changing `data.clean.*` reruns `clean` and every stage after it.

## Stages

| # | stage | output | what it does |
|---|---|---|---|
| 1 | `download` | `data/raw/` | LeMat-Bulk (`compatible_pbe`), LeMat-Bulk-DFT-Hull-All and the Energy-GNoME cathodes (CSV + CIFs); logs row counts |
| 2 | `energy_check` | `reports/energy_check.{md,json}` | functional and corrections, units, known stable compounds; **MLIP choice** (lowest Hull-All MLIP-hull error vs `dft_hull`); `dft_hull` vs Stability discharge on overlaps → merge or add a source token |
| 3 | `clean` | `data/interim/clean.parquet` | 3D only; no noble gases or f-block; sites ≥ 0.5 Å apart; hull outliers removed; spglib (symprec 0.1) → primitive Niggli; Energy-GNoME filters (charge stability ≤ 0.1, bottom 25% of confidence dropped, insertion types only) |
| 4 | `merge` | `data/interim/merged.parquet` | LeMat dedup by `entalpic_fingerprint`; cross-source StructureMatcher. On overlap, one LeMat row is kept with the Energy-GNoME values tagged `eg_*` (`reports/overlaps.csv`) |
| 5 | `voltage_mining` | `data/interim/pairs.parquet` | Voltage Mining protocol: remove the ion, StructureMatcher (ltol 0.2, stol 0.3), `InsertionElectrode` cross-checked with the closed-form voltage formula, same +U setting, ΔV ≤ 20%, cross-database pairs tagged, sanity table |
| 6 | `label` | `data/processed/master.parquet` | §3 schema; `source` and `label_source` provenance; per-row weights |
| 7 | `split` | `split` column, `reports/split.json` | seeded hash by **framework** chemical system (ion removed), so a cathode and its host never straddle splits; leakage check |
| 8 | `counts` | `reports/counts.md` | rows per ion, DFT vs ML, voltage range per ion (written before any training) |
| 9 | `train_a` | `ckpt/symmcd_A.pt` | featurizes to the SymmCD representation, then pretrains from random init on `nsites ≤ 20` |
| 10 | `train_b` | `ckpt/symmcd_B.pt` | fine-tunes on cathode rows, conditioned on ion, voltage and capacity, with hidden conditions `e_hull` and `delta_vol`; 15% condition dropout for classifier-free guidance |
| 11 | `evaluate` | `reports/eval.{md,json}` | Regime A gate (validity, S.U.N.); held-out requests, conditioned model vs **unconditional + the same ranking**; voltage MAE and ±0.2 V hit rate per ion and per 0.5 V bin |

`infer` is not a stage. `generate.py` and `evaluate` both use it.

## Inference

```bash
python generate.py --ion Li --voltage 3.6 --capacity 150            # uses ckpt/symmcd_B.pt
python generate.py --ion Na --voltage 3.0 --capacity 120 --n 2000 --guidance 2.0
```

Results go to `outputs/<request_id>/`:

| file | contents |
|---|---|
| `rank{1..5}_<formula>.cif` | the returned structures |
| `report.csv` | one row per returned structure: E_hull, E_hull charged, V, Q, ΔV, path dimension |
| `candidates.csv` | every sample with its pass/fail flags |
| `request.json` | the request parameters |

Screening order (§7):

1. Sample ~1,000 structures.
2. Tier 1: sites ≥ 0.5 Å apart, SMACT charge balance, ion present.
3. Remove duplicates among samples (StructureMatcher).
4. Novelty check against the master table (LeMat + Energy-GNoME).
5. Relax with one MLIP.
6. Discharged E_hull ≤ 0.03 eV/atom: MLIP energy with MP2020 corrections, placed on the LeMat DFT hull.
7. Remove the redox-accessible ions and relax the lowest-Ewald orderings (≥ 3 when several exist). Requires charged E_hull ≤ 0.1, and gives the achieved voltage and ΔV.
8. Usable: capacity ≥ request, ΔV < 5%, Li-path dimension ≥ 2.
9. Rank by |V − V_target|, ties broken by E_hull.

## Model

All model code is in [src/model/symmcd/](src/model/symmcd/).

**Representation.** Each crystal is a space group, a lattice constrained by its crystal system, and K asymmetric-unit slots. Each slot holds (species, Wyckoff token, fractional xyz); empty slots are NULL-padded.

**Wyckoff tokens.** A token stores the affine projection onto its Wyckoff position's fixed subspace. The canonical orbit member is chosen so the projection does not depend on which atom spglib lists first. Symmetry operations come from spglib's database, in the default Hall setting, and expand the asymmetric unit to the full cell. The token vocabulary is built from the data. `tests/test_symmetry_model.py` checks the round trip with StructureMatcher.

**Diffusion.** Each part of the crystal is noised differently:

| part | noise process |
|---|---|
| coordinates | wrapped-normal score matching, projected onto Wyckoff subspaces |
| lattice | DDPM on the crystal system's free parameters |
| species and Wyckoff tokens | absorbing-state (mask) discrete diffusion |
| space group | predicted from the condition by a classifier head |

**Denoiser.** The network passes messages on the periodic radius graph of the expanded cell: every symmetry image within the cutoff, minimum-image convention. Edge features are invariant: distance RBF, Fourier features of the fractional displacement, and lattice parameters. Every layer is FiLM-modulated by time + condition. The conditions are:

- `ion`: learned embedding
- `voltage`, `capacity`: Gaussian RBF embeddings
- `e_hull`, `delta_vol`: hidden conditions, fixed at sampling (0 eV/atom and 0.02)
- `source`: only if `energy_check` requests a source token

**Loss.** The sum of the space-group, Wyckoff, species, coordinate and lattice terms, multiplied by the row `weight`.

**Training.** AdamW, cosine learning rate with warmup, gradient clipping, EMA weights, optional bf16 autocast on CUDA.

## Expected outputs and hardware

| run | hardware | rough cost |
|---|---|---|
| `--smoke` | any CPU | about 1 min, a few MB in `runs/smoke/` |
| download | disk | LeMat about 5.3M rows: tens of GB in the HF cache plus parquet shards |
| clean / merge / mining | 16+ CPU cores, ≥ 64 GB RAM | hours (spglib and StructureMatcher dominate; parallel, `data.num_workers`) |
| `train_a` (default 300k steps) | 1× A100/H100 40–80 GB | days; reduce `train.a.batch_size` if out of memory (edges scale with the number of symmetry operations) |
| `train_b` | same GPU | hours |
| `evaluate` / `generate` (1,000 samples) | GPU for sampling, GPU or CPU for the MLIP | minutes to hours, dominated by MLIP relaxations (`infer.screen.max_relax`) |

Targets (CLAUDE.md §4):

- Regime A: > 98% validity and 15–20% S.U.N.
- Regime B: voltage MAE must beat the unconditional baseline with the same ranking. Li is the main result.

## Assumptions and approximations

**Settled by the local Energy-GNoME CSV:**

- *Max Volume expansion* is a **ratio** (mean 0.046), so the < 5% rule is `< 0.05`.
- The unlabelled columns 07/09/11/13/15 are the `(deviation)` ± spreads.
- `Cathode Type` is always `insertion`.
- CIFs live at `<_folder_path>/<File>.cif`.

**LeMat energies and hulls:**

- Hull-All units (hull in eV/atom, energies in eV/cell) are assumed. `energy_check` verifies them on known stable compounds and reports whether `true_energy` contains corrections.
- The energy used for mining is set by `data.mining.energy_field`.

**Structure storage:** master rows store structures as `lattice`, `frac_coords` and `atomic_numbers` columns. This converts back to pymatgen exactly and is more compact than JSON.

**Path dimension:** the ion-path check is a built-in **bond-valence-sum approximation** of softBV:

- It uses Brese & O'Keeffe parameters, a barrier measured relative to the ion's own sites, and periodic percolation.
- It gives the right path dimension for layered (2D), olivine (1D) and spinel (3D) Li, Na and Mg compounds.
- Confirm finalists with softBV.

**Missing optional libraries:** smact, e3nn, hydra and wandb are optional. Without smact, charge balance falls back to pymatgen oxidation-state guesses. Configs are plain OmegaConf, so they also work with Hydra.

**Smoke mode:** `--smoke` uses a toy Morse potential instead of a real MLIP and loosens the tier-1 checks. It proves the code is wired together, nothing more.

## Tests

```bash
pytest            # about 1 min, fixtures only, no network
```

The tests cover:

- voltage and capacity formulas
- cleaning filters
- schema and weights
- deduplication, split and ranking
- voltage mining, including the `InsertionElectrode` agreement
- symmetry round trip
- model loss, backward pass and guided sampling
- delithiation and path dimensionality
- stage selection, caching hashes and dry run

To regenerate the fixtures: `python tests/fixtures/build_fixtures.py`.

## Layout

```
run_pipeline.py   generate.py   cathode_gen.py   configs/{default,smoke}.yaml + data/ model/ train/ infer/ eval/
src/pipeline/  stages.py (registry + caching), orchestrator.py
src/data/      ingest, energy_check, clean, merge, voltage_mining, label, split, counts, schema, io
src/model/     symmcd/ (symmetry, vocab, features, dataset, geometry, diffusion, denoiser, model, io), conditioning.py, cfg.py
src/train/     common.py, regime_a.py, regime_b.py
src/infer/     generate.py, screen.py, mlip.py, hull.py, delith.py, softbv.py, rank.py
src/eval/      metrics.py, baselines.py, evaluate.py
tests/         fixtures/ + test_*.py
```
