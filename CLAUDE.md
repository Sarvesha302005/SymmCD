# Project Context: Ion- and Voltage-Conditioned Cathode Generator

> Read this file before writing any code. It is the single source of truth for the project.
> If code and this file disagree, ask before changing either.

## 0. Implementation rules for the coding agent (MUST follow)

**Job:** write the **complete, runnable code** for the whole pipeline. **Do not execute** the heavy parts.

### Do NOT
- **Do not download any dataset.** Do not call `load_dataset(...)`, `hf_hub_download`, `wget`, `curl` or any network fetch while you work. Write the download code, but do not run it.
- **Do not train any model.** Do not launch Regime A or Regime B training, MLIP relaxations, or large-scale sampling.
- Do not create or commit large files (datasets, checkpoints, parquet outputs).
- Do not install GPU-specific builds or change the system environment beyond `requirements.txt` / `pyproject.toml`.

### DO
- Implement **every stage** in §4, end to end, so that **one command runs everything**, from download to trained model to evaluation:
  ```bash
  python run_pipeline.py --config configs/default.yaml
  ```
- Keep every stage as a function with clear inputs and outputs (file paths). `run_pipeline.py` only orchestrates.
- Make every stage **idempotent and resumable**: skip a stage when its output exists and its config hash matches; `--force <stage>` reruns it.
- Support stage selection: `--from <stage> --to <stage>`, `--only <stage>`.
- Provide `--dry-run`: print the stage plan, resolved paths and config without executing anything.
- Provide `--smoke`: run the whole pipeline on tiny **in-repo synthetic fixtures** (`tests/fixtures/`, ≤ 50 hand-written structures, no network), with 1–2 training steps on CPU. This is the **only** execution you may run, to prove the code wires together.
- Make every threshold, path, hyperparameter and dataset name live in `configs/` (Hydra/OmegaConf). No magic numbers in code.
- Log every stage (counts in/out, filters applied, timing) to `reports/` and to the console. Use W&B optional, off by default.
- Write unit tests for the pure-logic parts (voltage formula, filters, schema, weights, dedup, split, ranking) using fixtures only.
- Expose the final user-facing API: `cathode_gen.generate(ion, voltage, capacity, n, top_k) -> list[CIF]`, and a CLI: `python generate.py --ion Li --voltage 3.6 --capacity 150`.
- Write a `README.md` with setup, the one-command run, the stage list, expected outputs and hardware notes.

### Stage names (used by `--from/--to/--only`)
`download → energy_check → clean → merge → voltage_mining → label → split → counts → train_a → train_b → evaluate`
(`infer` is separate: used by `generate.py` and by `evaluate`)

### Definition of done
- `python run_pipeline.py --dry-run` prints all 11 stages.
- `python run_pipeline.py --smoke` completes end to end on fixtures, on CPU, in a few minutes.
- `pytest` passes.
- Nothing was downloaded and no real training was run.

## 1. Goal

Build a generative model that takes a **working ion**, a **target voltage** and a **target capacity**, and returns the **top-5 novel, stable cathode structures as CIF files**.

```python
generate(ion="Li", voltage=3.6, capacity=150, n=1000, top_k=5) -> list[CIF]
```

- Primary target: **Li**. Other ions (Na, Mg, K, Ca, ...) must be accepted, but their accuracy is lower.
- The model is trained **from scratch** (random init). Do not use pretrained generative checkpoints.
- Backbone: **SymmCD** (symmetry-aware crystal diffusion). FlowMM is an ablation only.

## 2. Data sources (only these two datasets)

### 2.1 LeMat (DFT)
- `LeMaterial/LeMat-Bulk`, config `compatible_pbe` (~5.3M rows). Provides structures + DFT total energies.
  - Key fields: `immutable_id`, `lattice_vectors` (Å), `cartesian_site_positions` (Å), `species_at_sites`, `elements`, `nsites`, `chemical_formula_reduced`, `energy`, `functional`, `cross_compatibility`, `entalpic_fingerprint`, `dimension_types`, `nperiodic_dimensions`.
- `LeMaterial/LeMat-Bulk-DFT-Hull-All` (~5.34M rows). Provides hull values. **No structures**, so join it to LeMat-Bulk on `immutable_id`.
  - Fields: `immutable_id`, `nsites`, `species_at_sites`, `dft_hull`, `true_energy`, plus `{mace_mp, mace_omat, orb_conserv_inf, orb_direct_20, uma}_hull` and `_energy`.
  - README is empty. **Units are assumed** (hull eV/atom, energy eV/cell). Verify on known stable compounds.
- Use LeMat-BulkUnique (or `entalpic_fingerprint`) to drop duplicates.

### 2.2 Energy-GNoME cathodes
- 20,454 entries, 9 working ions. Every electrochemical value is an **E(3)NN ML prediction** (not DFT). Formation energy comes from GNoME.
- Columns and how to use them:

| Column | Use |
|---|---|
| Material Id, Composition, Formula | keys / dedup |
| Working Ion | model input |
| Average Voltage (V) (+ ± col) | model input, low weight |
| Gravimetric capacity (mAh/g) | model input |
| Stability discharge (eV/atom) (+ ±) | hidden condition, fixed ≤ 0.03 at sampling |
| Max Volume expansion (+ ±) | hidden condition, fixed < 5% at sampling (**check ratio vs %**) |
| Stability charge (eV/atom) (+ ±) | training filter ≤ 0.1 |
| AI-experts confidence (+ ±) | drop bottom 25%; scale loss weight by confidence |
| Cathode Type | keep intercalation types only |
| Formation Energy | energy-consistency check only (never a stability test) |
| Crystal System | evaluation stratification only |
| Volumetric capacity, Volumetric/Gravimetric energy | drop (derived) |
| Ranking | drop (leaks other columns) |

Unlisted columns 07/09/11/13/15 are probably ± committee spreads. Inspect the headers before using them.

## 3. Master table: `data/processed/master.parquet`

Pipeline order: **clean → merge → label → split → train**. One row per unique structure. Estimated size **≈ 0.6–1M rows**, of which **~25k are cathode rows**.

| column | LeMat rows | Energy-GNoME rows |
|---|---|---|
| `structure` (CIF / pymatgen JSON) | LeMat-Bulk | Energy-GNoME CIF |
| `working_ion` | from mined pair | Working Ion |
| `voltage` (V vs ion metal) | mined from `true_energy` | Average Voltage |
| `capacity` (mAh/g) | from formula | Gravimetric capacity |
| `e_hull` (eV/atom) | `dft_hull` | Stability discharge |
| `e_hull_charged` | `dft_hull` of delithiated end | Stability charge |
| `delta_vol` | from end-state volumes | Max Volume expansion |
| `source` | `lemat_dft` | `egnome_ml` |
| `weight` | high (1.0) | low, × confidence, ↓ by ± spread |
| `is_cathode` | true only for mined pairs | true |
| `split` | train / val / heldout | train / val / heldout |

- **Overlaps** (same structure in both): keep one row with LeMat DFT values. Log the Energy-GNoME values for error analysis.
- Stage filters: Regime A = all rows with `nsites ≤ 20`. Regime B = `is_cathode == True`. Eval = `split == "heldout"`.

## 4. Pipeline steps

| # | Step | Output | Done when |
|---|---|---|---|
| 1 | Ingest LeMat-Bulk, Hull-All, Energy-GNoME | `data/raw/` | row counts logged |
| 2 | Energy check | `reports/energy_check.md` | confirmed PBE+U + MP2020; `dft_hull` vs Stability discharge compared on overlaps (merge if mean gap < 0.03 eV/atom, else add a source token) |
| 3 | Clean + standardize | `data/interim/clean.parquet` | sites ≥ 0.5 Å apart, 3D only, no noble gases or f-block, hull outliers removed, spglib (symprec 0.1) → primitive Niggli |
| 4 | Merge + dedup | `data/interim/merged.parquet` | no cross-source duplicates (StructureMatcher / fingerprint) |
| 5 | Voltage mining (LeMat) | `data/interim/pairs.parquet` | protocol in §5 |
| 6 | Label + weights | `data/processed/master.parquet` | schema in §3 |
| 7 | Split by chemical system | `split` column | ~10% of systems held out, none shared across splits |
| 8 | Counts report | `reports/counts.md` | rows per ion, DFT vs ML, voltage range per ion |
| 9 | Regime A pretrain | `ckpt/symmcd_A.pt` | > 98% validity, 15–20% S.U.N. |
| 10 | Regime B fine-tune | `ckpt/symmcd_B.pt` | voltage MAE better than unconditional + ranking |
| 11 | Inference + screening | `outputs/<request_id>/` | §7 checklist |
| 12 | Evaluation | `reports/eval.md` | §8 metrics |

## 5. Voltage mining protocol (standard: Voltage Mining, Li/Chen/Ceder/Persson)

- Remove the working ion, then group hosts with `pymatgen` StructureMatcher (`ltol=0.2`, `stol=0.3`).
- Build pairs with `pymatgen.apps.battery.insertion_battery.InsertionElectrode`.
- Average voltage: `V = -[E(Ion_x Host) - E(Host) - x·E(Ion_metal)] / x`.
- Both ends must use the **same +U setting**. Take the ion-metal reference (bcc Li, etc.) from the same LeMat subset.
- Reject pairs with volume change > 20%. Tag cross-source pairs and give them lower weight.
- Sanity checks: LiFePO₄ ≈ 3.4–3.5 V, LiCoO₂ ≈ 3.9–4.0 V, LiMn₂O₄ ≈ 4.0–4.1 V (GGA+U). Oxide pairs above 6 V or below 1 V should be inspected.
- Expected accuracy: ~±0.1 V vs DFT reference, ±0.3–0.5 V vs experiment.

## 6. Model (SymmCD)

- Representation: space group + Wyckoff sites + asymmetric unit (species, fractional coords) + lattice constrained by crystal system. Symmetry ops expand to the full cell.
- Denoiser: equivariant GNN on periodic radius graph.
- Conditioning via FiLM in every layer:
  - `ion` → learned embedding
  - `voltage`, `capacity` → Gaussian/Fourier embedding
  - hidden: `e_hull` (≈0 at sampling), `delta_vol` (small at sampling)
- Classifier-free guidance: 15% condition dropout during training. Guidance strength w ≈ 2–3, tuned on val.
- Loss: sum of space-group, Wyckoff, species, coordinate and lattice terms, × row `weight`.
- Training: cosine LR with warmup, grad clipping, EMA weights. Regime A uses `nsites ≤ 20`; Regime B uses cathode rows.

## 7. Inference and acceptance (every returned CIF must pass all checks)

1. Sample ~1,000 for the requested (ion, voltage, capacity).
2. Tier 1: no sites < 0.5 Å, SMACT charge balance, ion present.
3. Unique: dedup among samples. Novel: no match in LeMat or Energy-GNoME.
4. Relax with **one MLIP**. Pick it by lowest error vs `dft_hull` using the MLIP hull columns in Hull-All.
5. Discharged E_hull ≤ 0.03 eV/atom (MLIP energy + LeMat corrections on LeMat hull).
6. Remove the redox-accessible ion (≥ 3 Ewald orderings) and relax: charged E_hull ≤ 0.1, achieved voltage, ΔV.
7. Usable: capacity ≥ request, ΔV < 5%, 2D/3D softBV path.
8. Rank by |V_achieved − V_target|, then by E_hull. Return top-5 CIFs + a report row (E_hull, V, Q, ΔV, path dim).

Stability always means **E_hull**, never formation energy.

## 8. Evaluation (held-out chemical systems)

- Voltage MAE and ±0.2 V hit rate, per ion and per 0.5 V bin
- Validity (> 98%), S.U.N. rate, fraction passing all checks
- **Key baseline:** unconditional SymmCD + the same ranking. Conditioning must beat it.
- Report Li results as the main result.

## 9. Repo layout

```
cathode-gen/
├── CLAUDE.md                 # this file (Claude Code reads it automatically)
├── README.md
├── run_pipeline.py           # ONE entry point: download → … → evaluate
├── generate.py               # CLI for inference on a trained checkpoint
├── requirements.txt
├── configs/                  # default.yaml + data/, model/, train/, infer/, smoke.yaml
├── data/{raw,interim,processed}/
├── src/
│   ├── data/   ingest.py, energy_check.py, clean.py, merge.py, voltage_mining.py, label.py, split.py
│   ├── model/  symmcd/, conditioning.py (FiLM, embeddings), cfg.py
│   ├── train/  regime_a.py, regime_b.py
│   ├── infer/  generate.py, screen.py (tier1, mlip, delith, softbv), rank.py
│   └── eval/   metrics.py, baselines.py
├── src/pipeline/ stages.py (registry + caching), orchestrator.py
├── reports/
├── ckpt/
└── tests/  fixtures/ (synthetic structures + mini Energy-GNoME CSV), test_*.py
```

`data/`, `ckpt/`, `outputs/` and large `reports/` artifacts go in `.gitignore`.

## 10. Conventions

- Libraries: pymatgen, spglib, smact, ase, PyTorch, PyTorch Geometric, e3nn, Hydra, W&B.
- Units: eV/atom (hull), eV (energy), V vs the ion's own metal, mAh/g, Å.
- Every row carries `source`. Never mix `lemat_dft` and `egnome_ml` values without the tag.
- Seed everything. Log all filter counts to `reports/`.
- Write the counts report (step 8) before any training.

## 11. Open checks (resolve before building labels)

- [ ] Confirm LeMat Hull-All functional, corrections and units
- [ ] Confirm LeMat `energy` vs `true_energy`, and whether a corrected-energy field exists
- [ ] Energy-GNoME: volume expansion as ratio or %; meaning of columns 07/09/11/13/15; values of Cathode Type
- [ ] Measure the gap between `dft_hull` and Stability discharge on overlapping structures

## 12. Out of scope for now

Regime C active learning, ALIGNN surrogate, MP data, NEB/MD/phonons, DFT+U (only later, on the top 3–5 Li finalists).
