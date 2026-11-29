# Pipeline execution sequence

This document lists, stage by stage, which files run when the pipeline executes, in the order they run, with each stage's inputs, outputs, cached config sections and dependencies.

A full run is started with:

```bash
python run_pipeline.py --config configs/default.yaml
```

Stage order (from `src/pipeline/stages.py`):

```
download → energy_check → clean → merge → voltage_mining → label → split → counts → train_a → train_b → evaluate
```

Inference (`generate.py`) is not a stage. It runs separately after training, and `evaluate` uses the same inference code internally.

---

## Contents

- [0. Start-up (every run)](#0-start-up-every-run)
- [Stage 1 — download](#stage-1--download)
- [Stage 2 — energy_check](#stage-2--energy_check)
- [Stage 3 — clean](#stage-3--clean)
- [Stage 4 — merge](#stage-4--merge)
- [Stage 5 — voltage_mining](#stage-5--voltage_mining)
- [Stage 6 — label](#stage-6--label)
- [Stage 7 — split](#stage-7--split)
- [Stage 8 — counts](#stage-8--counts)
- [Stage 9 — train_a](#stage-9--train_a)
- [Stage 10 — train_b](#stage-10--train_b)
- [Stage 11 — evaluate](#stage-11--evaluate)
- [After the pipeline — generating cathodes](#after-the-pipeline--generating-cathodes)
- [Summary table](#summary-table)
- [Caching and stage selection](#caching-and-stage-selection)

---

## 0. Start-up (every run)

Runs before any stage, including for `--dry-run`.

| Order | File | What it does |
|---|---|---|
| 1 | `run_pipeline.py` | Parses `--config`, `--smoke`, `--dry-run`, `--from`, `--to`, `--only`, `--force` and `key=value` overrides |
| 2 | `src/utils/config.py` | `load_config()`: loads `configs/default.yaml` (or `configs/smoke.yaml` with `--smoke`), merges its `includes:` files, applies command-line overrides, resolves `${...}` references |
| 2a | `configs/default.yaml` | Top-level settings: seed, paths, W&B |
| 2b | `configs/data/default.yaml` | Data-stage settings |
| 2c | `configs/model/symmcd.yaml` | Model architecture |
| 2d | `configs/train/default.yaml` | Training settings |
| 2e | `configs/infer/default.yaml` | Screening and generation settings |
| 2f | `configs/eval/default.yaml` | Evaluation settings |
| 3 | `src/pipeline/orchestrator.py` | `select_stages()` turns `--from/--to/--only` into a stage list; `run()` executes the plan |
| 4 | `src/pipeline/stages.py` | The 11 stage definitions; each stage's hash is computed from its config sections plus the hashes of the stages it depends on |
| 5 | `src/utils/paths.py` | Resolves `data/raw`, `data/interim`, `data/processed`, `reports`, `ckpt`, `outputs`, `.stage_cache` under `paths.root` and creates them |
| 6 | `src/utils/logging.py` | Console logging plus `reports/pipeline.log`; a `StageReport` per stage |
| 7 | `src/utils/chem.py` | `seed_everything()` seeds Python, NumPy and PyTorch |

For each stage in the plan, the orchestrator then:

1. checks `.stage_cache/<stage>.json`; if the outputs exist and the hash matches, it logs "skipped" and moves on;
2. otherwise imports the stage's module and calls `run(cfg, paths, rep)`;
3. saves `reports/stage_<stage>.json` (counts, filters, timings);
4. stores the new hash in `.stage_cache/<stage>.json`.

`--dry-run` stops after printing the plan, resolved paths and config. No stage file runs.

Every stage's hash includes `seed` and `data.source_mode`, in addition to the sections listed under each stage below.

---

## Stage 1 — download

**Purpose:** fetch the three raw datasets.

| | |
|---|---|
| Entry point | `src/data/ingest.py` → `run()` |
| Depends on | – |
| Reads | Hugging Face Hub (`LeMaterial/LeMat-Bulk` config `compatible_pbe`, `LeMaterial/LeMat-Bulk-DFT-Hull-All`); Energy-GNoME archive or `data.egnome.local_dir`. With `--smoke`: `tests/fixtures/` |
| Writes | `data/raw/lemat_bulk/part-*.parquet`, `data/raw/lemat_hull/part-*.parquet`, `data/raw/egnome/`, `reports/ingest.md` |
| Hashed config | `data.lemat`, `data.egnome`, `data.download` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `ingest.py` `_download_hf()` | `datasets.load_dataset()` for LeMat-Bulk; keeps the configured columns; writes parquet shards |
| 2 | `ingest.py` `_download_hf()` | Same for LeMat-Bulk-DFT-Hull-All |
| 3 | `ingest.py` `_download_egnome()` | Copies `local_dir`, or downloads and unzips `archive_url` |
| | (`--smoke` instead) `ingest.py` `_ingest_fixtures()` | Converts `tests/fixtures/lemat_bulk.jsonl`, `lemat_hull.csv` and copies `tests/fixtures/egnome/` |
| 4 | `src/data/io.py` `count_rows()` | Counts rows per table |
| 5 | `ingest.py` `load_egnome_table()` | Reads the Energy-GNoME CSV, renames headers to snake_case, keeps only mapped columns, locates each CIF |
| 6 | `ingest.py` | Writes `reports/ingest.md` (rows per table, rows per working ion, CIFs found) |

---

## Stage 2 — energy_check

**Purpose:** resolve the open checks of CLAUDE.md §11 and record decisions used later.

| | |
|---|---|
| Entry point | `src/data/energy_check.py` → `run()` |
| Depends on | `download` |
| Reads | `data/raw/lemat_bulk/`, `data/raw/lemat_hull/`, `data/raw/egnome/` |
| Writes | `reports/energy_check.json`, `reports/energy_check.md`, `reports/energy_check_overlaps.csv` |
| Hashed config | `data.energy_check`, `data.egnome.columns`, `data.lemat.mlip_hull_columns` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/data/lemat.py` `load_hull_table()` | Loads hull values indexed by `immutable_id` |
| 2 | `src/data/lemat.py` `scan_bulk()` | Reads scalar LeMat-Bulk columns (formula, functional, energy, nsites) and joins them to the hull table |
| 3 | `energy_check.py` | Functional and compatibility counts; hull distribution; `energy` vs `true_energy` per atom; units plausibility |
| 4 | `lemat.py` `normalize_formula()` | Normalizes formulas, then reports minimum hull for known stable compounds |
| 5 | `energy_check.py` `mlip_hull_errors()`, `pick_mlip()` | MAE of each MLIP hull column vs `dft_hull`; picks the lowest |
| 6 | `src/data/ingest.py` `load_egnome_table()` | Loads Energy-GNoME |
| 7 | `energy_check.py` `_overlap_gaps()` | StructureMatcher on same-formula LeMat / Energy-GNoME pairs (structures via `lemat.py` `raw_to_structure()`); computes `dft_hull − Stability discharge` |
| 8 | `energy_check.py` `_write_md()` | Writes the decisions: `mlip_choice`, `use_source_token`, `energy_field` |

Downstream users of `energy_check.json`: `label` (source token), `infer/mlip.py` (MLIP choice when `infer.mlip.name: auto`).

---

## Stage 3 — clean

**Purpose:** filter bad structures and standardize every structure to a primitive Niggli cell.

| | |
|---|---|
| Entry point | `src/data/clean.py` → `run()` |
| Depends on | `download` |
| Reads | `data/raw/lemat_bulk/`, `data/raw/lemat_hull/`, `data/raw/egnome/` |
| Writes | `data/interim/clean.parquet` |
| Hashed config | `data.clean`, `data.egnome` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/data/lemat.py` `load_hull_table()` | Hull values by `immutable_id` |
| 2 | `src/data/io.py` `iter_batches()` | Streams LeMat-Bulk in batches |
| 3 | `clean.py` `run()` | Attaches hull values to each record (join on `immutable_id`) |
| 4 | `clean.py` `_clean_chunk()` → `clean_lemat_record()` (in a process pool) | Per record: functional filter, 3D only, hull present and within range |
| 4a | `lemat.py` `raw_to_structure()` | Builds the pymatgen structure |
| 4b | `clean.py` `check_structure()` + `src/utils/chem.py` | No noble gases or f-block elements, site count limit, sites ≥ 0.5 Å apart |
| 4c | `clean.py` `standardize()` | spglib (symprec 0.1) → primitive standard cell → Niggli reduction; records space group |
| 4d | `clean.py` `_base_record()` + `chem.py` | Formula, elements, chemical system, volume per atom, +U setting, structure arrays |
| 5 | `src/data/io.py` `ShardWriter` | Writes kept rows using `src/data/schema.py` `CLEAN_SCHEMA` |
| 6 | `ingest.py` `load_egnome_table()` | Loads Energy-GNoME |
| 7 | `clean.py` `filter_egnome_table()` | Insertion types only, stability charge ≤ 0.1, bottom 25% of confidence dropped |
| 8 | `clean.py` `_clean_eg_chunk()` → `clean_egnome_record()` | Parses each CIF; same structural checks and standardization; stores Energy-GNoME labels as `eg_*` columns |
| 9 | `ShardWriter.close()` | Finalizes `clean.parquet` (atomic rename) |

Every rejection reason is counted in `reports/stage_clean.json`.

---

## Stage 4 — merge

**Purpose:** remove duplicates within and across the two sources.

| | |
|---|---|
| Entry point | `src/data/merge.py` → `run()` |
| Depends on | `clean`, `energy_check` |
| Reads | `data/interim/clean.parquet` |
| Writes | `data/interim/merged.parquet`, `reports/overlaps.csv` |
| Hashed config | `data.merge` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/data/io.py` `read_table()` | Loads `clean.parquet` |
| 2 | `merge.py` (optional) | Restricts LeMat rows to a LeMat-BulkUnique id list if `data.merge.unique_ids_path` is set |
| 3 | `merge.py` `dedup_fingerprint()` | One LeMat row per `entalpic_fingerprint`, lowest hull kept |
| 4 | `merge.py` | One Energy-GNoME row per (material id, working ion) |
| 5 | `merge.py` `_match_group()` (in a process pool) + `src/utils/chem.py` `structure_from_arrays()` | StructureMatcher between Energy-GNoME and LeMat rows with the same formula |
| 6 | `merge.py` | For each overlap: keep the LeMat row, copy Energy-GNoME values into its `eg_*` columns, drop the Energy-GNoME row, log to `overlaps.csv` |
| 7 | `merge.py` `assemble()` + `io.py` `write_table()` | Rebuilds the Arrow table with `schema.py` `CLEAN_SCHEMA` and writes `merged.parquet` |

---

## Stage 5 — voltage_mining

**Purpose:** compute DFT voltages from LeMat by pairing lithiated and delithiated structures.

| | |
|---|---|
| Entry point | `src/data/voltage_mining.py` → `run()` |
| Depends on | `merge` |
| Reads | `data/interim/merged.parquet` |
| Writes | `data/interim/pairs.parquet`, `reports/voltage_mining.md` |
| Hashed config | `data.mining`, `data.ions` |

Execution order (repeated for each working ion in `data.ions`):

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/data/io.py` `read_table()` | Loads LeMat rows of `merged.parquet` with an energy value |
| 2 | `voltage_mining.py` `ion_metal_reference()` | Lowest-energy elemental phase of the ion (e.g. bcc Li) from the same data |
| 3 | `voltage_mining.py` `framework_info()` | For every row: host framework (formula without the ion), ions per formula unit, atoms and mass per formula unit |
| 4 | `voltage_mining.py` | Groups rows by framework; applies hull limits |
| 5 | `voltage_mining.py` `_pair_group()` (in a process pool) + `_strip_ion()` | Removes the ion and matches hosts with StructureMatcher (ltol 0.2, stol 0.3); same +U setting required |
| 6 | `voltage_mining.py` `build_pair()` + `src/utils/chem.py` | Voltage formula, capacity, volume change; rejects ΔV > 20%; tags cross-database pairs; flags extreme oxide voltages |
| 6a | `voltage_mining.py` `insertion_electrode_voltage()` | Cross-checks the voltage with pymatgen `InsertionElectrode` |
| 7 | `voltage_mining.py` `select_best()` | One pair per discharged structure |
| 8 | `io.py` `write_table()` + `schema.py` `PAIRS_SCHEMA` | Writes `pairs.parquet` |
| 9 | `voltage_mining.py` `_sanity_report()` | LiFePO₄ / LiCoO₂ / LiMn₂O₄ sanity table and per-ion summary → `voltage_mining.md` |

---

## Stage 6 — label

**Purpose:** build the master table with cathode labels and per-row weights.

| | |
|---|---|
| Entry point | `src/data/label.py` → `run()` |
| Depends on | `voltage_mining` |
| Reads | `data/interim/merged.parquet`, `data/interim/pairs.parquet`, `reports/energy_check.json` |
| Writes | `data/processed/master.parquet` (with `split = "unassigned"`) |
| Hashed config | `data.label`, `data.ions`, `data.egnome.volume_expansion_unit` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/data/io.py` `read_table()`, `read_columns()` | Loads merged rows and pairs |
| 2 | `label.py` | Reads `use_source_token` from `energy_check.json` |
| 3 | `label.py` `build_master()` | Mined LeMat pairs → working ion, voltage, capacity, charged hull, ΔV, `label_source = lemat_dft` |
| 3a | `label.py` `lemat_cathode_weight()` | Weight 1.0, or 0.5 for cross-database pairs |
| 3b | `label.py` `build_master()` | Energy-GNoME rows (and LeMat overlap rows without a mined pair) → Energy-GNoME labels, `label_source = egnome_ml` |
| 3c | `label.py` `egnome_weight()` | Weight ≈ 0.3 × confidence, reduced by the voltage ± spread |
| 3d | `src/utils/chem.py` `framework_chemsys()`, `src/model/symmcd/symmetry.py` `crystal_system()` | Split key and crystal system per row |
| 4 | `src/data/schema.py` `validate_master_columns()` | Stops if any §3 column is missing |
| 5 | `io.py` `write_table()` | Writes `master.parquet` |

---

## Stage 7 — split

**Purpose:** assign train / val / heldout by chemical system, with no system in more than one split.

| | |
|---|---|
| Entry point | `src/data/split.py` → `run()` |
| Depends on | `label` |
| Reads | `data/processed/master.parquet` |
| Writes | `data/processed/master.parquet` (rewritten with `split` filled), `reports/split.json` |
| Hashed config | `data.split` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/data/io.py` `read_table()` | Loads `master.parquet` |
| 2 | `split.py` `assign_splits()` + `_unit_hash()` | Seeded hash of each row's `framework_chemsys` → heldout (10%), val (5%), train |
| 3 | `io.py` `write_table()` | Rewrites `master.parquet` with the `split` column |
| 4 | `split.py` | Counts per split and per ion → `split.json`; stops with an error if any system appears in two splits |

Note: `label` and `split` both write `master.parquet`. Forcing `label` alone leaves the split unassigned while `split` stays cached; force both together.

---

## Stage 8 — counts

**Purpose:** summary report of the master table, written before any training.

| | |
|---|---|
| Entry point | `src/data/counts.py` → `run()` |
| Depends on | `split` |
| Reads | `data/processed/master.parquet` |
| Writes | `reports/counts.md` |
| Hashed config | `data.counts`, `train.a.max_nsites` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/data/io.py` `read_columns()` | Loads scalar columns of `master.parquet` |
| 2 | `counts.py` `summarize()` | Rows by source and split; Regime A and B row counts; per ion: rows, DFT vs ML, voltage range, median capacity, split counts |
| 3 | `counts.py` `run()` | Voltage histogram per ion; writes `counts.md` |

---

## Stage 9 — train_a

**Purpose:** featurize all structures and pretrain the generator from random weights.

| | |
|---|---|
| Entry point | `src/train/regime_a.py` → `run()` |
| Depends on | `counts` |
| Reads | `data/processed/master.parquet` |
| Writes | `data/processed/symm_features.pkl`, `ckpt/symmcd_A.pt` |
| Hashed config | `model`, `train.common`, `train.a`, `data.featurize` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/train/common.py` `seed_np()` | Seeds NumPy and PyTorch |
| 2 | `src/model/symmcd/features.py` `build_features()` | Loads master rows with ≤ 60 sites |
| 2a | `features.py` `_featurize_chunk()` (in a process pool) → `src/model/symmcd/symmetry.py` `featurize()` | spglib conventional cell → space group, lattice, asymmetric-unit sites with canonical Wyckoff keys |
| 2b | `src/model/symmcd/vocab.py` `WyckoffVocab.add()` | Assigns a token to each Wyckoff key (with its projection) |
| 2c | `features.py` | Attaches row metadata; pickles records + vocabulary to `symm_features.pkl` |
| 3 | `common.py` `split_records()` | Train and val rows with nsites ≤ 20 (held-out never used) |
| 4 | `src/model/symmcd/dataset.py` `lattice_stats()` | Lattice mean and std from training rows |
| 5 | `src/model/symmcd/io.py` `build_model()` | Creates `SymmCD` with random weights |
| 5a | `src/model/symmcd/model.py` `SymmCD` | Assembles the model |
| 5b | `src/model/conditioning.py` | Condition encoder, time embedding, FiLM |
| 5c | `src/model/symmcd/denoiser.py` | Graph network |
| 5d | `src/model/symmcd/diffusion.py` | Coordinate and lattice noise schedules |
| 5e | `src/model/symmcd/geometry.py` | Lattice constraint tables |
| 5f | `src/model/symmcd/symmetry.py` `all_ops_tensor()` | Symmetry-operation tables for all 230 space groups |
| 6 | `common.py` `train_loop()` | Training loop (conditions: `e_hull` and optional `source` only) |
| 6a | `common.py` `make_loader()` → `dataset.py` `CrystalDataset`, `collate()` | Padded batches |
| 6b | each step: `model.py` `SymmCD.loss()` → `cfg.py` `drop_conditions()` → `denoiser.py` | Noise, condition dropout, prediction, weighted loss |
| 6c | each step: `common.py` | Backward, gradient clip, AdamW, learning-rate schedule, `EMA.update()` |
| 6d | periodically: `common.py` `evaluate_loss()`; `io.py` `save_checkpoint()` | Validation loss; checkpoint → `ckpt/symmcd_A.pt` |
| 6e | at the end: `common.py` `structural_validity()` → `model.py` `SymmCD.sample()` → `io.py` `decode()` → `symmetry.py` `to_structure()` → `src/utils/chem.py` | Unconditional samples with EMA weights; fraction decodable, structurally valid, charge balanced |

---

## Stage 10 — train_b

**Purpose:** fine-tune on cathodes with ion, voltage and capacity conditioning.

| | |
|---|---|
| Entry point | `src/train/regime_b.py` → `run()` |
| Depends on | `train_a` |
| Reads | `data/processed/symm_features.pkl`, `ckpt/symmcd_A.pt` |
| Writes | `ckpt/symmcd_B.pt` |
| Hashed config | `model`, `train.common`, `train.b` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/train/common.py` `seed_np()` | Seeds with `seed + 1` |
| 2 | `src/model/symmcd/features.py` `load_features()` | Same records and vocabulary as Regime A |
| 3 | `common.py` `split_records()` | Cathode train and val rows with nsites ≤ 60 |
| 4 | `src/model/symmcd/io.py` `load_checkpoint()` | Rebuilds the model from checkpoint A's config, vocabulary and lattice statistics; loads A's EMA weights |
| 5 | `common.py` `train_loop()` | Same loop as stage 9, now with all six conditions; checkpoint → `ckpt/symmcd_B.pt`; final validity check |

---

## Stage 11 — evaluate

**Purpose:** measure the Regime A gate and compare conditioned generation with the unconditional baseline on held-out chemical systems.

| | |
|---|---|
| Entry point | `src/eval/evaluate.py` → `run()` |
| Depends on | `train_b` |
| Reads | `ckpt/symmcd_A.pt`, `ckpt/symmcd_B.pt`, `data/processed/master.parquet`, `reports/energy_check.json` |
| Writes | `reports/eval.md`, `reports/eval.json`, `reports/eval_requests.csv` |
| Hashed config | `eval`, `infer` |

Execution order:

| Order | File / function | What it does |
|---|---|---|
| 1 | `src/infer/mlip.py` `resolve_mlip_name()` | MLIP from `energy_check.json` (or config) |
| 2 | `src/infer/screen.py` `Screener` | Built once |
| 2a | `screen.py` `NoveltyIndex` | Formulas from `master.parquet` for novelty checks |
| 2b | `src/infer/hull.py` `HullReference` | LeMat energies by chemical system for hull placement |
| 3 | `evaluate.py` `regime_a_gate()` | Regime A gate |
| 3a | `src/infer/generate.py` `load_generator(ckpt A)` → `src/model/symmcd/io.py` `load_checkpoint()` | Loads model A |
| 3b | `generate.py` `sample_structures()` → `model.py` `SymmCD.sample()` → `io.py` `decode()` | Unconditional samples |
| 3c | `screen.py` `Screener.screen()` | Tier 1, unique, novel (+ MLIP stability if `eval.gate_with_mlip`) → validity and S.U.N. rates |
| 4 | `src/data/io.py` `read_columns()` → `evaluate.py` `select_requests()` | Held-out cathode rows become requests (ion, voltage, capacity), up to `eval.max_requests_per_ion` per ion |
| 5 | `generate.py` `load_generator(ckpt B)`; `src/eval/baselines.py` `baseline_generator()` | Conditioned model and unconditional baseline (B with guidance 0, or model A) |
| 6 | for each request, for each of {conditional, baseline}: `generate.py` `run_request()` | |
| 6a | `generate.py` `sample_structures()` → `condition_tensors()` → `model.py` `SymmCD.sample()` → `io.py` `decode()` → `symmetry.py` `to_structure()` | Generate candidates |
| 6b | `screen.py` `tier1()` + `src/utils/chem.py` | Sites ≥ 0.5 Å apart, charge balance, ion present |
| 6c | `screen.py` `unique_mask()`, `NoveltyIndex.is_novel()` | Unique among samples, not in the reference data |
| 6d | `src/infer/mlip.py` `get_calculator()`, `relax()` | Relax the discharged structure with the MLIP |
| 6e | `src/infer/hull.py` `e_above_hull()` | MP2020 correction, placement on the LeMat hull |
| 6f | `src/infer/rank.py` `acceptance_flags()` | Discharged stability flag |
| 6g | `src/infer/delith.py` `redox_accessible_count()`, `ewald_orderings()` → `mlip.py` `relax()` → `hull.py` | Charged state: remove redox-accessible ions, relax lowest-Ewald orderings, charged hull |
| 6h | `mlip.py` `ion_metal_energy_per_atom()` + `src/utils/chem.py` | Achieved voltage, capacity, ΔV |
| 6i | `src/infer/softbv.py` `path_dimension()` | Ion-path dimensionality |
| 6j | `rank.py` `acceptance_flags()`, `rank_candidates()` | Usable flag; rank by voltage match, then hull |
| 7 | `src/eval/metrics.py` `summarize_requests()`, `conditioning_beats_baseline()` | Voltage MAE and ±0.2 V hit rate per ion and per 0.5 V bin, validity, S.U.N., pass rate; conditional vs baseline verdict |
| 8 | `evaluate.py` `_write_md()` | Writes `eval.md`, `eval.json`, `eval_requests.csv` |

---

## After the pipeline — generating cathodes

Not a stage; run on demand once `ckpt/symmcd_B.pt` exists.

```bash
python generate.py --ion Li --voltage 3.6 --capacity 150
```

| Order | File / function | What it does |
|---|---|---|
| 1 | `generate.py` (or `cathode_gen.py` `generate()`) | Parses the request |
| 2 | `src/utils/config.py` `load_config()`, `src/utils/paths.py` | Config and paths |
| 3 | `src/infer/generate.py` `load_generator()` | Loads `ckpt/symmcd_B.pt` |
| 4 | `src/infer/generate.py` `run_request()` | Same chain as stage 11 step 6: sample → tier 1 → unique → novel → relax → hull → charged state → voltage / capacity / ΔV → ion path → rank |
| 5 | `src/infer/generate.py` `write_outputs()` | `outputs/<request_id>/rank1..5_<formula>.cif`, `report.csv`, `candidates.csv`, `request.json` |

---

## Summary table

| # | Stage | Entry file | Depends on | Main inputs | Main outputs |
|---|---|---|---|---|---|
| 1 | `download` | `src/data/ingest.py` | – | HF Hub, Energy-GNoME | `data/raw/` |
| 2 | `energy_check` | `src/data/energy_check.py` | download | `data/raw/` | `reports/energy_check.{md,json}` |
| 3 | `clean` | `src/data/clean.py` | download | `data/raw/` | `data/interim/clean.parquet` |
| 4 | `merge` | `src/data/merge.py` | clean, energy_check | `clean.parquet` | `data/interim/merged.parquet` |
| 5 | `voltage_mining` | `src/data/voltage_mining.py` | merge | `merged.parquet` | `data/interim/pairs.parquet` |
| 6 | `label` | `src/data/label.py` | voltage_mining | `merged`, `pairs`, `energy_check.json` | `data/processed/master.parquet` |
| 7 | `split` | `src/data/split.py` | label | `master.parquet` | `master.parquet` (+ split), `reports/split.json` |
| 8 | `counts` | `src/data/counts.py` | split | `master.parquet` | `reports/counts.md` |
| 9 | `train_a` | `src/train/regime_a.py` | counts | `master.parquet` | `symm_features.pkl`, `ckpt/symmcd_A.pt` |
| 10 | `train_b` | `src/train/regime_b.py` | train_a | `symm_features.pkl`, `symmcd_A.pt` | `ckpt/symmcd_B.pt` |
| 11 | `evaluate` | `src/eval/evaluate.py` | train_b | both checkpoints, `master.parquet` | `reports/eval.{md,json}` |

Every stage also writes `reports/stage_<name>.json` with its counts, filters and timings.

---

## Caching and stage selection

- **Skipping.** A stage is skipped when all its outputs exist and the hash stored in `.stage_cache/<stage>.json` equals the current hash. The hash covers the stage's config sections plus the hashes of the stages it depends on, so changing an early stage's config makes every later stage rerun.
- **Failure.** A stage that fails stores no hash, so the next run retries it.
- **Selecting stages.**
  - `--from S --to S` runs a contiguous range.
  - `--only S1 S2` runs the listed stages in pipeline order.
  - Stages outside the selection don't run, even if their config changed.
- **Forcing.** `--force S` reruns a stage even when cached. `--force all` reruns every selected stage.
- **Smoke run.** `--smoke` uses `configs/smoke.yaml`: in-repo fixtures instead of downloads, a tiny model, 2 training steps and a toy potential instead of a real MLIP, with outputs under `runs/smoke/`.
