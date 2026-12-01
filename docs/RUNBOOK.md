# Runbook: commands for every stage

Copy-paste commands for running the pipeline locally or on a cloud machine (Linux).
All commands run from the repository root.

```text
download → energy_check → clean → merge → voltage_mining → label → split → counts → train_a → train_b → evaluate
   (1)          (2)        (3)      (4)         (5)          (6)     (7)     (8)       (9)       (10)      (11)
```

Every stage skips itself when its outputs exist and its settings haven't changed, so rerunning
a command is safe. It picks up after the last finished stage.

## Training commands: `train.sh`

One subcommand per task. `GPU=80|40|12` picks batch-size presets, `CKPT=` picks the model for
tune/eval/generate, and `EXTRA=` adds overrides.

| Command | Does | Needs |
|---|---|---|
| `bash train.sh check` | GPU, packages, which data/checkpoint files exist, stage plan | — |
| `bash train.sh data` | stages 1–8 (download → counts) | network, many CPU cores |
| `bash train.sh a` | Regime A pretraining from scratch | `master.parquet` |
| `bash train.sh b` | Regime B fine-tune (early stop, best checkpoint) | `symmcd_A.pt`, features |
| `bash train.sh enrich` | Regime A on stable crystals → `symmcd_A_enriched.pt` | `symmcd_A.pt`, features |
| `bash train.sh b-enriched` | Regime B from the enriched Regime A | `symmcd_A_enriched.pt` |
| `bash train.sh tune` | guidance × temperature on validation requests | `symmcd_B.pt` |
| `bash train.sh eval-small` / `eval` | quick / full evaluation | `symmcd_A.pt`, `symmcd_B.pt` |
| `bash train.sh generate Li 3.6 150` | top-5 CIFs for one request | `symmcd_B.pt` |
| `bash train.sh all` | `a` → `b` → `eval-small` | `master.parquet` |

Examples:

```bash
GPU=12 bash train.sh b                                   # Regime B on a 12 GB card
GPU=12 bash train.sh enrich && GPU=12 bash train.sh b-enriched
CKPT=ckpt/symmcd_B_best.pt bash train.sh eval-small      # evaluate the best-validation model
EXTRA="train.b.ion_weights.Li=2.0" bash train.sh b       # upweight Li
SMOKE=1 bash train.sh b                                  # test the command on fixtures first
```

Interrupted training resumes when you rerun the same command. Previous checkpoints and reports are
copied to `archive/` before anything is replaced. Everything is logged to `reports/train_sh.log`.

## One file for everything: `run_all.sh`

```bash
bash run_all.sh                                    # setup → checks → data → MLIP → train A, B → evaluate → generate
ION=Na VOLTAGE=3.0 CAPACITY=120 bash run_all.sh    # different generation request
SMOKE=1 bash run_all.sh                            # same script on tiny fixtures (no download, CPU): tests the wiring
```

| Step | What it does |
|---|---|
| 0 setup | creates `.venv`, installs CUDA PyTorch (`TORCH_INDEX`, default `cu121`) and `requirements.txt` |
| 1 checks | `pytest` and `run_pipeline.py --smoke` (skip with `SKIP_CHECKS=1`) |
| 2 data | stages 1–8, `download` → `counts`, using all CPU cores (`WORKERS`) |
| 3 MLIP | reads the choice from `reports/energy_check.json` and installs that package (or set `MLIP=`) |
| 4 training | `train_a` → `train_b` |
| 5 evaluation | `evaluate` |
| 6 generation | `generate.py` for `ION` / `VOLTAGE` / `CAPACITY` (`N`, `TOP_K`) |

Other settings: `EXTRA="model.hidden=512 train.a.batch_size=32"` passes overrides to every step,
`SKIP_SETUP=1` uses the current environment, and `HF_HOME` moves the download cache. Everything is
logged to `reports/run_all.log`. Rerunning after a stop continues from the last finished stage.
The sections below run the same steps one at a time.

---

## 1. Set up a fresh machine

```bash
git clone https://github.com/Sarvesha302005/SymmCD.git
cd SymmCD
# optional: the baseline models used for the design comparison (not needed to run the pipeline)
git submodule update --init

python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install --upgrade pip

# PyTorch with CUDA first (pick the wheel matching the machine's CUDA; see pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Python 3.10 or newer is required.

**MLIP for screening (install one).** Install it after `energy_check` names one in
`reports/energy_check.md`, or install the default fallback now:

| `energy_check` picks | install |
|---|---|
| `mace_mp`, `mace_omat` | `pip install mace-torch` |
| `orb_conserv_inf`, `orb_direct_20` | `pip install orb-models` |
| `uma` | `pip install fairchem-core` |

**Where the Hugging Face cache goes.** It needs about 12 GB, in addition to the about 3 GB written to
`data/raw/`. Point it at a large disk:

```bash
export HF_HOME=/mnt/data/hf_cache            # Windows PowerShell: $env:HF_HOME = "D:\hf_cache"
```

After `download` finishes, the pipeline reads only `data/raw/`, so the cache can be deleted.

---

## 2. Check the install (minutes, CPU, no network)

```bash
pytest -q                                  # unit tests
python run_pipeline.py --dry-run           # prints all 11 stages, paths and the resolved config
python run_pipeline.py --smoke             # whole pipeline on tiny in-repo fixtures (writes runs/smoke/)
```

`--smoke` should finish in under a minute on CPU. If it fails, fix that before spending cloud time.

---

## 3. Run everything

```bash
python run_pipeline.py --config configs/default.yaml
```

On a cloud machine, run it inside `tmux` or `nohup` so it survives a dropped SSH session:

```bash
tmux new -s cathode
python run_pipeline.py --config configs/default.yaml 2>&1 | tee reports/pipeline_run.log
# detach: Ctrl-b d      reattach: tmux attach -t cathode
```

---

## 4. Stage by stage

Settings overrides (`key=value`) go **before** `--only` / `--force`. Those flags accept several stage
names, so anything after them is read as another stage name.

### Data preparation (CPU machine: 16+ cores, 64 GB+ RAM)

| # | Stage | Command | Main output | Rough time |
|---|---|---|---|---|
| 1 | download | `python run_pipeline.py --only download` | `data/raw/{lemat_bulk,lemat_hull,egnome}` | ~15 min (4.3 GB + 1 zip) |
| 2 | energy_check | `python run_pipeline.py --only energy_check` | `reports/energy_check.md` (units, MLIP choice, DFT–ML gap) | minutes |
| 3 | clean | `python run_pipeline.py data.num_workers=16 --only clean` | `data/interim/clean.parquet` | hours (spglib on 5.3M structures) |
| 4 | merge | `python run_pipeline.py data.num_workers=16 --only merge` | `data/interim/merged.parquet`, `reports/overlaps.csv` | hours |
| 5 | voltage_mining | `python run_pipeline.py data.num_workers=16 --only voltage_mining` | `data/interim/pairs.parquet`, `reports/voltage_mining.md` | hours |
| 6 | label | `python run_pipeline.py --only label` | `data/processed/master.parquet` | minutes |
| 7 | split | `python run_pipeline.py --only split` | `split` column, `reports/split.json` | minutes |
| 8 | counts | `python run_pipeline.py --only counts` | `reports/counts.md` | minutes |

Or all of data preparation in one go:

```bash
python run_pipeline.py data.num_workers=16 --from download --to counts
```

**Read these before training:**
- `reports/energy_check.md`: check the MLIP choice and whether a source token was added;
- `reports/voltage_mining.md`: the sanity checks should give LiFePO₄ 3.4–3.5 V, LiCoO₂ 3.9–4.0 V and LiMn₂O₄ 4.0–4.1 V;
- `reports/counts.md`: rows per ion, DFT vs ML.

### Training (GPU machine: one 80 GB GPU for the default 8 × 1024 model)

| # | Stage | Command | Output | Rough time |
|---|---|---|---|---|
| 9 | train_a | `python run_pipeline.py --only train_a` | `ckpt/symmcd_A.pt`, `data/processed/symm_features.pkl` | days (300k steps) |
| 10 | train_b | `python run_pipeline.py --only train_b` | `ckpt/symmcd_B.pt` | hours (50k steps) |

On a 40 GB GPU, shrink the model and batch:

```bash
python run_pipeline.py model.hidden=512 train.a.batch_size=32 model.grad_checkpoint=true --only train_a
```

The same `model.*` overrides must then be passed for `train_b` and `evaluate` as well.

To log to Weights & Biases (off by default):

```bash
wandb login
python run_pipeline.py wandb.enabled=true --only train_a
```

> **Interrupted training resumes.** Every `train.common.ckpt_every` steps the full training state
> (weights, EMA, optimizer, LR schedule, step, RNG) is saved to `ckpt/<name>.resume.pt`. Rerun the
> same command and training continues from there (`train.loop.resume: true`). The resume file is
> used only if the run settings match, and it is deleted when training finishes.

### Evaluation

| # | Stage | Command | Output |
|---|---|---|---|
| 11 | evaluate | `python run_pipeline.py --only evaluate` | `reports/eval.md`, `reports/eval.json`, `reports/eval_requests.csv` |

This runs the pretraining gate (validity > 98%, S.U.N. 15–20%), then the held-out requests,
conditional against the unconditional baseline, with the Li results as the main result. It needs the
MLIP package installed.

---

## 5. Generate cathodes for a request

```bash
python generate.py --ion Li --voltage 3.6 --capacity 150
python generate.py --ion Na --voltage 3.0 --capacity 120 --n 2000 --top-k 5 --guidance 2.0
python generate.py --ion Li --voltage 3.6 --capacity 150 --ckpt ckpt/symmcd_B.pt
```

Output: `outputs/<ion>_<V>V_<Q>mAhg_<time>_<id>/` with the top-k CIFs and a candidate table
(every sample's checks and the reason it was rejected).

From Python:

```python
import cathode_gen
cifs = cathode_gen.generate(ion="Li", voltage=3.6, capacity=150, n=1000, top_k=5)
```

---

## 6. Splitting the work across two machines

Prepare data on a cheap CPU machine and train on a GPU machine. Copy these folders across, so
the GPU machine sees stages 1–8 as finished:

```bash
# on the CPU machine, after counts
tar czf prepared.tgz data/processed data/interim .stage_cache reports
# on the GPU machine, in the repo root
tar xzf prepared.tgz
python run_pipeline.py --dry-run            # stages 1–8 should show [skip (cached)]
python run_pipeline.py --from train_a
```

Copy `ckpt/` back the same way if `evaluate` runs elsewhere.

---

## 7. Useful options

| Goal | Command |
|---|---|
| See what would run, change nothing | `python run_pipeline.py --dry-run` |
| Rerun one stage even if cached | `python run_pipeline.py --only clean --force clean` |
| Rerun everything | `python run_pipeline.py --force all` |
| Run a range | `python run_pipeline.py --from merge --to counts` |
| Partial data (quick trial on real data) | `python run_pipeline.py data.download.max_rows=200000 --only download` |
| Short training trial | `python run_pipeline.py train.a.max_steps=2000 --only train_a` |
| Use another config file | `python run_pipeline.py --config configs/my_run.yaml` |

A partial download keeps only the first N rows of each LeMat dataset, so few structures will match
between the two. Use it to test the pipeline, not to train.

Changing a setting reruns that stage and every stage after it. Every threshold and hyperparameter is
in `configs/` (`data/`, `model/`, `train/`, `infer/`, `eval/`).

### Past results are never overwritten

Before a stage reruns (`--force`, a changed setting, a retry), its existing outputs are **copied**
to `archive/<YYYYmmdd-HHMMSS>_<stage>/`, keeping their folder structure:
`ckpt/symmcd_B.pt` → `archive/20261201-101411_train_b/ckpt/symmcd_B.pt`. Outputs produced earlier
in the same run aren't archived again. Outputs larger than `archive.max_gb` (default 20 GB) are not
copied, and a warning is logged. To restore an old version, copy it back from `archive/`.

---

## 8. Improving the model (no retraining of Regime A needed)

Run these in order; each writes new files and leaves the previous ones in place.

**1. Tune sampling on validation requests** (needs `ckpt/symmcd_B.pt`):

```bash
python tune_inference.py                                     # guidance 1.0–3.0 × temperature 0.8/1.0
python tune_inference.py eval.tune.ions=[Li] --ckpt ckpt/symmcd_B_best.pt
```

Each run writes a new `reports/tuning/<time>.md`. Set the best values as `infer.guidance` and
`infer.temperature`.

**2. Fine-tune Regime B better.** The old `symmcd_B.pt` is archived automatically:

```bash
python run_pipeline.py train.b.ion_weights.Li=2.0 train.b.source_weights.lemat_dft=1.5 --only train_b
```

| Option | Effect |
|---|---|
| `train.loop.ema_warmup: true` (default) | the saved EMA weights reflect the fine-tune (before: ~37% Regime A after 1,000 steps) |
| `train.loop.val_on_ema` / `save_best` (default on) | `ckpt/symmcd_B_best.pt` = lowest validation loss of the weights used for sampling |
| `train.loop.early_stop_patience: 3` | stop after 3 validations without improvement |
| `train.b.ion_weights.Li=2.0` | upweight the main ion |
| `train.b.source_weights.lemat_dft=1.5` | trust mined DFT voltages more than ML labels |
| `train.b.require_charge_balanced=true` | fine-tune on charge-balanced cathodes only |
| `train.b.max_e_hull=0.1` | fine-tune on more stable cathodes only |
| `infer.ckpt=ckpt/symmcd_B_best.pt` | generate / evaluate with the best-validation checkpoint |

**3. Enrich Regime A for stability** (raises S.U.N.). This continues from `ckpt/symmcd_A.pt`, which it
only reads, and writes `ckpt/symmcd_A_enriched.pt`:

```bash
python enrich_regime_a.py                                          # hull <= 0.1 eV/atom, 40k steps
python enrich_regime_a.py train.enrich.batch_size=16 train.enrich.max_steps=80000      # 12 GB GPU
python enrich_regime_a.py train.enrich.require_charge_balanced=true
python run_pipeline.py train.b.init_ckpt=ckpt/symmcd_A_enriched.pt --only train_b    # then Regime B from it
```

**4. Re-evaluate.** `eval.md` now also has a **paired comparison** (same requests: wins/losses,
sign-test p, bootstrap CI), the **voltage error over all relaxed candidates**, the median error, and
the number of rejected unphysical results. The gate uses `eval.n_gate_samples` (1,000 by default).

**Screening safety (on by default):** relaxations with absurd energies (`infer.relax.energy_per_atom_range`)
or a collapsed or blown-up cell (`volume_ratio_range`) are rejected. E_hull far below the hull
(`infer.screen.min_e_hull`) is no longer counted as stable, and voltages outside
`infer.screen.voltage_range` are rejected. These had let 10⁶–10¹⁴ V results through.
`infer.mlip.dtype=float32` makes MACE faster and lighter.

---

## 9. Disk and hardware summary

| Item | Size or need |
|---|---|
| Hugging Face cache (deletable after download) | ~12 GB |
| `data/raw/` | ~3 GB (+ 21k small CIF files) |
| `data/interim/` + `data/processed/` | several GB |
| Data preparation | 16+ CPU cores, 64 GB+ RAM |
| Training | 1 × 80 GB GPU (A100/H100), or 40 GB with the reduced settings above |
| Generation | GPU for sampling; MLIP on GPU or CPU |

`data/`, `ckpt/`, `outputs/` and `runs/` are git-ignored. Never commit them.
