# Runbook: commands for every stage

Copy-paste commands for running the pipeline locally or on a cloud machine (Linux).
All commands run from the repository root.

```text
download → energy_check → clean → merge → voltage_mining → label → split → counts → train_a → train_b → evaluate
   (1)          (2)        (3)      (4)         (5)          (6)     (7)     (8)       (9)       (10)      (11)
```

Every stage skips itself when its outputs exist and its settings haven't changed, so rerunning
a command is safe. It picks up after the last finished stage.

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

> **Interrupted training starts again from step 0.** Checkpoints are written every
> `train.common.ckpt_every` steps, but there is no resume-from-checkpoint yet. Avoid preemptible
> or spot instances for `train_a`, or ask for resume support to be added first.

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

---

## 8. Disk and hardware summary

| Item | Size or need |
|---|---|
| Hugging Face cache (deletable after download) | ~12 GB |
| `data/raw/` | ~3 GB (+ 21k small CIF files) |
| `data/interim/` + `data/processed/` | several GB |
| Data preparation | 16+ CPU cores, 64 GB+ RAM |
| Training | 1 × 80 GB GPU (A100/H100), or 40 GB with the reduced settings above |
| Generation | GPU for sampling; MLIP on GPU or CPU |

`data/`, `ckpt/`, `outputs/` and `runs/` are git-ignored. Never commit them.
