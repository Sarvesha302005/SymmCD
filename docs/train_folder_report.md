# `src/train/` — code logic report

This report explains how the training code in [`src/train/`](../src/train/) works, line by line where it matters: what each function does, how the pieces call each other, which config values control them, what they write to disk, and which behaviours are worth knowing before a real training run.

It describes the code as it is on 22 Nov 2026. Nothing was run to produce it.

---

## Contents

1. [Overview](#1-overview)
2. [Files and responsibilities](#2-files-and-responsibilities)
3. [How training is started](#3-how-training-is-started)
4. [Regime A — `regime_a.py`](#4-regime-a--regime_apy)
5. [Regime B — `regime_b.py`](#5-regime-b--regime_bpy)
6. [Shared machinery — `common.py`](#6-shared-machinery--commonpy)
7. [One training step, end to end](#7-one-training-step-end-to-end)
8. [Configuration reference](#8-configuration-reference)
9. [Outputs and checkpoint contents](#9-outputs-and-checkpoint-contents)
10. [Design decisions](#10-design-decisions)
11. [Behaviours to know and current limitations](#11-behaviours-to-know-and-current-limitations)
12. [Quick reference](#12-quick-reference)

---

## 1. Overview

Training happens in two stages of the pipeline, run one after the other:

| Stage | File | Starts from | Trains on | Conditions used | Writes |
|---|---|---|---|---|---|
| `train_a` | `regime_a.py` | random weights | every structure with ≤ 20 sites (train split) | `e_hull`, optional `source` | `ckpt/symmcd_A.pt`, `data/processed/symm_features.pkl` |
| `train_b` | `regime_b.py` | `ckpt/symmcd_A.pt` (EMA weights) | cathode structures with ≤ 60 sites (train split) | ion, voltage, capacity, `e_hull`, ΔV, optional `source` | `ckpt/symmcd_B.pt` |

Both regimes use the same loop, `train_loop()` in `common.py`. The regime files only decide **which data**, **which starting weights** and **which settings**.

The diffusion itself (noise levels, corruption, the five loss terms) lives in `SymmCD.loss()` in [`src/model/symmcd/model.py`](../src/model/symmcd/model.py). The training folder calls it once per batch and treats it as a black box that returns a loss.

```
run_pipeline.py --only train_a
        │
        ▼
orchestrator ──► regime_a.run(cfg, paths, rep)
                    ├─ build_features()          master.parquet → symm_features.pkl + Wyckoff vocabulary
                    ├─ split_records()           keep train/val rows with nsites ≤ 20
                    ├─ lattice_stats()           lattice mean/std from training rows
                    ├─ build_model()             random init
                    └─ train_loop(...)           ──► ckpt/symmcd_A.pt

run_pipeline.py --only train_b
        │
        ▼
orchestrator ──► regime_b.run(cfg, paths, rep)
                    ├─ load_features()           reuse symm_features.pkl (same vocabulary)
                    ├─ split_records()           keep cathode train/val rows with nsites ≤ 60
                    ├─ load_checkpoint(A)        start from Regime A's EMA weights
                    └─ train_loop(...)           ──► ckpt/symmcd_B.pt
```

---

## 2. Files and responsibilities

| File | Lines | Contains |
|---|---|---|
| [`common.py`](../src/train/common.py) | 160 | `EMA`, `cosine_with_warmup`, `make_loader`, `evaluate_loss`, `structural_validity`, `train_loop`, `split_records`, `seed_np` |
| [`regime_a.py`](../src/train/regime_a.py) | 33 | `run()` for stage `train_a` |
| [`regime_b.py`](../src/train/regime_b.py) | 22 | `run()` for stage `train_b` |

Dependencies outside the folder:

| Imported from | Used for |
|---|---|
| `src.model.symmcd.features` | `build_features`, `load_features` (structure → symmetric records) |
| `src.model.symmcd.dataset` | `CrystalDataset`, `collate`, `lattice_stats`, `COND_FIELDS` |
| `src.model.symmcd.io` | `build_model`, `load_checkpoint`, `save_checkpoint`, `decode`, `resolve_device` |
| `src.model.symmcd.vocab` | `IonVocab`, `WyckoffVocab` |
| `src.utils.chem` | `is_charge_balanced`, `min_interatomic_distance` (validity check) |
| `src.utils.logging` | `get_logger`, `WandbLogger` |

---

## 3. How training is started

Neither regime file is a standalone script. Each exposes `run(cfg, paths, rep)`, which the pipeline orchestrator calls:

| Stage | Registered in | Target |
|---|---|---|
| `train_a` | `src/pipeline/stages.py` | `"src.train.regime_a:run"` |
| `train_b` | `src/pipeline/stages.py` | `"src.train.regime_b:run"` |

The arguments:

- **`cfg`** — the full merged OmegaConf config (`configs/default.yaml` plus includes plus command-line overrides).
- **`paths`** — resolved file locations (`paths.master`, `paths.features`, `paths.ckpt_a`, `paths.ckpt_b`).
- **`rep`** — a `StageReport` that collects counts and notes and writes them to `reports/stage_train_a.json` or `reports/stage_train_b.json`.

```bash
python run_pipeline.py --only train_a
python run_pipeline.py --only train_b
python run_pipeline.py --from train_a --to train_b train.a.max_steps=100000
```

The orchestrator skips a stage when its outputs exist and the config hash of the sections it depends on is unchanged:

| Stage | Hashed config sections |
|---|---|
| `train_a` | `model`, `train.common`, `train.a`, `data.featurize` |
| `train_b` | `model`, `train.common`, `train.b` |

---

## 4. Regime A — `regime_a.py`

Purpose: pretrain the generator **from random weights** on a broad set of crystals, so it learns what valid symmetric crystals look like before it sees any battery data.

```python
15 def run(cfg, paths, rep) -> None:
16     seed_np(int(cfg.seed))
17     with rep.timer("featurize"):
18         feats = build_features(paths.master, paths.features, cfg.data.featurize, int(cfg.data.num_workers), rep)
19     records = feats["records"]
20     vocab = WyckoffVocab.from_json(feats["vocab"])
21     max_n = int(cfg.train.a.max_nsites)
22     train, val = split_records(records, lambda r: r["nsites"] <= max_n)
23     if not train:
24         raise RuntimeError("Regime A: no training rows after filtering")
25     mean, std = lattice_stats(train)
26     model = build_model(cfg.model, vocab, mean, std)
27     n_params = sum(p.numel() for p in model.parameters())
28     rep.count("model_parameters", n_params)
29     rep.note(f"Regime A: random init (from scratch), {n_params/1e6:.2f}M parameters")
30     train_loop(model, train, val, cfg, cfg.train.a, paths.ckpt_a, rep, use_cathode_conds=False, name="regime_a",
31                extra_ckpt={"regime": "A",
32                            "use_source_token": bool(train[0].get("use_source_token", False))})
```

| Lines | What happens | Why |
|---|---|---|
| 16 | Seed NumPy and PyTorch with `cfg.seed` | Reproducible shuffling, noise and initialization |
| 17–18 | `build_features()` converts **every** master row with ≤ `data.featurize.max_nsites` (60) sites into the symmetric representation, builds the Wyckoff vocabulary, and pickles both to `symm_features.pkl`. Time is recorded under `featurize` | Done once here so Regime B reuses the exact same records and token numbering |
| 19–20 | Unpack records and rebuild the vocabulary object | The vocabulary sizes the model's Wyckoff embedding and output layer |
| 21–22 | Keep rows with `split == "train"` or `"val"` and `nsites ≤ train.a.max_nsites` (20) | CLAUDE.md §3: Regime A = rows with nsites ≤ 20. Held-out rows are never used |
| 23–24 | Stop if nothing is left | Fail early with a clear message |
| 25 | Mean and std of `[ln a, ln b, ln c, α, β, γ]` over the **training** rows only | Standardizes lattices for the lattice diffusion; validation and held-out rows don't leak into it |
| 26 | `build_model()` creates a fresh `SymmCD` with random weights | CLAUDE.md §1: trained from scratch, no pretrained generator |
| 27–29 | Log the parameter count | Report and sanity check (≈ 4.8 M with the default config) |
| 30–32 | Run the shared loop with `cfg.train.a`, write to `ckpt/symmcd_A.pt`, with **cathode conditions off** | Most rows aren't cathodes, so ion, voltage, capacity and ΔV are absent. `e_hull` is present for all rows |

**`use_cathode_conds=False`** is passed down to `CrystalDataset`. It switches off the ion, voltage, capacity and ΔV fields even for cathode rows. The model still has inputs for those fields; in Regime A they always receive their learned "absent" embeddings. This is what lets Regime B load Regime A's weights without any shape change.

**`extra_ckpt`** stores two pieces of metadata in the checkpoint:
- `regime: "A"`
- `use_source_token`: whether the energy check decided to tag DFT vs ML rows. Inference needs this flag to build the same condition vector.

---

## 5. Regime B — `regime_b.py`

Purpose: fine-tune the pretrained model on cathode data with all conditions enabled, so generation can be steered by ion, voltage and capacity.

```python
 9 def run(cfg, paths, rep) -> None:
10     seed_np(int(cfg.seed) + 1)
11     feats = load_features(paths.features)
12     records = feats["records"]
13     max_n = int(cfg.train.b.max_nsites)
14     train, val = split_records(records, lambda r: bool(r.get("is_cathode")) and r["nsites"] <= max_n)
15     if not train:
16         raise RuntimeError("Regime B: no cathode training rows")
17     model, ck = load_checkpoint(paths.ckpt_a, device="cpu", use_ema=bool(cfg.train.b.init_from_ema))
18     rep.note(f"Regime B: initialized from {paths.ckpt_a} (step {ck['step']})")
19     train_loop(model, train, val, cfg, cfg.train.b, paths.ckpt_b, rep, use_cathode_conds=True, name="regime_b",
20                extra_ckpt={"regime": "B",
21                            "use_source_token": bool(train[0].get("use_source_token", False))})
```

| Lines | What happens | Why |
|---|---|---|
| 10 | Seed with `cfg.seed + 1` | A different random stream from Regime A, still reproducible |
| 11–12 | Load the pickled records built by Regime A | Same records and same Wyckoff vocabulary, so checkpoint A's layer shapes match |
| 13–14 | Keep train/val rows where `is_cathode` is true and `nsites ≤ train.b.max_nsites` (60) | CLAUDE.md §3: Regime B = cathode rows |
| 15–16 | Stop if there are no cathode training rows | — |
| 17 | `load_checkpoint()` rebuilds the model from checkpoint A's saved config, vocabulary and lattice statistics, loads its weights, then (if `init_from_ema`) overwrites them with the EMA weights | EMA weights are smoother and generally better than the raw final weights; the lattice statistics stay identical to Regime A's |
| 18 | Note which checkpoint and step it started from | Traceability |
| 19–21 | Run the shared loop with `cfg.train.b`, write to `ckpt/symmcd_B.pt`, with **cathode conditions on** | The model now learns how ion, voltage and capacity relate to structure |

`load_checkpoint()` builds the model from the **checkpoint's own** model config, not from the current `cfg.model`. Changing `model.hidden` before running Regime B alone therefore has no effect: B always has A's architecture.

---

## 6. Shared machinery — `common.py`

### 6.1 `EMA` (lines 21–33)

```python
class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
```

**What it is.** An exponential moving average of the weights: after every optimizer step, `shadow ← decay·shadow + (1 − decay)·weights`, with `decay = 0.999`.

**Why.** The averaged weights change slowly and smooth out the noise of individual updates. For diffusion models they give noticeably better samples than the raw weights, so the EMA copy is what's saved for sampling and what Regime B starts from.

**Details:**
- **Floating-point tensors only.** Only float entries of `state_dict()` are tracked. Integer and boolean buffers (for example the Wyckoff "allowed" table) are skipped.
- **Constant buffers.** Float buffers that never change, such as `lat_mean`, `lat_std` and the projection matrices `wy_P`, are tracked too. Since they're constant, their average stays equal to them.
- **Non-persistent buffers.** Buffers registered with `persistent=False` (the symmetry-operation tables and lattice-constraint tables) are not in `state_dict()` at all. They're rebuilt from spglib whenever a model is created.
- **Averaging horizon.** A decay of 0.999 averages over roughly the last 1,000 steps.

### 6.2 `cosine_with_warmup` (lines 36–40)

```python
def cosine_with_warmup(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = min(1.0, (step - warmup) / max(total - warmup, 1))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
```

This returns a **multiplier** on the base learning rate; `torch.optim.lr_scheduler.LambdaLR` applies it (line 101).

| Phase | Multiplier | With Regime A defaults (lr 3e-4, warmup 5,000, total 300,000, floor 0.05) |
|---|---|---|
| Warmup | rises linearly from 1/warmup to 1 | 6e-8 → 3e-4 over the first 5,000 steps |
| Cosine decay | follows half a cosine from 1 down to `min_ratio` | 3e-4 → 1.5e-5 by step 300,000 |

Warmup avoids large, destabilizing updates while Adam's moment estimates are still poor. The cosine decay lets training settle at the end, and the 5% floor keeps the learning rate from reaching zero.

### 6.3 `make_loader` (lines 43–48)

```python
def make_loader(records, cfg, use_cathode_conds, shuffle, batch_size):
    use_tok = bool(records[0].get("use_source_token", False)) if records else False
    ds = CrystalDataset(records, int(cfg.model.max_asym_sites), IonVocab(list(cfg.model.ions)),
                        use_cathode_conds, use_tok, seed=int(cfg.seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=int(cfg.train.common.num_workers), drop_last=False)
```

It wraps the records in a `CrystalDataset`. Each item is a crystal padded to K = 24 asymmetric-unit slots, carrying:
- species and Wyckoff tokens
- fractional coordinates
- space group
- log-lattice
- row weight
- a 6-field condition vector with "present" flags

The function works as follows:
- **Source token flag.** `use_tok` is read from the first record. The flag is set globally by the label stage, so every record has the same value.
- **Batching.** `collate` stacks the items into batch tensors, `shuffle=True` for training gives a new order each epoch, and `drop_last=False` keeps the last, smaller batch.
- **Ion vocabulary.** `IonVocab` maps ion names to indices; unknown ions map to a shared `<other>` index.

### 6.4 `evaluate_loss` (lines 55–66)

```python
@torch.no_grad()
def evaluate_loss(model, loader, tcfg, dev, max_batches):
    model.eval()
    ...
        loss, _ = model.loss(_to(b, dev), 0.0, 0.0, tcfg.loss_weights)
    ...
    model.train()
    return tot / max(n, 1)
```

It computes the average diffusion loss on up to `val_batches` (50) validation batches without gradients:
- **No condition dropout.** `p_uncond` and `p_field` are passed as 0, so validation always sees the real conditions.
- **Current weights.** It evaluates the training weights (`model`), not the EMA weights.

### 6.5 `structural_validity` (lines 69–87)

```python
def structural_validity(model, n, steps, dev, min_dist):
    ...
    samples = model.sample(n, cv, cp, steps=steps, guidance=0.0)
    ...
    for s in samples:
        st = decode(s)
        ...
        if min_interatomic_distance(st) >= min_dist:
            ok_geo += 1
            ok_cb += is_charge_balanced(st.composition)
    return {"n": n, "decodable": ..., "struct_valid": ..., "valid_and_charge_balanced": ...}
```

This is a quick quality check, run once at the end of training. It generates `n_validity_samples` (256) **unconditional** crystals: all conditions absent and guidance 0, with `infer.sample_steps` (500) denoising steps. It reports three fractions:

| Metric | Meaning |
|---|---|
| `decodable` | the sample expands into a real structure (not empty, not degenerate, ≤ 200 atoms) |
| `struct_valid` | no two atoms closer than `infer.screen.min_dist` (0.5 Å) |
| `valid_and_charge_balanced` | also passes the oxidation-state check |

This is not the full Regime A gate. S.U.N. (stable, unique, novel) needs MLIP relaxations and is computed in the `evaluate` stage.

### 6.6 `train_loop` (lines 90–148)

This is the core of the folder.

**Setup (lines 92–109)**

| Line | Code | Effect |
|---|---|---|
| 93–94 | `resolve_device(tcfg.device)`, `model.to(dev).train()` | `auto` → CUDA if available, else CPU |
| 95–96 | empty-records check | clear error instead of a silent no-op |
| 97–98 | build train loader (shuffled) and val loader (if val rows exist) | — |
| 99 | `AdamW(lr=rcfg.lr, weight_decay=tcfg.weight_decay)` | weight decay is 0 by default, so this behaves as Adam |
| 101–102 | `LambdaLR` with `cosine_with_warmup` | §6.2 |
| 103 | `EMA(model, 0.999)` | starts from the current weights: random for A, checkpoint A for B |
| 104–105 | `use_amp` only on CUDA; `GradScaler` | bf16 mixed precision |
| 106 | `WandbLogger` | no-op unless `wandb.enabled=true` |
| 108–109 | record train/val row counts in the stage report | — |

**Main loop (lines 110–137)**

```python
while step < total:
    for batch in tl:
        batch = _to(batch, dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, stats = model.loss(batch, float(rcfg.p_uncond), float(rcfg.p_field_drop), tcfg.loss_weights)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.grad_clip))
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(model)
        step += 1
        ...logging / validation / checkpoint...
        if step >= total:
            break
```

| Step | Line | Purpose |
|---|---|---|
| Iterate in steps, not epochs | 110–111 | `max_steps` controls training length; the data is looped over as many times as needed |
| Move batch to device | 112 | `non_blocking=True` overlaps the copy with computation on CUDA |
| Forward under autocast | 113–114 | `model.loss()` picks noise levels, corrupts the crystal, drops conditions with `p_uncond` / `p_field_drop`, runs the network, and returns the weighted sum of the five loss terms plus per-term stats |
| Clear gradients | 115 | `set_to_none=True` is slightly faster than zero-filling |
| Backward | 116 | the scaler multiplies the loss first when enabled |
| Unscale, then clip | 117–118 | clipping must see true gradient sizes; the global gradient norm is capped at 1.0 to stop rare large updates |
| Optimizer step | 119–120 | `scaler.step` skips the step if gradients contain inf/NaN |
| Learning-rate step | 121 | one scheduler step per optimizer step |
| EMA update | 122 | §6.1 |

**Periodic actions (lines 124–135)**

| When | What | Config |
|---|---|---|
| step 1, every `log_every`, last step | log loss, gradient norm, learning rate, each loss term, edges per crystal, elapsed time; send to W&B | `log_every: 100` |
| every `val_every`, last step | `evaluate_loss` on up to `val_batches` batches; track the best value | `val_every: 2000`, `val_batches: 50` |
| every `ckpt_every`, last step | `save_checkpoint(model, EMA weights, step, extra)` | `ckpt_every: 5000` |

**Finish (lines 138–148)**
1. Record the number of steps run and the best validation loss in the stage report.
2. Copy the model, load the EMA weights into the copy, and run `structural_validity` on it.
3. Record the validity fractions in the report, then close W&B.

### 6.7 `split_records` and `seed_np` (lines 151–159)

```python
def split_records(records, predicate):
    tr = [r for r in records if predicate(r) and r.get("split") == "train"]
    va = [r for r in records if predicate(r) and r.get("split") == "val"]
    return tr, va
```

This filters records by the regime's rule (the `predicate`) and by split. Rows marked `heldout` are **never** returned, so the evaluation set can't leak into training.

`seed_np` seeds NumPy and PyTorch. Python's `random` module is seeded separately, by the orchestrator's `seed_everything` at pipeline start.

---

## 7. One training step, end to end

```
DataLoader ──► batch (B crystals, each padded to K = 24 slots)
   species [B,K]  wyckoff [B,K]  frac [B,K,3]  sg [B]  lattice [B,6]  weight [B]
   cond_values [B,6]  cond_present [B,6]
        │
        ▼  model.loss(batch, p_uncond, p_field, loss_weights)      (src/model/symmcd/model.py)
   1. t ~ U(0.001, 1) per crystal
   2. mask species + Wyckoff of each slot with probability t
   3. coordinates: add wrapped noise σ(t)·ε, projected onto Wyckoff subspaces
   4. lattice: √ᾱ·z₀ + √(1−ᾱ)·ε on free parameters, re-constrained
   5. drop conditions (15% all, 5% per field)
   6. network predicts tokens, coordinate noise, lattice noise; condition-only head predicts space group
   7. loss = Σ_b weight_b · (CE_sg + CE_wyckoff + CE_species + MSE_coords + MSE_lattice) / Σ_b weight_b
        │
        ▼  train_loop (src/train/common.py)
   backward ──► unscale ──► clip at 1.0 ──► AdamW step ──► LR schedule step ──► EMA update
```

The **row weight** (from the label stage) is applied inside `model.loss()`: DFT-labelled rows have weight 1.0, ML-labelled Energy-GNoME rows about 0.3 × confidence, and cross-database DFT pairs 0.5. So trustworthy data has more influence on every gradient step.

---

## 8. Configuration reference

All values come from [`configs/train/default.yaml`](../configs/train/default.yaml) unless noted.

### `train.common` (both regimes)

| Key | Default | Read at | Effect |
|---|---|---|---|
| `device` | `auto` | `common.py:93` | CUDA if available, else CPU |
| `num_workers` | 4 | `common.py:48` | DataLoader worker processes |
| `weight_decay` | 0.0 | `common.py:99` | AdamW weight decay |
| `min_lr_ratio` | 0.05 | `common.py:102` | learning-rate floor as a fraction of the base rate |
| `ema_decay` | 0.999 | `common.py:103` | EMA averaging strength |
| `amp` | true | `common.py:104` | bf16 autocast (CUDA only) |
| `grad_clip` | 1.0 | `common.py:118` | maximum global gradient norm |
| `log_every` | 100 | `common.py:124` | steps between log lines |
| `val_every` | 2000 | `common.py:129` | steps between validation passes |
| `val_batches` | 50 | `common.py:130` | batches per validation pass |
| `ckpt_every` | 5000 | `common.py:134` | steps between checkpoint saves |
| `n_validity_samples` | 256 | `common.py:144` | samples in the end-of-training validity check |
| `loss_weights` | all 1.0 | `common.py:114` → `model.loss` | λ for sg, Wyckoff, species, coords, lattice |

### `train.a` and `train.b`

| Key | Regime A | Regime B | Read at | Effect |
|---|---|---|---|---|
| `max_nsites` | 20 | 60 | `regime_a.py:21`, `regime_b.py:13` | size filter on training rows |
| `batch_size` | 64 | 32 | `common.py:97–98` | crystals per batch |
| `lr` | 3e-4 | 1e-4 | `common.py:99` | base learning rate (lower for fine-tuning) |
| `max_steps` | 300,000 | 50,000 | `common.py:100` | total optimizer steps |
| `warmup_steps` | 5,000 | 1,000 | `common.py:102` | linear warmup length |
| `p_uncond` | 0.15 | 0.15 | `common.py:114` | probability of dropping all conditions (classifier-free guidance) |
| `p_field_drop` | 0.05 | 0.05 | `common.py:114` | probability of dropping each condition field |
| `init_from_ema` | – | true | `regime_b.py:17` | start Regime B from A's EMA weights |

### Read from other config sections

| Key | Read at | Effect |
|---|---|---|
| `seed` | `regime_a.py:16`, `regime_b.py:10`, `common.py:46` | seeding |
| `data.featurize.*` | `regime_a.py:18` | which rows are featurized (≤ 60 sites, ≤ 24 asymmetric-unit sites, symprec 0.1) |
| `data.num_workers` | `regime_a.py:18` | parallel featurization processes |
| `model.*` | `regime_a.py:26`, `common.py:45` | architecture and condition vocabulary |
| `infer.sample_steps` | `common.py:144` | denoising steps in the validity check |
| `infer.screen.min_dist` | `common.py:145` | distance threshold in the validity check |
| `wandb.enabled`, `wandb.project` | `common.py:106` | optional logging |

Any key can be overridden for one run: `python run_pipeline.py --only train_a train.a.batch_size=32 train.a.max_steps=100000`.

---

## 9. Outputs and checkpoint contents

| File | Written by | Contents |
|---|---|---|
| `data/processed/symm_features.pkl` | `regime_a.py:18` | `{"records": [...], "vocab": json}`; one record per featurized master row with its metadata |
| `ckpt/symmcd_A.pt` | `train_loop` (Regime A) | checkpoint below |
| `ckpt/symmcd_B.pt` | `train_loop` (Regime B) | checkpoint below |
| `reports/stage_train_a.json` / `stage_train_b.json` | stage report | row counts, parameter count, steps run, best validation loss, validity check, featurization timing and counts |
| `reports/pipeline.log` | orchestrator logging | every log line, including per-step training logs |

A checkpoint (`save_checkpoint` in `src/model/symmcd/io.py`) is a single `torch.save` dictionary:

| Key | Contents |
|---|---|
| `model` | raw training weights |
| `ema` | EMA weights (used for sampling and for Regime B's start) |
| `step` | optimizer steps completed |
| `model_cfg` | the model config used to build it |
| `vocab` | the Wyckoff vocabulary (JSON) |
| `lat_mean`, `lat_std` | lattice standardization statistics |
| `regime` | `"A"` or `"B"` |
| `use_source_token` | whether the source condition is in use |

Because the vocabulary, statistics and config travel with the weights, a checkpoint is self-contained: `load_checkpoint()` needs nothing else to rebuild the model. Checkpoints are written to a temporary file and then renamed, so an interrupted save never leaves a corrupt file.

---

## 10. Design decisions

| Decision | Reason |
|---|---|
| One shared loop, two thin regime files | Both regimes need identical machinery; only data, initialization and settings differ |
| Featurize once, in Regime A | Guarantees both regimes use the same Wyckoff token numbering, which the model's layer shapes depend on |
| Lattice statistics from Regime A's training rows, inherited by B | Regime B must see lattices on the same scale the pretrained weights expect |
| Condition inputs exist in A but are always absent | Same architecture in both regimes, so A's checkpoint loads into B unchanged |
| Train by steps, not epochs | Training length is independent of dataset size; easier to compare runs |
| EMA weights for sampling and for B's start | Standard practice for diffusion models; better samples than raw weights |
| Warmup + cosine to 5% | Stable start, smooth finish, never fully stops learning |
| Gradient clipping at 1.0 | Protects against occasional large gradients from very noisy or unusual crystals |
| Held-out split never loaded | `split_records` only returns `train` and `val` |
| Model built from the checkpoint's own config in B | Prevents a config change from silently creating a mismatched model |

---

## 11. Behaviours to know and current limitations

These follow directly from the code. None of them stops training from working; they matter for long real runs.

1. **No mid-run resume.**
   - The checkpoint stores weights, EMA weights and the step count, but not the optimizer, learning-rate scheduler or gradient-scaler state.
   - `train_loop` never reads an existing checkpoint.
   - If Regime A stops at step 200,000, rerunning the stage starts again from step 0. The pipeline's resumability is per stage, not within a stage.
2. **The saved checkpoint is the latest, not the best.** `best_val` is tracked and reported (line 133), but no "best" checkpoint is kept. The file on disk always holds the most recent save.
3. **Validation loss is noisy.**
   - Each validation pass draws new random noise levels, masks and noise, without a fixed seed. Small differences between passes may be noise rather than real change.
   - It also scores the raw weights, not the EMA weights used for sampling.
4. **The EMA has no warmup.**
   - A constant decay of 0.999 means the EMA still reflects the initial weights for roughly the first few thousand steps.
   - That's harmless for long runs. In the 2-step smoke test, though, the end-of-training validity check effectively samples from untrained weights, which is why it reports near-zero validity there.
5. **Gradient scaling under bf16.** `GradScaler` is enabled whenever AMP is on. bf16 doesn't need loss scaling (that's an fp16 concern), so the scaler adds a little overhead but changes nothing numerically.
6. **Single GPU only.** There is no distributed training. Multi-GPU would need a wrapper such as `accelerate` or PyTorch DDP.
7. **The validity check is expensive at defaults.** 256 samples × 500 steps runs once per regime. That's quick on a GPU but noticeable on a CPU.
8. **The number of Regime B rows depends on size caps.** Cathodes with more than 60 sites (`train.b.max_nsites`) or more than 24 asymmetric-unit sites (featurization) are excluded. The count is visible as `regime_b_train_rows` in the stage report.
9. **Hard-coded decode limit in the validity check.** `decode(s)` uses its default `max_atoms = 200` (`common.py:80`) rather than `infer.max_atoms` from the config.

---

## 12. Quick reference

```bash
# Regime A: featurize + pretrain from scratch   → ckpt/symmcd_A.pt, symm_features.pkl
python run_pipeline.py --only train_a

# Regime B: fine-tune on cathodes from A's EMA weights   → ckpt/symmcd_B.pt
python run_pipeline.py --only train_b

# Both, with overrides
python run_pipeline.py --from train_a --to train_b train.a.max_steps=100000 train.a.batch_size=32

# Rerun Regime B even if cached
python run_pipeline.py --only train_b --force train_b

# Optional live curves
python run_pipeline.py --only train_a wandb.enabled=true
```

Where to look while it runs:

| What | Where |
|---|---|
| Per-step loss, gradient norm, learning rate, each loss term | console and `reports/pipeline.log` |
| Validation loss | same, every 2,000 steps |
| Final counts, best validation loss, validity fractions | `reports/stage_train_a.json`, `reports/stage_train_b.json` |
| Weights | `ckpt/symmcd_A.pt`, `ckpt/symmcd_B.pt` |
