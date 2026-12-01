"""Shared training loop: AdamW, cosine LR with warmup, grad clipping, EMA, periodic val + ckpt."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.model.symmcd.dataset import CrystalDataset, collate
from src.model.symmcd.io import decode, resolve_device, save_checkpoint
from src.model.symmcd.vocab import IonVocab
from src.utils.chem import is_charge_balanced, min_interatomic_distance
from src.utils.logging import WandbLogger, get_logger

log = get_logger("train")


class EMA:
    """Exponential moving average of the weights.

    With ``warmup`` the decay starts small and rises to ``decay``: min(decay, (1 + n) / (10 + n)) after n
    updates. Without it the average starts as a copy of the starting weights; after a short fine-tune
    (Regime B: 1,000 steps at 0.999) about 0.999^1000 = 37% of the "fine-tuned" EMA is still Regime A.
    """

    def __init__(self, model: torch.nn.Module, decay: float, warmup: bool = False):
        self.decay = decay
        self.warmup = warmup
        self.n = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    def current_decay(self) -> float:
        return min(self.decay, (1 + self.n) / (10 + self.n)) if self.warmup else self.decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.current_decay()
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
        self.n += 1

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict) -> None:
        if "__n__" in sd:
            self.n = int(sd["__n__"])
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v)


LOOP_DEFAULTS = {"ema_warmup": False, "resume": False, "save_best": False, "val_on_ema": False,
                 "early_stop_patience": None}


def loop_cfg(cfg):
    """train.loop with defaults (configs without the section behave exactly as before)."""
    from omegaconf import OmegaConf

    user = cfg.train.get("loop", None) if hasattr(cfg.train, "get") else None
    return OmegaConf.merge(OmegaConf.create(LOOP_DEFAULTS), user or {})


def _save_resume(path: Path, fingerprint, model, ema, opt, sched, scaler, step, best_val, bad_evals) -> None:
    payload = {"fingerprint": fingerprint, "model": model.state_dict(), "ema": {**ema.state_dict(), "__n__": ema.n},
               "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step,
               "best_val": best_val, "bad_evals": bad_evals, "rng_cpu": torch.get_rng_state(),
               "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def adjust_records(records: list[dict], rcfg, rep=None, name: str = "") -> list[dict]:
    """Optional filtering and reweighting of training rows (all off unless set in the regime's config).

    * ``max_e_hull``              : drop rows above this hull energy (eV/atom)
    * ``require_charge_balanced`` : keep only rows whose formula passes the SMACT charge test
    * ``stability_tau``           : weight *= exp(-max(e_hull, 0) / tau)  (favour stable rows, keep all)
    * ``ion_weights``             : weight *= ion_weights[working_ion]    (e.g. {Li: 2.0})
    * ``source_weights``          : weight *= source_weights[label source] (e.g. {lemat_dft: 1.5})
    Rows are copied; the loaded features are not modified.
    """
    from src.utils.chem import is_charge_balanced

    g = rcfg.get if hasattr(rcfg, "get") else (lambda k, d=None: getattr(rcfg, k, d))
    max_eh, need_cb, tau = g("max_e_hull", None), bool(g("require_charge_balanced", False)), g("stability_tau", None)
    ion_w, src_w = dict(g("ion_weights", None) or {}), dict(g("source_weights", None) or {})
    if max_eh is None and not need_cb and tau is None and not ion_w and not src_w:
        return records
    out, n_hull, n_cb = [], 0, 0
    for r in records:
        eh = r.get("e_hull")
        eh = None if eh is None or (isinstance(eh, float) and math.isnan(eh)) else float(eh)
        if max_eh is not None and eh is not None and eh > float(max_eh):
            n_hull += 1
            continue
        if need_cb and r.get("formula") and not is_charge_balanced(str(r["formula"])):
            n_cb += 1
            continue
        w = float(r.get("weight", 1.0) or 1.0)
        if tau is not None and eh is not None:
            w *= math.exp(-max(eh, 0.0) / float(tau))
        w *= float(ion_w.get(r.get("working_ion"), 1.0)) if r.get("working_ion") else 1.0
        w *= float(src_w.get(r.get("label_source") or r.get("source"), 1.0))
        out.append({**r, "weight": w})
    if rep is not None:
        rep.count(f"{name}_dropped_hull", n_hull)
        rep.count(f"{name}_dropped_not_charge_balanced", n_cb)
        rep.count(f"{name}_rows_after_adjust", len(out))
    log.info("%s: adjust_records %d -> %d (hull -%d, charge balance -%d)", name, len(records), len(out), n_hull, n_cb)
    return out


def cosine_with_warmup(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = min(1.0, (step - warmup) / max(total - warmup, 1))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def make_loader(records, cfg, use_cathode_conds: bool, shuffle: bool, batch_size: int) -> DataLoader:
    use_tok = bool(records[0].get("use_source_token", False)) if records else False
    ds = CrystalDataset(records, int(cfg.model.max_asym_sites), IonVocab(list(cfg.model.ions)),
                        use_cathode_conds, use_tok, seed=int(cfg.seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=int(cfg.train.common.num_workers), drop_last=False)


def _to(batch: dict, dev: str) -> dict:
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate_loss(model, loader, tcfg, dev, max_batches: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        loss, _ = model.loss(_to(b, dev), 0.0, 0.0, tcfg.loss_weights)
        tot += float(loss)
        n += 1
    model.train()
    return tot / max(n, 1)


def structural_validity(model, n: int, steps: int, dev: str, min_dist: float, max_primitive_atoms: int,
                        lattice_cfg) -> dict:
    """Unconditional samples -> fraction decodable, with a sane lattice, with min dist >= min_dist, charge balanced."""
    from src.infer.screen import lattice_check
    from src.model.symmcd.dataset import COND_FIELDS

    model.eval()
    cv = torch.zeros(n, len(COND_FIELDS))
    cp = torch.zeros(n, len(COND_FIELDS), dtype=torch.bool)
    samples = model.sample(n, cv, cp, steps=steps, guidance=0.0, max_primitive_atoms=max_primitive_atoms)
    model.train()
    ok_dec = ok_lat = ok_geo = ok_cb = 0
    for s in samples:
        st = decode(s, max_primitive_atoms)
        if st is None:
            continue
        ok_dec += 1
        ok_lat += lattice_check(st, lattice_cfg)[0]
        if min_interatomic_distance(st) >= min_dist:
            ok_geo += 1
            ok_cb += is_charge_balanced(st.composition)
    return {"n": n, "decodable": ok_dec / n, "lattice_sane_rate": ok_lat / n, "struct_valid": ok_geo / n,
            "valid_and_charge_balanced": ok_cb / n}


def train_loop(model, train_records, val_records, cfg, rcfg, ckpt_path, rep, use_cathode_conds: bool,
               name: str, extra_ckpt: dict | None = None) -> None:
    tcfg = cfg.train.common
    lcfg = loop_cfg(cfg)
    dev = resolve_device(tcfg.device)
    model.to(dev).train()
    if not train_records:
        raise RuntimeError(f"{name}: no training records")
    tl = make_loader(train_records, cfg, use_cathode_conds, True, int(rcfg.batch_size))
    vl = make_loader(val_records, cfg, use_cathode_conds, False, int(rcfg.batch_size)) if val_records else None
    opt = torch.optim.AdamW(model.parameters(), lr=float(rcfg.lr), weight_decay=float(tcfg.weight_decay))
    total = int(rcfg.max_steps)
    # at least ~10 validations and resume points per run: a short fine-tune (e.g. 1,000 steps) with
    # val_every 2,000 would otherwise validate only at the end (best = last, no early stop, no resume)
    val_every = max(1, min(int(tcfg.val_every), total // 10))
    ckpt_every = max(1, min(int(tcfg.ckpt_every), total // 10))
    if (val_every, ckpt_every) != (int(tcfg.val_every), int(tcfg.ckpt_every)):
        log.info("%s: %d steps -> validating every %d and saving every %d steps", name, total, val_every, ckpt_every)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_with_warmup(s, int(rcfg.warmup_steps), total, float(tcfg.min_lr_ratio)))
    decay = rcfg.get("ema_decay", None)
    ema = EMA(model, float(tcfg.ema_decay if decay is None else decay), warmup=bool(lcfg.ema_warmup))
    use_amp = bool(tcfg.amp) and dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    wb = WandbLogger(cfg, name)
    step, t0, best_val, bad_evals = 0, time.time(), float("inf"), 0
    best_path = Path(ckpt_path).with_name(f"{Path(ckpt_path).stem}_best{Path(ckpt_path).suffix}")
    resume_path = Path(ckpt_path).with_suffix(".resume.pt")
    fingerprint = {"name": name, "max_steps": total, "batch_size": int(rcfg.batch_size), "lr": float(rcfg.lr),
                   "n_train": len(train_records)}
    if bool(lcfg.resume) and resume_path.exists():
        st = torch.load(resume_path, map_location=dev, weights_only=False)
        if st.get("fingerprint") == fingerprint:
            model.load_state_dict(st["model"])
            ema.load_state_dict(st["ema"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            step, best_val, bad_evals = int(st["step"]), float(st["best_val"]), int(st["bad_evals"])
            torch.set_rng_state(st["rng_cpu"])
            if torch.cuda.is_available() and st.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(st["rng_cuda"])
            rep.note(f"{name}: resumed from {resume_path} at step {step}")
            log.info("%s: resuming from step %d", name, step)
        else:
            rep.note(f"{name}: ignored {resume_path} (different settings: {st.get('fingerprint')})")
            log.warning("%s: resume file is from different settings; starting from step 0", name)
    eval_model = copy.deepcopy(model) if (vl is not None and bool(lcfg.val_on_ema)) else None
    rep.count(f"{name}_train_rows", len(train_records))
    rep.count(f"{name}_val_rows", len(val_records))
    stop = False
    while step < total and not stop:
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
            if step % int(tcfg.log_every) == 0 or step == 1 or step == total:
                log.info("%s step %d/%d loss %.4f gn %.2f lr %.2e | %s | %.1fs", name, step, total, float(loss),
                         float(gn), sched.get_last_lr()[0], " ".join(f"{k}={v:.3f}" for k, v in stats.items()),
                         time.time() - t0)
                wb.log({"loss": float(loss), "grad_norm": float(gn), **stats}, step=step)
            if vl is not None and (step % val_every == 0 or step == total):
                if eval_model is not None:     # judge the weights that are actually used for sampling
                    eval_model.load_state_dict(ema.state_dict(), strict=False)
                vloss = evaluate_loss(eval_model or model, vl, tcfg, dev, int(tcfg.val_batches))
                log.info("%s step %d val_loss %.4f%s", name, step, vloss, " (EMA)" if eval_model else "")
                wb.log({"val_loss": vloss}, step=step)
                if vloss < best_val:
                    best_val, bad_evals = vloss, 0
                    if bool(lcfg.save_best):
                        save_checkpoint(best_path, model, ema.state_dict(), step,
                                        {**(extra_ckpt or {}), "best_val_loss": vloss})
                        log.info("%s step %d new best val_loss %.4f -> %s", name, step, vloss, best_path.name)
                else:
                    bad_evals += 1
                    patience = lcfg.early_stop_patience
                    if patience is not None and bad_evals >= int(patience):
                        rep.note(f"{name}: early stop at step {step} ({bad_evals} validations without improvement)")
                        log.info("%s: early stop at step %d", name, step)
                        stop = True
            if step % ckpt_every == 0 or step == total or stop:
                save_checkpoint(ckpt_path, model, ema.state_dict(), step, extra_ckpt)
                if bool(lcfg.resume) and step < total and not stop:
                    _save_resume(resume_path, fingerprint, model, ema, opt, sched, scaler, step, best_val,
                                 bad_evals)
            if step >= total or stop:
                break
    if resume_path.exists():      # finished: a stale resume file must never restart a later, different run
        resume_path.unlink()
    rep.count(f"{name}_steps", step)
    rep.data[f"{name}_best_val_loss"] = best_val if best_val < float("inf") else None
    if best_path.exists() and bool(lcfg.save_best):
        rep.note(f"{name}: best-validation checkpoint {best_path.name} (val_loss {best_val:.4f})")

    # quick validity check with EMA weights (full S.U.N. gate is computed in `evaluate`)
    ema_model = copy.deepcopy(model)
    ema_model.load_state_dict(ema.state_dict(), strict=False)
    v = structural_validity(ema_model, int(tcfg.n_validity_samples), int(cfg.infer.sample_steps), dev,
                            float(cfg.infer.screen.min_dist), int(rcfg.max_nsites), cfg.infer.screen.lattice)
    rep.data[f"{name}_validity_check"] = v
    rep.note(f"{name} validity check (uncond, EMA): {v}")
    wb.finish()


def split_records(records, predicate):
    tr = [r for r in records if predicate(r) and r.get("split") == "train"]
    va = [r for r in records if predicate(r) and r.get("split") == "val"]
    return tr, va


def seed_np(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
