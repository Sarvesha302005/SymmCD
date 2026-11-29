"""Shared training loop: AdamW, cosine LR with warmup, grad clipping, EMA, periodic val + ckpt."""
from __future__ import annotations

import copy
import math
import time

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
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}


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
    dev = resolve_device(tcfg.device)
    model.to(dev).train()
    if not train_records:
        raise RuntimeError(f"{name}: no training records")
    tl = make_loader(train_records, cfg, use_cathode_conds, True, int(rcfg.batch_size))
    vl = make_loader(val_records, cfg, use_cathode_conds, False, int(rcfg.batch_size)) if val_records else None
    opt = torch.optim.AdamW(model.parameters(), lr=float(rcfg.lr), weight_decay=float(tcfg.weight_decay))
    total = int(rcfg.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_with_warmup(s, int(rcfg.warmup_steps), total, float(tcfg.min_lr_ratio)))
    ema = EMA(model, float(tcfg.ema_decay))
    use_amp = bool(tcfg.amp) and dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    wb = WandbLogger(cfg, name)
    step, t0, best_val = 0, time.time(), float("inf")
    rep.count(f"{name}_train_rows", len(train_records))
    rep.count(f"{name}_val_rows", len(val_records))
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
            if step % int(tcfg.log_every) == 0 or step == 1 or step == total:
                log.info("%s step %d/%d loss %.4f gn %.2f lr %.2e | %s | %.1fs", name, step, total, float(loss),
                         float(gn), sched.get_last_lr()[0], " ".join(f"{k}={v:.3f}" for k, v in stats.items()),
                         time.time() - t0)
                wb.log({"loss": float(loss), "grad_norm": float(gn), **stats}, step=step)
            if vl is not None and (step % int(tcfg.val_every) == 0 or step == total):
                vloss = evaluate_loss(model, vl, tcfg, dev, int(tcfg.val_batches))
                log.info("%s step %d val_loss %.4f", name, step, vloss)
                wb.log({"val_loss": vloss}, step=step)
                best_val = min(best_val, vloss)
            if step % int(tcfg.ckpt_every) == 0 or step == total:
                save_checkpoint(ckpt_path, model, ema.state_dict(), step, extra_ckpt)
            if step >= total:
                break
    rep.count(f"{name}_steps", step)
    rep.data[f"{name}_best_val_loss"] = best_val if best_val < float("inf") else None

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
