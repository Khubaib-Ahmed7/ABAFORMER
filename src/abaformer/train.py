"""Generic training / prediction loop. Model selection only ever looks at validation data.

Crash-safe: after every epoch the full training state (model, optimiser, scheduler, best
checkpoint, early-stopping counter, history) is written atomically to `state_path`. Calling
fit() again with the same state_path resumes from the next epoch. Batch order and dropout
masks are seeded from (seed, epoch), so a resumed run follows the same trajectory as an
uninterrupted one (up to GPU non-determinism).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import compute_metrics


def _forward(model, x, mask):
    return model(x, mask) if getattr(model, "uses_mask", False) else model(x)


@torch.no_grad()
def predict(model, batches, device, return_extras: bool = False):
    model.eval()
    probs, ys, ss, extras, loss_sum = [], [], [], [], 0.0
    for x, mask, y, s in batches:
        out = _forward(model, x.to(device, non_blocking=True), mask.to(device, non_blocking=True))
        if isinstance(out, tuple):  # models may return (logits, extras_dict)
            out, ex = out
            if return_extras:
                extras.append({k: v.detach().cpu().numpy() for k, v in ex.items()})
        logits = out.float()
        loss_sum += F.cross_entropy(logits, y.to(device), reduction="sum").item()
        probs.append(torch.softmax(logits, 1).cpu().numpy())
        ys.append(y.numpy())
        ss.append(s.numpy())
    probs, ys, ss = np.concatenate(probs), np.concatenate(ys), np.concatenate(ss)
    if return_extras:
        ex = {k: np.concatenate([e[k] for e in extras]) for k in extras[0]} if extras else {}
        return probs, ys, ss, loss_sum / max(len(ys), 1), ex
    return probs, ys, ss, loss_sum / max(len(ys), 1)


def make_optimizer(model, cfg):
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-2))


def make_scheduler(opt, cfg):
    s = cfg.get("scheduler", "none")
    if s == "plateau":
        mode = "min" if cfg["select_metric"] == "val_loss" else "max"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode=mode, factor=cfg.get("plateau_factor", 0.5),
                                                          patience=cfg.get("plateau_patience", 5))
    if s == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    return None


class Loss(nn.Module):
    """ce | ce_invsqrt (class weights sqrt(N/(K n_c))) | logit_adj (Menon et al. 2021, tau * log prior
    added to the logits during training only) | focal (gamma, inverse-sqrt alpha)."""

    def __init__(self, kind: str, class_counts: np.ndarray, tau: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.kind, self.gamma = kind, gamma
        cc = torch.tensor(class_counts, dtype=torch.float32)
        prior = cc / cc.sum()
        self.register_buffer("w", torch.sqrt(cc.sum() / (len(cc) * cc)))
        self.register_buffer("log_prior_tau", tau * torch.log(prior))
        if kind not in {"ce", "ce_invsqrt", "logit_adj", "focal"}:
            raise ValueError(kind)

    def forward(self, logits, y):
        if self.kind == "ce":
            return F.cross_entropy(logits, y)
        if self.kind == "ce_invsqrt":
            return F.cross_entropy(logits, y, weight=self.w)
        if self.kind == "logit_adj":
            return F.cross_entropy(logits + self.log_prior_tau, y)
        logp = F.log_softmax(logits, 1)
        lp_y = logp.gather(1, y[:, None]).squeeze(1)
        return (-(self.w[y]) * (1 - lp_y.exp()) ** self.gamma * lp_y).mean()


def make_loss(cfg, class_counts: np.ndarray, device):
    return Loss(cfg.get("loss", "ce"), class_counts, tau=cfg.get("la_tau", 1.0),
                gamma=cfg.get("focal_gamma", 2.0)).to(device)


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(model, train_batches, val_batches, cfg, device, class_counts, log=print, seed: int = 0,
        state_path: str | None = None, stop_after_epochs: int | None = None):
    """Returns (best_model, history list, best_epoch). Selection metric from cfg['select_metric']:
    val_loss (min) | val_acc | val_macro_f1 | val_bal_acc (max).
    stop_after_epochs: debugging aid that simulates a crash after N epochs of this call."""
    model.to(device)
    opt = make_optimizer(model, cfg)
    sched = make_scheduler(opt, cfg)
    crit = make_loss(cfg, class_counts, device)
    sel = cfg["select_metric"]
    better = (lambda a, b: a < b) if sel == "val_loss" else (lambda a, b: a > b)
    best_val, best_state, best_epoch, hist, bad, start = None, None, -1, [], 0, 0
    patience = cfg.get("early_stop_patience")

    if state_path and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if sched is not None and st["sched"] is not None:
            sched.load_state_dict(st["sched"])
        best_val, best_state, best_epoch = st["best_val"], st["best_state"], st["best_epoch"]
        hist, bad, start = st["hist"], st["bad"], st["epoch"]
        log(f"resumed from epoch {start} (best {best_epoch}, {sel}={best_val:.4f})")
        if st.get("done"):
            model.load_state_dict(best_state)
            return model, hist, best_epoch

    done_this_call = 0
    for ep in range(start, cfg["epochs"]):
        t0 = time.time()
        torch.manual_seed(seed * 100_003 + ep)
        train_batches.set_epoch(ep)
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, mask, y, _ in train_batches:
            x, mask, y = x.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = _forward(model, x, mask)
            logits = out[0] if isinstance(out, tuple) else out
            loss = crit(logits, y)
            loss.backward()
            if cfg.get("grad_clip"):
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
        t_train = time.time() - t0
        pv, yv, _, vloss = predict(model, val_batches, device)
        mv = compute_metrics(yv, pv)
        rec = {"epoch": ep + 1, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vloss,
               "val_acc": mv["accuracy"], "val_macro_f1": mv["macro_f1"], "val_bal_acc": mv["balanced_accuracy"],
               "val_auc_macro": mv["auc_macro_ovr"], "lr": opt.param_groups[0]["lr"],
               "epoch_sec": time.time() - t0, "train_sec": t_train}
        hist.append(rec)
        cur = rec[sel]
        if sched is not None:
            sched.step(cur) if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau) else sched.step()
        if best_val is None or better(cur, best_val):
            best_val, best_epoch, bad = cur, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        log(f"ep {ep+1:3d} | train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} | val loss {vloss:.4f} "
            f"acc {rec['val_acc']:.4f} mF1 {rec['val_macro_f1']:.4f} AUC {rec['val_auc_macro']:.4f} | "
            f"{rec['epoch_sec']:.0f}s{' *' if best_epoch == ep + 1 else ''}")
        stop = bool(patience and bad >= patience)
        if state_path:
            _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                          "sched": sched.state_dict() if sched is not None else None,
                          "best_val": best_val, "best_state": best_state, "best_epoch": best_epoch,
                          "hist": hist, "bad": bad, "epoch": ep + 1,
                          "done": stop or ep + 1 == cfg["epochs"]}, state_path)
        if stop:
            log(f"early stop at epoch {ep+1} (best {best_epoch})")
            break
        done_this_call += 1
        if stop_after_epochs and done_this_call >= stop_after_epochs:
            raise KeyboardInterrupt(f"simulated interruption after epoch {ep+1}")
    model.load_state_dict(best_state)
    return model, hist, best_epoch
