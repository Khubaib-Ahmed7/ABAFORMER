"""End-to-end run: config -> windows -> split -> normaliser -> model -> fit -> evaluate -> run dir.

Every run writes results/runs/<run_id>/ with config, provenance (git hash, device,
parameter count, wall-clock), per-epoch history, the split, normalisation stats, metrics at
window and session level, and test predictions (with session and child ids).

Crash safety: a finished run (metrics.json present) is skipped; an unfinished neural run resumes
from runs/<run_id>/state_last.pt, which is rewritten atomically after every epoch.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .cache import FrameCache
from .constants import MODALITY_COLS
from .data import NORMALIZERS, WindowBatches, WindowSpec, build_window_index, labelled_sessions
from .metrics import compute_metrics, session_aggregate
from .splits import (V1_NOTEBOOK_USERS, V1_RECOMMENDED_USERS, get_fold_split, p0_session_split, p0_user_split,
                     save_split, split_summary, user_overlap)
from .train import fit, predict
from .utils import count_params, get_device, load_paths, provenance, save_json, set_seed

# v1 defaults (Phase 0). Revision runs override via configs/base_revision.yaml.
DEFAULT = {
    "name": "v1",
    "protocol": "P0-session",
    "seed": 0,
    "window": {"T": 100, "stride": 100, "max_nan": 15, "min_valid_frac": None,
               "modalities": ["eye", "head", "skel"], "use_task_interval": False},
    "normalizer": "v1_minmax_skel",
    "velocity": False,
    "pad_to": None,
    "model": {"name": "v1", "d_model": 128, "nhead": 8, "num_layers": 3, "dim_feedforward": 256,
              "dropout": 0.1, "num_classes": 3, "pool": "mean", "head": "mlp"},
    "train": {"optimizer": "adamw", "lr": 1e-4, "weight_decay": 1e-4, "scheduler": "plateau",
              "plateau_factor": 0.5, "plateau_patience": 5, "epochs": 50, "batch_size": 64,
              "select_metric": "val_acc", "loss": "ce", "early_stop_patience": None},
    "device": "auto",
    "max_train_windows": None,   # smoke tests only
}

CLASSICAL = {"majority", "rf", "xgb"}


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def run_id(cfg) -> str:
    return f"{cfg['name']}__{cfg['protocol']}__seed{cfg['seed']}"


def make_split(protocol: str, sessions: pd.DataFrame, seed: int, splits_dir: str) -> dict:
    if protocol == "P0-session":
        return p0_session_split(sessions, seed)
    if protocol == "P0-session-v1orig":
        from .splits import p0_v1orig_split
        return p0_v1orig_split(sessions, os.path.join(splits_dir, "v1_original_dataset_split.json"))
    if protocol == "P0-user-v1nb":
        return p0_user_split(sessions, V1_NOTEBOOK_USERS, protocol)
    if protocol == "P0-user-recommended":
        return p0_user_split(sessions, V1_RECOMMENDED_USERS, protocol)
    if protocol.startswith(("P1-f", "P2-f")):
        return get_fold_split(protocol, sessions, splits_dir)
    raise ValueError(protocol)


def build_model(mcfg: dict, input_dim: int):
    kw = {k: v for k, v in mcfg.items() if k != "name"}
    name = mcfg["name"]
    if name == "v1":
        from .models.v1 import ABAFormerV1
        return ABAFormerV1(input_dim=input_dim, **kw)
    if name in ("lstm", "gru", "bilstm", "rnn"):
        from .models.baselines import RNNClassifier
        cell = "lstm" if name == "bilstm" else name
        return RNNClassifier(input_dim=input_dim, cell=cell, bidirectional=(name == "bilstm"), **kw)
    if name == "tcn":
        from .models.baselines import TCN
        return TCN(input_dim=input_dim, **kw)
    if name == "cnn1d":
        from .models.baselines import CNN1D
        return CNN1D(input_dim=input_dim, **kw)
    if name.startswith("abaformer"):
        from .models import abaformer  # Phase 2
        return abaformer.build(mcfg, input_dim)
    raise ValueError(name)


def _prepare(cfg, P, log):
    fc = FrameCache(P["cache_dir"])
    sessions = labelled_sessions(fc.manifest)
    w = cfg["window"]
    channels = sorted(c for m in w["modalities"] for c in MODALITY_COLS[m])
    spec = WindowSpec(T=w["T"], stride=w["stride"], max_nan=w.get("max_nan"), channels=channels,
                      use_task_interval=w["use_task_interval"], min_valid_frac=w.get("min_valid_frac"))
    win = build_window_index(fc, spec, verbose=False)
    if w.get("input_modalities"):  # same windows as the full model, only a subset of channels fed to the model
        channels = sorted(c for m in w["input_modalities"] for c in MODALITY_COLS[m])
    split = make_split(cfg["protocol"], sessions, cfg["seed"], os.path.join(P["results_dir"], "splits"))
    parts = {p: win[win.session_id.isin(split[p])].reset_index(drop=True) for p in ("train", "val", "test")}
    if cfg.get("max_train_windows"):
        n = cfg["max_train_windows"]
        parts = {p: d.sample(min(len(d), n if p == "train" else n // 4), random_state=0).reset_index(drop=True)
                 for p, d in parts.items()}
    log("split summary:\n" + split_summary(split, sessions, win).to_string())
    log(f"user overlap: {user_overlap(split, sessions)}")
    return fc, sessions, spec, win, split, parts, channels


def _evaluate_and_save(out_dir, res, part_probs, parts, log):
    preds = {}
    for part, p in part_probs.items():
        d = parts[part]
        y, s, u = d.y.to_numpy(), d.session_id.to_numpy(), d.user.to_numpy()
        res[f"{part}_window"] = compute_metrics(y, p)
        ps, ys, ids = session_aggregate(p, y, s)
        res[f"{part}_session"] = compute_metrics(ys, ps)
        preds.update({f"{part}_prob": p.astype(np.float32), f"{part}_y": y, f"{part}_sess": s, f"{part}_user": u,
                      f"{part}_sess_prob": ps.astype(np.float32), f"{part}_sess_y": ys, f"{part}_sess_id": ids})
    np.savez_compressed(os.path.join(out_dir, "predictions.npz"), **preds)
    save_json(res, os.path.join(out_dir, "metrics.json"))
    tw, ts = res["test_window"], res["test_session"]
    log(f"TEST window: acc {tw['accuracy']:.4f} | bal-acc {tw['balanced_accuracy']:.4f} | macro-F1 {tw['macro_f1']:.4f}"
        f" | AUC macro {tw['auc_macro_ovr']:.4f} micro {tw['auc_micro_ovr']:.4f} | majority {tw['majority_baseline_acc']:.4f}"
        f" | recall TT/JA/IM {tw['recall_TT']:.3f}/{tw['recall_JA']:.3f}/{tw['recall_IM']:.3f}")
    log(f"TEST session: acc {ts['accuracy']:.4f} | bal-acc {ts['balanced_accuracy']:.4f} | macro-F1 {ts['macro_f1']:.4f}")
    log(f"total {res['wall_clock_min']:.1f} min")


def run_experiment(over: dict, paths: dict | None = None, force: bool = False, verbose: bool = True,
                   stop_after_epochs: int | None = None) -> dict:
    cfg = merge(DEFAULT, over)
    if "model" in over:  # a model section replaces the v1 default instead of merging into it
        cfg["model"] = copy.deepcopy(over["model"])
    P = paths or load_paths()
    rid = run_id(cfg)
    out_dir = os.path.join(P["results_dir"], "runs", rid)
    if os.path.exists(os.path.join(out_dir, "metrics.json")) and not force:
        if verbose:
            print(f"[skip] {rid} already finished")
        with open(os.path.join(out_dir, "metrics.json")) as f:
            return json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "state_last.pt")
    if force and os.path.exists(state_path):
        os.remove(state_path)
    cfg_path = os.path.join(out_dir, "config.json")
    if os.path.exists(cfg_path) and os.path.exists(state_path):
        with open(cfg_path) as f:
            old = json.load(f)["config"]
        if json.dumps(old, sort_keys=True, default=str) != json.dumps(cfg, sort_keys=True, default=str):
            raise RuntimeError(f"{rid}: config differs from the partial run on disk; use force=True to restart")
    resuming = os.path.exists(state_path)
    log_f = open(os.path.join(out_dir, "train.log"), "a" if resuming else "w")

    def log(msg):
        if verbose:
            print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    t_start = time.time()
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    fc, sessions, spec, win, split, parts, channels = _prepare(cfg, P, log)
    save_split(split, os.path.join(out_dir, "split.json"))
    prov = provenance(device)
    name = cfg["model"]["name"]
    res = {"run_id": rid}

    if name in CLASSICAL:
        from .classical import cached_features, fit_predict_classical
        F = cached_features(fc, win, spec, verbose=verbose)
        pos = {p: np.searchsorted(win.row.to_numpy(), d.row.to_numpy()) for p, d in parts.items()}
        X = {p: np.asarray(F[pos[p]]) for p in parts}
        prov.update(n_params=None, run_id=rid, device="CPU (sklearn/xgboost)")
        save_json({"config": cfg, "provenance": prov}, cfg_path)
        log(f"{rid} | features {X['train'].shape[1]} | windows train/val/test "
            f"{len(X['train'])}/{len(X['val'])}/{len(X['test'])}")
        pv, pt, info = fit_predict_classical(name, X["train"], parts["train"].y.to_numpy(), X["val"],
                                             parts["val"].y.to_numpy(), X["test"], cfg["model"],
                                             cfg["train"]["loss"], cfg["seed"], log=log)
        res.update(info=info, n_params=None, device=prov["device"], git=prov["git"], best_epoch=None,
                   epochs_run=None, sec_per_epoch=None, wall_clock_min=(time.time() - t_start) / 60)
        _evaluate_and_save(out_dir, res, {"val": pv, "test": pt}, parts, log)
        log_f.close()
        return res

    norm = NORMALIZERS[cfg["normalizer"]](channels)
    norm_path = os.path.join(out_dir, "norm_stats.json")
    if resuming and os.path.exists(norm_path):
        with open(norm_path) as f:
            norm.load(json.load(f))
    else:
        norm.fit(fc.frames, parts["train"].row.to_numpy(), spec.T)
        save_json(norm.state(), norm_path)

    tc = cfg["train"]
    mk = lambda d, sh: WindowBatches(fc.frames, d, spec.T, norm, tc["batch_size"], shuffle=sh, seed=cfg["seed"],
                                     pad_to=cfg.get("pad_to"), velocity=cfg.get("velocity", False))
    train_b, val_b, test_b = mk(parts["train"], True), mk(parts["val"], False), mk(parts["test"], False)

    input_dim = cfg.get("pad_to") or (len(channels) + (len(MODALITY_COLS["skel"]) if cfg.get("velocity") else 0))
    set_seed(cfg["seed"])
    model = build_model(cfg["model"], input_dim)
    if hasattr(model, "set_norm_stats"):  # new ABAFormer recovers raw gaze vectors for the coupling stream
        model.set_norm_stats(norm.mean, norm.std)
    n_params = count_params(model)
    prov.update(n_params=n_params, run_id=rid)
    if not resuming:
        save_json({"config": cfg, "provenance": prov}, cfg_path)
    log(f"{rid} | device {prov['device']} | params {n_params:,} | input_dim {input_dim} | "
        f"windows train/val/test {len(parts['train'])}/{len(parts['val'])}/{len(parts['test'])}")

    class_counts = np.bincount(parts["train"].y, minlength=3).astype(np.float64)
    model, hist, best_epoch = fit(model, train_b, val_b, tc, device, class_counts, log=log, seed=cfg["seed"],
                                  state_path=state_path, stop_after_epochs=stop_after_epochs)
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(out_dir, "checkpoint_best.pt"))

    part_probs, extras = {}, {}
    for part, b in (("val", val_b), ("test", test_b)):
        out = predict(model, b, device, return_extras=True)
        part_probs[part] = out[0]
        if out[4]:
            extras[part] = out[4]
    if extras:  # e.g. gating weights of the new model
        np.savez_compressed(os.path.join(out_dir, "extras.npz"),
                            **{f"{p}_{k}": v for p, ex in extras.items() for k, v in ex.items()})
    res.update(best_epoch=best_epoch, epochs_run=len(hist), n_params=n_params,
               sec_per_epoch=float(np.mean([h["epoch_sec"] for h in hist])), device=prov["device"], git=prov["git"],
               wall_clock_min=(time.time() - t_start) / 60,
               train_minutes_total=float(np.sum([h["epoch_sec"] for h in hist])) / 60)
    _evaluate_and_save(out_dir, res, part_probs, parts, log)
    if os.path.exists(state_path):
        os.remove(state_path)  # finished: best weights live in checkpoint_best.pt
    log_f.close()
    return res


def collect_runs(results_dir: str, prefix: str = "") -> pd.DataFrame:
    """Flatten every finished run's metrics.json into one table."""
    rows = []
    rd = os.path.join(results_dir, "runs")
    for r in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
        f = os.path.join(rd, r, "metrics.json")
        if not r.startswith(prefix) or not os.path.exists(f):
            continue
        with open(f) as fh:
            m = json.load(fh)
        row = {k: m.get(k) for k in ("run_id", "best_epoch", "epochs_run", "n_params", "sec_per_epoch", "wall_clock_min")}
        name, proto, seed = r.split("__")
        row.update(name=name, protocol=proto, family=proto.split("-f")[0], seed=int(seed.replace("seed", "")))
        for lvl in ("test_window", "test_session", "val_window"):
            for k, v in m[lvl].items():
                if not isinstance(v, (list, str)):
                    row[f"{lvl}.{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def load_config(model: str, overrides: dict | None = None, base: str = "base_revision") -> dict:
    """configs/<base>.yaml  <-  configs/models/<model>.yaml  <-  overrides (dict)."""
    import yaml
    from .utils import PROJECT_DIR

    cdir = os.path.join(PROJECT_DIR, "configs")
    with open(os.path.join(cdir, f"{base}.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(cdir, "models", f"{model}.yaml")) as f:
        m = yaml.safe_load(f)
    if cfg.get("model", {}).get("name") not in (None, m.get("model", {}).get("name")):
        cfg.pop("model")  # another architecture than the base config: do not inherit its model options
    return merge(merge(cfg, m), overrides or {})


def expand_protocols(spec) -> list[str]:
    """'P1' -> P1-f0..P1-f4, 'P2' -> P2-f0..f4, explicit names pass through."""
    from .splits import N_FOLDS
    out = []
    for p in ([spec] if isinstance(spec, str) else spec):
        out += [f"{p}-f{k}" for k in range(N_FOLDS)] if p in ("P1", "P2") else [p]
    return out
