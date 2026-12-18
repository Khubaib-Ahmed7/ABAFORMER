"""Classical baselines on handcrafted per-window statistics (mirrors Saha et al. [25]).

Features per channel (36): mean, std, min, max, range, mean |first difference|  -> 216
plus per-stream valid-frame fraction (eye, head, skeleton)                       ->   3
NaN-aware; computed once per window spec and cached as float32 next to the window index.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from .constants import CHANNEL_NAMES
from .data import STREAMS, gather
from .constants import MODALITY_COLS

FEATS = ["mean", "std", "min", "max", "range", "mabsdiff"]


def feature_names(channels):
    return [f"{CHANNEL_NAMES[c]}_{f}" for f in FEATS for c in channels] + [f"valid_{s}" for s in STREAMS]


def window_features(frames, rows, T, channels, chunk=4096) -> np.ndarray:
    out = []
    ch = list(channels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN feature, trees handle it
        for i in range(0, len(rows), chunk):
            x = gather(frames, rows[i:i + chunk], T, ch)
            mn, mx = np.nanmin(x, 1), np.nanmax(x, 1)
            f = [np.nanmean(x, 1), np.nanstd(x, 1), mn, mx, mx - mn, np.nanmean(np.abs(np.diff(x, axis=1)), 1)]
            valid = [(~np.isnan(x[..., [ch.index(c) for c in MODALITY_COLS[s]]]).any(-1)).mean(1, keepdims=True)
                     if all(c in ch for c in MODALITY_COLS[s]) else np.zeros((len(x), 1)) for s in STREAMS]
            out.append(np.concatenate(f + valid, 1).astype(np.float32))
    return np.concatenate(out)


def cached_features(fc, win: pd.DataFrame, spec, verbose=True) -> np.ndarray:
    path = os.path.join(fc.cache_dir, "index", f"features_{spec.key()}.npy")
    if os.path.exists(path):
        F = np.load(path, mmap_mode="r")
        if len(F) == len(win):
            return F
    if verbose:
        print(f"computing handcrafted features for {len(win):,} windows ...", flush=True)
    F = window_features(fc.frames, win.row.to_numpy(np.int64), spec.T, spec.channels)
    tmp = f"{path[:-4]}.{os.getpid()}.tmp.npy"
    np.save(tmp, F)
    os.replace(tmp, path)  # atomic for parallel workers
    return np.load(path, mmap_mode="r")


def sample_weights(y: np.ndarray, kind: str) -> np.ndarray | None:
    """Same imbalance policy as the neural models: anything but plain 'ce' uses inverse-sqrt class weights."""
    if kind == "ce":
        return None
    cc = np.bincount(y, minlength=3).astype(float)
    w = np.sqrt(cc.sum() / (3 * cc))
    return w[y]


def fit_predict_classical(name: str, Xtr, ytr, Xva, yva, Xte, mcfg: dict, loss_kind: str, seed: int, log=print):
    """Returns (val_prob, test_prob, info). Hyper-parameters chosen on validation macro-F1 only."""
    from sklearn.metrics import f1_score

    sw = sample_weights(ytr, loss_kind)
    if name == "majority":
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        p = np.zeros(3)
        p[prior.argmax()] = 1.0
        return np.tile(p, (len(Xva), 1)), np.tile(p, (len(Xte), 1)), {"prior": prior.tolist()}

    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        best = None
        for leaf in mcfg.get("min_samples_leaf_grid", [5, 20]):
            m = RandomForestClassifier(n_estimators=mcfg.get("n_estimators", 300), min_samples_leaf=leaf,
                                       max_features="sqrt", max_depth=mcfg.get("max_depth", 24), n_jobs=-1,
                                       random_state=seed)
            m.fit(Xtr, ytr, sample_weight=sw)
            pv = m.predict_proba(Xva)
            f1 = f1_score(yva, pv.argmax(1), average="macro")
            log(f"  rf min_samples_leaf={leaf}: val macro-F1 {f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, leaf, pv, m.predict_proba(Xte))
            del m
        return best[2], best[3], {"min_samples_leaf": best[1], "val_macro_f1": best[0]}

    if name == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=mcfg.get("n_estimators", 1000), max_depth=mcfg.get("max_depth", 6),
                          learning_rate=mcfg.get("lr", 0.1), subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", objective="multi:softprob", eval_metric="mlogloss",
                          early_stopping_rounds=50, random_state=seed, n_jobs=-1)
        m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)], verbose=False)
        log(f"  xgb best_iteration {m.best_iteration} (early stopping on val mlogloss)")
        return m.predict_proba(Xva), m.predict_proba(Xte), {"best_iteration": int(m.best_iteration)}
    raise ValueError(name)
