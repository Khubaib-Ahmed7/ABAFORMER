"""Classification metrics. AUC averaging is always named explicitly (macro = unweighted mean of
per-class one-vs-rest AUCs; micro = pooled over the binarised label matrix)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from sklearn.preprocessing import label_binarize

from .constants import CLASSES


def compute_metrics(y: np.ndarray, prob: np.ndarray, classes=CLASSES) -> dict:
    k = len(classes)
    pred = prob.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(k), zero_division=0)
    yb = label_binarize(y, classes=list(range(k)))
    auc_c = []
    for c in range(k):
        auc_c.append(roc_auc_score(yb[:, c], prob[:, c]) if 0 < yb[:, c].sum() < len(y) else np.nan)
    cm = confusion_matrix(y, pred, labels=range(k))
    maj = np.bincount(y, minlength=k).argmax()
    out = {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=range(k), zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", labels=range(k), zero_division=0),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "kappa": cohen_kappa_score(y, pred),
        "auc_macro_ovr": float(np.nanmean(auc_c)),
        "auc_micro_ovr": roc_auc_score(yb, prob, average="micro") if len(np.unique(y)) == k else np.nan,
        "majority_class": classes[maj],
        "majority_baseline_acc": float(np.mean(y == maj)),
        "confusion_matrix": cm.tolist(),
    }
    for c, name in enumerate(classes):
        out[f"precision_{name}"] = float(p[c])
        out[f"recall_{name}"] = float(r[c])
        out[f"f1_{name}"] = float(f[c])
        out[f"support_{name}"] = int(s[c])
        out[f"auc_{name}"] = float(auc_c[c])
    return {kk: (float(v) if isinstance(v, (np.floating, float)) else v) for kk, v in out.items()}


def session_aggregate(prob: np.ndarray, y: np.ndarray, sess: np.ndarray):
    """Session prediction = argmax of the mean window log-probability (geometric mean of probs)."""
    df = pd.DataFrame(np.log(np.clip(prob, 1e-8, 1)), columns=range(prob.shape[1]))
    df["sess"], df["y"] = sess, y
    g = df.groupby("sess")
    lp = g[list(range(prob.shape[1]))].mean()
    p = np.exp(lp.to_numpy())
    p /= p.sum(1, keepdims=True)
    return p, g["y"].first().to_numpy(), lp.index.to_numpy()


def per_class_table(m: dict, classes=CLASSES) -> pd.DataFrame:
    return pd.DataFrame({
        "precision": [m[f"precision_{c}"] for c in classes],
        "recall": [m[f"recall_{c}"] for c in classes],
        "f1": [m[f"f1_{c}"] for c in classes],
        "auc_ovr": [m[f"auc_{c}"] for c in classes],
        "support": [m[f"support_{c}"] for c in classes],
    }, index=classes)


HEADLINE = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "auc_macro_ovr", "auc_micro_ovr",
            "majority_baseline_acc", "recall_TT", "recall_JA", "recall_IM"]
