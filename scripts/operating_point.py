#!/usr/bin/env python
"""Accuracy-optimal operating point of already-trained models (no retraining).

For each run, additive log-probability offsets (b_JA, b_IM; b_TT = 0) are chosen on the VALIDATION
windows to maximise validation accuracy, then applied unchanged to the test windows. Test data is never
used for the choice. AUC is threshold-free and therefore identical at both operating points.

    python scripts/operating_point.py            -> results/tables/operating_point.csv
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
GRID = np.round(np.arange(-4.0, 1.01, 0.1), 2)


def metrics(y, p, logp_shift=None):
    lp = np.log(np.clip(p, 1e-9, 1))
    if logp_shift is not None:
        lp = lp + logp_shift
    yh = lp.argmax(1)
    return {"accuracy": accuracy_score(y, yh), "balanced_accuracy": balanced_accuracy_score(y, yh),
            "macro_f1": f1_score(y, yh, average="macro"),
            "recall_JA": float(((yh == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))}


def best_shift(y, p):
    lp = np.log(np.clip(p, 1e-9, 1))
    best, arg = -1, None
    for a in GRID:
        for b in GRID:
            acc = ((lp + [0, a, b]).argmax(1) == y).mean()
            if acc > best:
                best, arg = acc, np.array([0.0, a, b])
    return arg


rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "predictions.npz"))):
    rid = os.path.basename(os.path.dirname(f))
    name, proto, seed = rid.split("__")
    if name in ("majority",) or not os.path.exists(os.path.join(os.path.dirname(f), "metrics.json")):
        continue
    z = np.load(f, allow_pickle=True)
    s = best_shift(z["val_y"], z["val_prob"])
    auc = roc_auc_score(z["test_y"], z["test_prob"], multi_class="ovr", average="macro")
    for op, shift in (("balanced (default argmax)", None), ("accuracy-optimal (val-tuned)", s)):
        m = metrics(z["test_y"], z["test_prob"], shift)
        rows.append({"run_id": rid, "name": name, "protocol": proto, "seed": seed, "operating_point": op,
                     "shift_JA": None if shift is None else shift[1], "shift_IM": None if shift is None else shift[2],
                     "auc_macro_ovr": auc, **m})
d = pd.DataFrame(rows)
out = os.path.join(ROOT, "tables", "operating_point.csv")
d.to_csv(out, index=False)
d["family"] = d.protocol.str.replace(r"-f\d+$", "", regex=True)
print(d.groupby(["family", "name", "operating_point"])[["accuracy", "balanced_accuracy", "macro_f1", "recall_JA", "auc_macro_ovr"]]
      .mean().round(3).to_string())
