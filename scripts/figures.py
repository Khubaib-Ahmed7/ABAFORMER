#!/usr/bin/env python
"""Phase 5 figures (PNG + PDF) from finished runs only. Run scripts/aggregate.py first.

    python scripts/figures.py
Colours: validated categorical palette (slot order fixed: blue, orange, aqua, yellow), single-hue sequential map
for confusion matrices. Error bars = std over folds x seeds unless stated otherwise.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abaformer.metrics import compute_metrics  # noqa: E402
from abaformer.utils import load_paths  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2f9", "#7fb2ee", "#257de0", "#0f4a8f"])
CLASSES = ["TT", "JA", "IM"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, F, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(F, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def bars(ax, labels, series, names, ylabel):
    """Grouped bars: series = list of (mean array, std array)."""
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    for k, ((m, s), n) in enumerate(zip(series, names)):
        ax.bar(x + (k - (len(series) - 1) / 2) * w, m, w * 0.92, yerr=s, color=SERIES[k], label=n,
               error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": TEXT2}, edgecolor="white", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


if __name__ == "__main__":
    P = load_paths()
    R, T = P["results_dir"], os.path.join(P["results_dir"], "tables")
    F = os.path.join(R, "figures")
    os.makedirs(F, exist_ok=True)
    df = pd.read_csv(os.path.join(T, "all_runs.csv"))

    # 1. modality combinations: macro-F1 and macro-AUC (Reviewer 2), retrain (E3-i) and test-time removal (E3-ii)
    order = ["E", "H", "S", "EH", "ES", "HS", "EHS"]
    lab = ["E", "H", "S", "E+H", "E+S", "H+S", "E+H+S"]
    p1 = df[df.family == "P1"]
    get = lambda n, c: (p1[p1.name == n][c].mean(), p1[p1.name == n][c].std())
    rt = [("abaformer" if s == "EHS" else f"mod_{s}") for s in order]
    if all((p1.name == n).any() for n in rt):
        fig, ax = plt.subplots(figsize=(7, 2.8))
        f1 = [get(n, "test_window.macro_f1") for n in rt]
        auc = [get(n, "test_window.auc_macro_ovr") for n in rt]
        bars(ax, lab, [(np.array([a for a, _ in f1]), np.array([b for _, b in f1])),
                       (np.array([a for a, _ in auc]), np.array([b for _, b in auc]))], ["Macro-F1", "Macro-AUC (OvR)"],
             "Score (test windows)")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Streams available (E = eye gaze, H = head gaze, S = skeleton); model retrained per subset")
        ax.legend(ncol=2, loc="upper left")
        save(fig, F, "modality_combinations_retrain_P1")
    tr = os.path.join(T, "modality_testtime_removal_P1_runs.csv")
    if os.path.exists(tr):
        sr = pd.read_csv(tr)
        g = sr.groupby("subset")
        lab2 = ["E", "H", "S", "E+H", "E+S", "H+S", "E+H+S"]
        fig, ax = plt.subplots(figsize=(7, 2.8))
        bars(ax, lab2, [(g["window.macro_f1"].mean()[lab2].values, g["window.macro_f1"].std()[lab2].values),
                        (g["window.auc_macro_ovr"].mean()[lab2].values, g["window.auc_macro_ovr"].std()[lab2].values)],
             ["Macro-F1", "Macro-AUC (OvR)"], "Score (test windows)")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Streams kept at test time (one full model, identical capacity and input dimensionality)")
        ax.legend(ncol=2, loc="upper left")
        save(fig, F, "modality_combinations_testtime_P1")

    # 2. confusion matrices + ROC from pooled out-of-fold predictions (seed 0)
    for fam in ("P1", "P2"):
        for name in ("abaformer", "v1"):
            parts = [os.path.join(R, "runs", f"{name}__{fam}-f{k}__seed0", "predictions.npz") for k in range(5)]
            if not all(os.path.exists(p) for p in parts):
                continue
            z = [np.load(p) for p in parts]
            y, pr = np.concatenate([q["test_y"] for q in z]), np.concatenate([q["test_prob"] for q in z])
            sy, sp = np.concatenate([q["test_sess_y"] for q in z]), np.concatenate([q["test_sess_prob"] for q in z])
            fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.3), gridspec_kw={"wspace": 0.45})
            for ax, (yy, pp, ttl) in zip(axs[:2], ((y, pr, "windows"), (sy, sp, "sessions"))):
                cm = np.array(compute_metrics(yy, pp)["confusion_matrix"], float)
                cmn = cm / cm.sum(1, keepdims=True)
                ax.imshow(cmn, cmap=SEQ, vmin=0, vmax=1)
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                                color="white" if cmn[i, j] > 0.55 else TEXT)
                ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
                ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
                ax.set_title(f"Row-normalised, test {ttl}", fontsize=9, color=TEXT)
            from sklearn.metrics import roc_curve, roc_auc_score
            ax = axs[2]
            for c in range(3):
                fpr, tpr, _ = roc_curve(y == c, pr[:, c])
                ax.plot(fpr, tpr, color=SERIES[c], lw=2, label=f"{CLASSES[c]} vs rest (AUC {roc_auc_score(y == c, pr[:, c]):.3f})")
            ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls="--")
            ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            ax.set_title("One-vs-rest ROC, test windows", fontsize=9, color=TEXT); ax.legend(loc="lower right", fontsize=7.5)
            fig.suptitle(f"{'ABAFormer (cross-stream)' if name == 'abaformer' else 'ABAFormer v1'} - {fam} "
                         f"({'unseen children' if fam == 'P1' else 'session-level'}), pooled out-of-fold, seed 0",
                         fontsize=9.5, color=TEXT)
            save(fig, F, f"cm_roc_{name}_{fam}")

    # 3. gating weights per class
    al = []
    for f in sorted(glob.glob(os.path.join(R, "runs", "abaformer__P1-f*__seed*", "extras.npz"))):
        e = np.load(f)
        pz = np.load(f.replace("extras.npz", "predictions.npz"))
        al.append(pd.DataFrame(e["test_alpha"], columns=["eye", "head", "skel", "coupling"][:e["test_alpha"].shape[1]])
                  .assign(y=pz["test_y"], run=os.path.basename(os.path.dirname(f))))
    if al:
        a = pd.concat(al)
        per_run = a.groupby(["run", "y"]).mean()
        m, s = per_run.groupby("y").mean(), per_run.groupby("y").std()
        fig, ax = plt.subplots(figsize=(5.5, 2.8))
        bars(ax, CLASSES, [(m[c].values, s[c].values) for c in m.columns],
             ["Eye gaze", "Head gaze", "Skeleton", "Gaze-head coupling"][:len(m.columns)], "Mean gate weight α")
        ax.set_xlabel("True class (test windows, P1)")
        ax.legend(ncol=2, fontsize=7.5, loc="upper left")
        ax.set_ylim(0, max(0.6, float((m + s).values.max()) + 0.1))
        save(fig, F, "gating_alpha_per_class_P1")

    # 4. per-child performance on P1 (unseen children)
    rows = []
    for name in ("majority", "rf", "lstm3", "tcn", "v1", "v1cap", "abaformer"):
        for k in range(5):
            f = os.path.join(R, "runs", f"{name}__P1-f{k}__seed0", "predictions.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            for u in np.unique(z["test_user"]):
                i = z["test_user"] == u
                mm = compute_metrics(z["test_y"][i], z["test_prob"][i])
                rows.append({"model": name, "user": int(u), "accuracy": mm["accuracy"], "macro_f1": mm["macro_f1"],
                             "n_windows": int(i.sum())})
    if rows:
        pu = pd.DataFrame(rows)
        pu.to_csv(os.path.join(T, "per_child_P1_seed0.csv"), index=False)
        models = [m for m in ("majority", "rf", "lstm3", "tcn", "v1", "v1cap", "abaformer") if m in set(pu.model)]
        fig, axs = plt.subplots(1, 2, figsize=(9, 3))
        rng = np.random.default_rng(0)
        for ax, met in zip(axs, ("accuracy", "macro_f1")):
            for i, mname in enumerate(models):
                v = pu[pu.model == mname][met].values
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=10, color=SERIES[0], alpha=0.55, linewidths=0)
                ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=TEXT, lw=2)
            ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=30, ha="right")
            ax.set_ylabel(f"Per-child {met.replace('_', '-')}"); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
        fig.suptitle("Generalisation to unseen children (P1, one dot per test child, bar = median)", fontsize=9.5)
        save(fig, F, "per_child_P1")

    # 5. window sweep (validation)
    ws = df[(df.family == "P1") & (df.name.str.startswith("win_") | (df.name == "abaformer"))].copy()
    ws = ws[ws.protocol.isin(["P1-f0", "P1-f1", "P1-f2"]) & (ws.seed == 0)]
    if ws.name.str.startswith("win_").any():
        ws["T"] = ws.name.map(lambda n: 100 if n == "abaformer" else int(n.split("_")[1][1:]))
        ws["stride"] = ws.name.map(lambda n: 100 if n == "abaformer" else int(n.split("_")[2][1:]))
        ws["overlap"] = np.where(ws.stride == ws["T"], "stride = T", "stride = T/2")
        fig, ax = plt.subplots(figsize=(5, 2.8))
        for k, (o, d) in enumerate(ws.groupby("overlap")):
            g = d.groupby("T")["val_window.macro_f1"]
            ax.errorbar(g.mean().index / 25.0, g.mean().values, g.std().values, color=SERIES[k], lw=2, marker="o",
                        ms=5, capsize=2, label=o)
        ax.set_xlabel("Window length (s, at ~25 fps)"); ax.set_ylabel("Validation macro-F1")
        ax.set_title("Window design (P1 folds 0-2, validation only)", fontsize=9)
        ax.legend()
        save(fig, F, "window_sweep_P1")
