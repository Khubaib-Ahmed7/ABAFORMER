"""Shared figure helpers (Okabe-Ito colour-blind-safe palette)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .constants import CLASSES

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
CLASS_COLORS = dict(zip(CLASSES, OKABE_ITO[:3]))

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


def plot_confusion(cm, ax=None, normalize=True, title="", classes=CLASSES):
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(1, keepdims=True).clip(min=1) if normalize else cm
    ax = ax or plt.gca()
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    for i in range(len(classes)):
        for j in range(len(classes)):
            txt = f"{shown[i, j]:.2f}\n({int(cm[i, j])})" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if shown[i, j] > (0.6 if normalize else shown.max() * 0.6) else "black")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    return im


def plot_roc(y, prob, ax=None, title="", classes=CLASSES):
    ax = ax or plt.gca()
    from sklearn.metrics import roc_auc_score
    for c, name in enumerate(classes):
        yb = (y == c).astype(int)
        fpr, tpr, _ = roc_curve(yb, prob[:, c])
        ax.plot(fpr, tpr, color=CLASS_COLORS[name], lw=1.8, label=f"{name} (AUC {roc_auc_score(yb, prob[:, c]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)


def plot_history(hist, axes=None, title=""):
    axes = axes if axes is not None else plt.subplots(1, 3, figsize=(13, 3.2))[1]
    e = hist["epoch"]
    axes[0].plot(e, hist["train_loss"], label="train", color=OKABE_ITO[0])
    axes[0].plot(e, hist["val_loss"], label="val", color=OKABE_ITO[1])
    axes[0].set_title(f"{title} loss")
    axes[1].plot(e, hist["train_acc"], label="train acc", color=OKABE_ITO[0])
    axes[1].plot(e, hist["val_acc"], label="val acc", color=OKABE_ITO[1])
    axes[1].set_title("accuracy")
    axes[2].plot(e, hist["val_macro_f1"], label="val macro-F1", color=OKABE_ITO[2])
    axes[2].plot(e, hist["val_auc_macro"], label="val macro-AUC", color=OKABE_ITO[3])
    axes[2].set_title("val macro-F1 / macro-AUC")
    for a in axes:
        a.set_xlabel("epoch")
        a.legend(fontsize=8)
    return axes
