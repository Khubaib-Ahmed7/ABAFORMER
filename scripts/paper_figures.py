"""Figures of the manuscript (curves, ROC, confusion matrices, per-child accuracy, modality combinations).
Writes PDF + PNG to results/figures/paper. Needs the finished runs and scripts/aggregate.py.
Accuracy and AUC only. Fixed user-level and session-level splits, seed 0, unless stated otherwise."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score, roc_curve
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, ".."); sys.path[:0] = [H, os.path.join(ROOT, "src")]
from figures import SERIES, TEXT, TEXT2, CLASSES, SEQ, bars  # noqa: E402
RUNS, TAB = (os.path.join(ROOT, "results", d) for d in ("runs", "tables"))
OUT = os.path.join(ROOT, "results", "figures", "paper"); os.makedirs(OUT, exist_ok=True)
U, SS = "P0-user-v1nb", "P0-session-v1orig"
rd = lambda n, p: os.path.join(RUNS, f"{n}__{p}__seed0")

def save(fig, name):
    for e in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"{name}.{e}"), bbox_inches="tight")
    plt.close(fig)

EXP = [("user_all", "abaformer", U), ("session_all", "abaformer", SS), ("session_eye_skeleton", "mod_ES", SS),
       ("session_head_skeleton", "mod_HS", SS)]
for tag, n, p in EXP:
    h = pd.read_csv(os.path.join(rd(n, p), "history.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.1), gridspec_kw={"wspace": 0.28})
    for ax, k, yl in zip(axs, ("loss", "acc"), ("Loss", "Accuracy")):
        ax.plot(h.epoch, h["train_" + k], color=SERIES[0], lw=2, label=f"Training {yl.lower()}")
        ax.plot(h.epoch, h["val_" + k], color=SERIES[1], lw=2, label=f"Validation {yl.lower()}")
        ax.set_xlabel("Epoch"); ax.set_ylabel(yl); ax.legend(loc="upper right" if k == "loss" else "lower right", fontsize=8.5)
    axs[0].set_ylim(0.3, 0.9); axs[1].set_ylim(0.6, 1.0)
    save(fig, "curves_" + tag)
    z = np.load(os.path.join(rd(n, p), "predictions.npz")); y, P = z["test_y"], z["test_prob"]
    fig, ax = plt.subplots(figsize=(4.4, 4.2)); a = []
    for c in range(3):
        f, t, _ = roc_curve(y == c, P[:, c]); a.append(roc_auc_score(y == c, P[:, c]))
        ax.plot(f, t, color=SERIES[c], lw=2, label=f"{CLASSES[c]} (AUC = {a[-1]:.3f})")
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1.005), xlabel="False positive rate", ylabel="True positive rate", aspect="equal")
    ax.legend(loc="lower right", fontsize=9, title=f"Macro-AUC = {np.mean(a):.3f}", title_fontsize=9); save(fig, "roc_" + tag)
    print(tag, np.round(a, 4), round(np.mean(a), 4))

# heat maps
def auc(n, p):
    z = np.load(os.path.join(rd(n, p), "predictions.npz")); return [roc_auc_score(z["test_y"] == c, z["test_prob"][:, c]) for c in range(3)]
full = np.array(auc("abaformer", SS)); D = np.array([np.array(auc(m, SS)) - full for m in ("mod_ES", "mod_HS", "mod_EH")])
L = np.array([auc("abaformer", U), full, auc("mod_ES", SS), auc("mod_HS", SS), auc("mod_EH", SS)])
print(D.round(4)); print(L.round(4))
def heat(M, rows, name, cmap, vmin, vmax, fmt, dark):
    fig, ax = plt.subplots(figsize=(4.6, 0.62 * len(rows) + 0.9))
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto"); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(3): ax.text(j, i, format(M[i, j], fmt).replace("-0.000", "0.000").replace("+0.000", "0.000"), ha="center", va="center", fontsize=10.5, color="white" if dark(M[i, j]) else TEXT)
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); save(fig, name)
heat(D, ["Without head", "Without eye gaze", "Without skeleton"], "heatmap_modality_delta", SEQ.reversed(), -0.13, 0.0, "+.3f", lambda v: v < -0.06)
heat(L, ["User-level (all)", "Session-level (all)", "Eye + skeleton", "Head + skeleton", "Eye + head"], "heatmap_perclass_auc", SEQ, 0.6, 1.0, ".3f", lambda v: v > 0.8)

# every stream combination, macro-AUC, unseen children (streams removed at test time)
sr = pd.read_csv(os.path.join(TAB, "modality_testtime_removal_P1_runs.csv")); g = sr[sr.run.str.contains("seed0")].groupby("subset")["window.auc_macro_ovr"]
o = ["E", "H", "E+H", "S", "H+S", "E+S", "E+H+S"]; m, s = g.mean()[o].values, g.std()[o].values
fig, ax = plt.subplots(figsize=(6.6, 2.9)); x = np.arange(7)
ax.bar(x, m, 0.62, color=SERIES[0], yerr=s, error_kw=dict(ecolor=TEXT2, lw=1, capsize=3)); ax.grid(axis="x", visible=False)
for i in range(7): ax.text(i, m[i] + s[i] + 0.012, f"{m[i]:.3f}", ha="center", fontsize=9, color=TEXT)
ax.set_xticks(x); ax.set_xticklabels(["Eye", "Head", "Eye+Head", "Skeleton", "Head+\nSkeleton", "Eye+\nSkeleton", "All"]); ax.set_ylim(0, 1); ax.set_ylabel("Macro-AUC")
save(fig, "modality_combinations")

# accuracy per unseen child, accuracy-tuned decision rule (offsets chosen on validation data by operating_point.py)
op = pd.read_csv(os.path.join(TAB, "operating_point.csv")); op = op[op.shift_JA.notna()].set_index("run_id")
names = [("rf", "Random\nForest"), ("xgb", "XGBoost"), ("lstm3", "LSTM"), ("tcn", "TCN"), ("v1", "Single-\nencoder"), ("abaformer", "ABAFormer")]
fig, ax = plt.subplots(figsize=(6.6, 3.0)); rng = np.random.default_rng(0)
for i, (n, _) in enumerate(names):
    v = []
    for k in range(5):
        z = np.load(os.path.join(RUNS, f"{n}__P1-f{k}__seed0", "predictions.npz")); r = op.loc[f"{n}__P1-f{k}__seed0"]
        ok = (np.log(np.clip(z["test_prob"], 1e-9, 1)) + [0, r.shift_JA, r.shift_IM]).argmax(1) == z["test_y"]; assert abs(ok.mean() - r.accuracy) < 2e-3, (n, k, ok.mean(), r.accuracy)
        v += [ok[z["test_user"] == u].mean() for u in np.unique(z["test_user"])]
    v = np.array(v); q = np.percentile(v, [25, 50, 75]); print(n, len(v), q.round(4), v.min().round(3))
    ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=13, color=SERIES[0], alpha=0.45, lw=0); ax.plot([i - 0.27, i + 0.27], [q[1]] * 2, color=TEXT, lw=2.2)
ax.set_xticks(range(len(names))); ax.set_xticklabels([b for _, b in names]); ax.set_ylabel("Accuracy per child"); ax.set_ylim(0.4, 1.0); ax.grid(axis="x", visible=False)
save(fig, "per_child")

# confusion matrices of ABAFormer on the two fixed splits (argmax, before the threshold adjustment)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"wspace": 0.22})
for ax, p, ttl in zip(axs, (U, SS), ("User-level split", "Session-level split")):
    z = np.load(os.path.join(rd("abaformer", p), "predictions.npz")); y, h = z["test_y"], z["test_prob"].argmax(1)
    cm = np.array([[np.mean(h[y == a] == b) for b in range(3)] for a in range(3)]); print(p, cm.round(3).tolist())
    ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1); ax.grid(False)
    for a in range(3):
        for b in range(3): ax.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center", fontsize=12, fontweight="bold" if a == b else "normal", color="white" if cm[a, b] > 0.55 else TEXT)
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Predicted task"); ax.set_ylabel("True task"); ax.set_title(ttl, fontsize=11, fontweight="bold", color=TEXT)
save(fig, "confusion_matrices")
