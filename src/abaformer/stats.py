"""Phase 4 statistics. Windows are not independent, so every resampling is over clusters (children for P1,
sessions for P2), never over windows.

- cluster_bootstrap_ci        95% percentile CI of a metric, resampling clusters with replacement
- paired_cluster_bootstrap    CI of metric(A) - metric(B) on the same test items (same cluster resamples)
- wilcoxon_folds              Wilcoxon signed-rank over paired (fold, seed) results
- nadeau_bengio               corrected resampled t-test (Nadeau & Bengio 2003) for k-fold x r-repeat results
- mcnemar_sessions            exact/continuity McNemar on paired session-level correctness
- delong_auc                  DeLong test for two correlated AUCs (one-vs-rest per class)
- holm                        Holm-Bonferroni adjusted p-values
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

METRICS = {
    "accuracy": lambda y, p: float((p.argmax(1) == y).mean()),
    "balanced_accuracy": lambda y, p: float(balanced_accuracy_score(y, p.argmax(1))),
    "macro_f1": lambda y, p: float(f1_score(y, p.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0)),
    "auc_macro_ovr": lambda y, p: _auc_macro(y, p),
}


def _auc_macro(y, p):
    aucs = [roc_auc_score(y == c, p[:, c]) for c in range(p.shape[1]) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(aucs)) if aucs else float("nan")


def _cluster_index(clusters):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.nonzero(inv == k)[0] for k in range(len(uniq))]
    return members


def _resample(members, rng):
    pick = rng.integers(0, len(members), len(members))
    return np.concatenate([members[k] for k in pick])


def cluster_bootstrap_ci(y, prob, clusters, metric="macro_f1", n_boot=2000, seed=0, alpha=0.05):
    f = METRICS[metric]
    members, rng = _cluster_index(clusters), np.random.default_rng(seed)
    vals = np.array([f(y[i], prob[i]) for i in (_resample(members, rng) for _ in range(n_boot))])
    vals = vals[np.isfinite(vals)]
    return {"point": f(y, prob), "lo": float(np.quantile(vals, alpha / 2)), "hi": float(np.quantile(vals, 1 - alpha / 2)),
            "n_clusters": len(members), "n_boot": int(len(vals))}


def paired_cluster_bootstrap(y, prob_a, prob_b, clusters, metric="macro_f1", n_boot=2000, seed=0, alpha=0.05):
    """Both models predicted the same test items (same order). Returns the CI of A - B and a two-sided
    bootstrap p-value (fraction of resampled differences on the other side of 0, doubled)."""
    f = METRICS[metric]
    members, rng = _cluster_index(clusters), np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = _resample(members, rng)
        d.append(f(y[i], prob_a[i]) - f(y[i], prob_b[i]))
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    point = f(y, prob_a) - f(y, prob_b)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": float(point), "lo": float(np.quantile(d, alpha / 2)), "hi": float(np.quantile(d, 1 - alpha / 2)),
            "p_boot": float(min(1.0, p)), "n_clusters": len(members)}


def wilcoxon_folds(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return {"stat": 0.0, "p": 1.0, "n": len(d), "mean_diff": 0.0}
    r = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"stat": float(r.statistic), "p": float(r.pvalue), "n": int(len(d)), "mean_diff": float(d.mean())}


def nadeau_bengio(a, b, n_train, n_test):
    """Corrected resampled t-test: var inflated by (1/J + n_test/n_train). a, b: per-(fold,seed) scores."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return {"t": 0.0, "p": 1.0, "mean_diff": float(d.mean())}
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return {"t": float(t), "p": float(p), "mean_diff": float(d.mean()), "J": J}


def mcnemar_sessions(y, pred_a, pred_b):
    a_ok, b_ok = pred_a == y, pred_b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = n01 + n10
    if n == 0:
        return {"n_a_only": 0, "n_b_only": 0, "p": 1.0}
    p = stats.binomtest(min(n01, n10), n, 0.5).pvalue if n < 50 else stats.chi2.sf((abs(n01 - n10) - 1) ** 2 / n, 1)
    return {"n_a_only": n01, "n_b_only": n10, "p": float(p)}


# ---- DeLong (Sun & Xu 2014 fast implementation) ----
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted, m):
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx, sy = np.atleast_2d(np.cov(v01)), np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_auc(y_bin, score_a, score_b):
    y_bin = np.asarray(y_bin).astype(bool)
    order = np.concatenate([np.nonzero(y_bin)[0], np.nonzero(~y_bin)[0]])
    preds = np.vstack([score_a, score_b])[:, order]
    aucs, cov = _fast_delong(preds, int(y_bin.sum()))
    l = np.array([1.0, -1.0])
    var = float(l @ cov @ l)
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def cohens_dz(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")
