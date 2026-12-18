"""Paired comparison of ABAFormer and every baseline in macro-AUC (one-vs-rest).
Cluster bootstrap (children on P1, sessions on P2; pooled out-of-fold test windows, seed 0) and the corrected resampled
t-test on fold means (seeds averaged within a fold, J = 5). Writes tables/significance_auc.csv."""
import os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "src")]
import aggregate as A
S = A.S
R = os.path.join(H, "..", "results"); T = os.path.join(R, "tables")
BASE = ["rf", "xgb", "lstm3", "tcn", "v1", "v1cap"]

def prep(p, pos):
    o = np.argsort(p, kind="mergesort"); s = p[o]
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    return o, pos[o], start

def wauc(pre, w):
    o, pos, start = pre
    w = w[o]; P = np.add.reduceat(w * pos, start); N = np.add.reduceat(w * ~pos, start)
    return float((P * (np.cumsum(N) - 0.5 * N)).sum() / (P.sum() * N.sum()))

def run(job):
    fam, b, n = job
    a, d = A.pooled_oof(R, "abaformer", fam), A.pooled_oof(R, b, fam)
    assert np.array_equal(a["sess"], d["sess"]) and np.array_equal(a["y"], d["y"])
    _, cl = np.unique(a["user"] if fam == "P1" else a["sess"], return_inverse=True); K = cl.max() + 1
    pa, pb = ([prep(x["prob"][:, c], a["y"] == c) for c in range(3)] for x in (a, d))
    f = lambda w: np.mean([wauc(q, w) for q in pa]) - np.mean([wauc(q, w) for q in pb])
    rng = np.random.default_rng(0); d0 = f(np.ones(len(cl)))
    bs = np.array([f(rng.multinomial(K, np.ones(K) / K)[cl].astype(float)) for _ in range(n)])
    return fam, b, d0, *np.percentile(bs, [2.5, 97.5]), K

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(T, "all_runs.csv")); rows = []
    with ProcessPoolExecutor(6) as ex:
        for fam, b, d0, lo, hi, K in ex.map(run, [(f, b, 2000) for f in ("P1", "P2") for b in BASE]):
            r = dict(family=fam, baseline=b, clusters=K, boot_diff=d0, lo=lo, hi=hi)
            fa, fb = (A.fold_scores(df, m, fam, "auc_macro_ovr") for m in ("abaformer", b))
            c = fa.index.intersection(fb.index)
            r["wins_runs"] = f"{int((fa[c].values > fb[c].values).sum())}/{len(c)}"
            x, z = (v[c].groupby(level="fold").mean().values for v in (fa, fb))
            nb = S.nadeau_bengio(x, z, n_train=0.8, n_test=0.2)
            r.update(mean_diff=(x - z).mean(), folds_won=int((x > z).sum()), t=nb["t"], p=nb["p"]); rows.append(r)
    s = pd.DataFrame(rows)
    for fam in ("P1", "P2"):
        m = s.family == fam; s.loc[m, "p_holm"] = S.holm(s.loc[m, "p"].values)
    s.to_csv(os.path.join(T, "significance_auc.csv"), index=False); print(s.round(4).to_string())
