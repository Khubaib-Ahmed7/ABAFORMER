#!/usr/bin/env python
"""Phase 4/5: aggregate every finished run into CSV + LaTeX tables and significance tests.
Only reads results/runs/*; never invents a value (missing runs are simply absent / reported as n=0).

Pooled out-of-fold (OOF) predictions: on P1 every child is in exactly one test fold, on P2 every session is,
so concatenating the 5 test folds of one seed gives one prediction per window of the whole dataset. Cluster
bootstrap CIs (children for P1, sessions for P2) are computed on these pooled predictions.

    python scripts/aggregate.py [--n_boot 2000]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abaformer.experiment import collect_runs  # noqa: E402
from abaformer.metrics import compute_metrics, session_aggregate  # noqa: E402
from abaformer import stats as S  # noqa: E402
from abaformer.utils import load_paths  # noqa: E402

HEAD = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "auc_macro_ovr"]
PER_CLASS = [f"{m}_{c}" for c in ("TT", "JA", "IM") for m in ("precision", "recall", "f1")]
MAIN = ["majority", "rf", "xgb", "lstm3", "tcn", "v1", "v1cap", "abaformer"]
LABEL = {"majority": "Majority class", "rf": "Random forest (handcrafted)", "xgb": "XGBoost (handcrafted)",
         "lstm3": "3-layer LSTM (ALATT-style)", "tcn": "TCN", "v1": "ABAFormer v1 (early concat)",
         "v1cap": "ABAFormer v1, capacity-matched", "abaformer": "ABAFormer (cross-stream fusion)"}


def fmt(m, s):
    return "—" if pd.isna(m) else (f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}")


def summarize(df, names, fam, lvl, metrics, label=None):
    rows = []
    for n in names:
        d = df[(df.name == n) & (df.family == fam)]
        if d.empty:
            continue
        r = {"model": (label or {}).get(n, n), "n_runs": len(d), "n_seeds": d.seed.nunique(),
             "params": d.n_params.iloc[0] if "n_params" in d and pd.notna(d.n_params.iloc[0]) else None}
        for k in metrics:
            c = f"{lvl}.{k}"
            if c in d:
                r[k + "_mean"], r[k + "_std"] = d[c].mean(), d[c].std(ddof=1) if len(d) > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def to_tex(t, metrics, path, caption):
    cols = ["model"] + metrics
    lines = ["\\begin{table}[t]\\centering\\small", f"\\caption{{{caption}}}",
             "\\begin{tabular}{l" + "c" * len(metrics) + "}", "\\toprule",
             " & ".join(["Model"] + [m.replace("_", " ") for m in metrics]) + " \\\\", "\\midrule"]
    for _, r in t.iterrows():
        lines.append(" & ".join([str(r["model"])] + [fmt(r.get(m + "_mean"), r.get(m + "_std")).replace("±", "$\\pm$")
                                                     for m in metrics]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(lines))


def pooled_oof(R, name, fam, seed=0):
    """Concatenate test predictions of folds 0-4 -> dict or None if any fold is missing."""
    parts = []
    for k in range(5):
        f = os.path.join(R, "runs", f"{name}__{fam}-f{k}__seed{seed}", "predictions.npz")
        if not os.path.exists(f):
            return None
        parts.append(np.load(f))
    cat = lambda key: np.concatenate([p[key] for p in parts])
    return {"prob": cat("test_prob"), "y": cat("test_y"), "sess": cat("test_sess"), "user": cat("test_user"),
            "sprob": cat("test_sess_prob"), "sy": cat("test_sess_y"), "sid": cat("test_sess_id")}


def fold_scores(df, name, fam, metric, lvl="test_window"):
    d = df[(df.name == name) & (df.family == fam)].copy()
    d["fold"] = d.protocol.str.split("-f").str[1].astype(int)
    return d.set_index(["fold", "seed"])[f"{lvl}.{metric}"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    P = load_paths()
    R = P["results_dir"]
    T = os.path.join(R, "tables")
    os.makedirs(T, exist_ok=True)
    df = collect_runs(R)
    df.to_csv(os.path.join(T, "all_runs.csv"), index=False)
    print(f"{len(df)} finished runs")

    # ---------------- main comparison + per-class ----------------
    for fam in ("P1", "P2"):
        for lvl in ("test_window", "test_session"):
            t = summarize(df, MAIN, fam, lvl, HEAD, LABEL)
            if t.empty:
                continue
            t.to_csv(os.path.join(T, f"main_{fam}_{lvl}.csv"), index=False)
            to_tex(t, HEAD, os.path.join(T, f"main_{fam}_{lvl}.tex"),
                   f"Main comparison, {fam} ({'user' if fam == 'P1' else 'session'}-level folds), "
                   f"{lvl.split('_')[1]} level, mean $\\pm$ std over folds $\\times$ seeds.")
        t = summarize(df, MAIN, fam, "test_window", PER_CLASS, LABEL)
        if not t.empty:
            t.to_csv(os.path.join(T, f"perclass_{fam}_window.csv"), index=False)
            to_tex(t, PER_CLASS, os.path.join(T, f"perclass_{fam}_window.tex"), f"Per-class P/R/F1, {fam}, windows.")

    # ---------------- pooled OOF cluster-bootstrap CIs ----------------
    ci_rows = []
    for fam in ("P1", "P2"):
        for n in MAIN:
            o = pooled_oof(R, n, fam)
            if o is None:
                continue
            cl = o["user"] if fam == "P1" else o["sess"]
            for metric in ("macro_f1", "balanced_accuracy", "auc_macro_ovr", "accuracy"):
                c = S.cluster_bootstrap_ci(o["y"], o["prob"], cl, metric, a.n_boot)
                ci_rows.append({"family": fam, "model": n, "level": "window", "metric": metric, **c})
            scl = o["sid"] if fam == "P2" else np.array([o["user"][o["sess"] == s][0] for s in o["sid"]])
            for metric in ("macro_f1", "balanced_accuracy"):
                c = S.cluster_bootstrap_ci(o["sy"], o["sprob"], scl, metric, a.n_boot)
                ci_rows.append({"family": fam, "model": n, "level": "session", "metric": metric, **c})
    if ci_rows:
        pd.DataFrame(ci_rows).to_csv(os.path.join(T, "bootstrap_ci_pooled_oof.csv"), index=False)

    # ---------------- significance: new model vs each baseline ----------------
    sig = []
    for fam in ("P1", "P2"):
        A = pooled_oof(R, "abaformer", fam)
        for b in [m for m in MAIN if m != "abaformer"]:
            row = {"family": fam, "comparison": f"abaformer vs {b}"}
            fa, fb = fold_scores(df, "abaformer", fam, "macro_f1"), fold_scores(df, b, fam, "macro_f1")
            common = fa.index.intersection(fb.index)
            # seeds of one fold share train/test data and are not independent: average them, so J = number of folds
            fa, fb = (x[common].groupby(level="fold").mean() for x in (fa, fb))
            common = fa.index
            if len(common) >= 2:
                w = S.wilcoxon_folds(fa[common].values, fb[common].values)
                d_tr = df[(df.name == b) & (df.family == fam)]
                nb = S.nadeau_bengio(fa[common].values, fb[common].values, n_train=0.8, n_test=0.2)
                row.update(n_pairs=len(common), mean_diff_mF1=w["mean_diff"], wilcoxon_p=w["p"], nb_t=nb["t"],
                           nb_p=nb["p"], cohens_dz=S.cohens_dz(fa[common].values, fb[common].values))
            B = pooled_oof(R, b, fam)
            if A is not None and B is not None and np.array_equal(A["sess"], B["sess"]):
                cl = A["user"] if fam == "P1" else A["sess"]
                pb = S.paired_cluster_bootstrap(A["y"], A["prob"], B["prob"], cl, "macro_f1", a.n_boot)
                row.update(boot_diff_mF1=pb["diff"], boot_lo=pb["lo"], boot_hi=pb["hi"], boot_p=pb["p_boot"])
                if np.array_equal(A["sid"], B["sid"]):
                    mc = S.mcnemar_sessions(A["sy"], A["sprob"].argmax(1), B["sprob"].argmax(1))
                    row.update(mcnemar_a_only=mc["n_a_only"], mcnemar_b_only=mc["n_b_only"], mcnemar_p=mc["p"])
                if b != "majority":
                    for c, cname in enumerate(("TT", "JA", "IM")):
                        dl = S.delong_auc(A["y"] == c, A["prob"][:, c], B["prob"][:, c])
                        row.update({f"auc_{cname}_a": dl["auc_a"], f"auc_{cname}_b": dl["auc_b"],
                                    f"delong_{cname}_p": dl["p"]})
            sig.append(row)
    if sig:
        sg = pd.DataFrame(sig)
        for col in ("wilcoxon_p", "nb_p", "boot_p", "mcnemar_p"):
            if col in sg:
                for fam in ("P1", "P2"):
                    m = (sg.family == fam) & sg[col].notna()
                    if m.any():
                        sg.loc[m, col + "_holm"] = S.holm(sg.loc[m, col].values)
        sg.to_csv(os.path.join(T, "significance_main.csv"), index=False)

    # ---------------- ablation / modality / window / imbalance ----------------
    abl = ["v1", "abl_b_latecat", "abl_c_mult", "abl_d_bottleneck", "abaformer", "abl_f_nomoddrop",
           "abl_g_linearskel", "abl_h_nocoupling", "abl_B1", "abl_B2", "abl_B8"]
    t = summarize(df, abl, "P1", "test_window", HEAD)
    if not t.empty:
        t.to_csv(os.path.join(T, "ablation_P1_window.csv"), index=False)
        to_tex(t, HEAD, os.path.join(T, "ablation_P1_window.tex"), "Architecture ablation, P1, windows.")
    subsets = ["E", "H", "S", "EH", "ES", "HS"]
    mod = summarize(df, [f"mod_{s}" for s in subsets] + ["abaformer"] + [f"v1mod_{s}" for s in subsets] +
                    [f"v1modpad_{s}" for s in subsets] + ["v1"], "P1", "test_window", HEAD)
    if not mod.empty:
        mod.to_csv(os.path.join(T, "modality_retrain_P1_window.csv"), index=False)
    rows = []
    for f in sorted(glob.glob(os.path.join(R, "runs", "abaformer__P1-f*__seed*", "stream_removal.json"))):
        j = json.load(open(f))
        for k, v in j.items():
            if k.startswith("test|"):
                rows.append({"run": j["run_id"], "subset": k.split("|")[1],
                             **{f"window.{m}": v["window"][m] for m in HEAD},
                             **{f"session.{m}": v["session"][m] for m in ("accuracy", "balanced_accuracy", "macro_f1")},
                             **{f"alpha_{s}": x for s, x in zip(("eye", "head", "skel", "coupling"), v["alpha_mean"])}})
    if rows:
        sr = pd.DataFrame(rows)
        sr.to_csv(os.path.join(T, "modality_testtime_removal_P1_runs.csv"), index=False)
        sr.drop(columns="run").groupby("subset").agg(["mean", "std"]).to_csv(
            os.path.join(T, "modality_testtime_removal_P1.csv"))
    win = summarize(df, [n for n in df.name.unique() if n.startswith("win_")] + ["abaformer"], "P1", "val_window",
                    ["macro_f1", "balanced_accuracy", "auc_macro_ovr"])
    if not win.empty:
        win.to_csv(os.path.join(T, "window_sweep_P1_val.csv"), index=False)
    imb = summarize(df, ["pilotloss_ce", "pilotloss_ce_invsqrt", "pilotloss_logit_adj", "pilotloss_focal"], "P1",
                    "test_window", HEAD + ["recall_JA"])
    if not imb.empty:
        imb.to_csv(os.path.join(T, "imbalance_P1_window.csv"), index=False)

    # ---------------- implementation details ----------------
    impl = []
    for n in MAIN + abl[1:]:
        f = sorted(glob.glob(os.path.join(R, "runs", f"{n}__*", "config.json")))
        if not f:
            continue
        j = json.load(open(f[0]))
        d = df[df.name == n]
        impl.append({"model": n, "params": j["provenance"].get("n_params"), "device": j["provenance"].get("device"),
                     **{f"model.{k}": v for k, v in j["config"]["model"].items()},
                     **{f"train.{k}": v for k, v in j["config"]["train"].items()},
                     "sec_per_epoch_mean": d.sec_per_epoch.mean(), "epochs_run_mean": d.epochs_run.mean(),
                     "wall_clock_min_mean": d.wall_clock_min.mean(), "n_finished": len(d)})
    if impl:
        pd.DataFrame(impl).to_csv(os.path.join(T, "implementation_details.csv"), index=False)
    print("tables written to", T)
