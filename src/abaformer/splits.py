"""Train/val/test assignments. Every split is a dict {train,val,test: [session_id,...]} plus
provenance, saved to JSON so any run can be re-created exactly."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

# User lists hard-coded in notebooks/autism_final.ipynb (cell 13) for the v1 user-level run.
V1_NOTEBOOK_USERS = {
    "train": [30, 26, 76, 10, 11, 72, 56, 29, 5, 54, 74, 51, 37, 23, 59, 33, 4, 52, 12, 58, 15, 8, 20,
              73, 13, 3, 55, 66, 6, 67, 34, 43, 32, 36, 47, 14, 19, 44, 61, 50],
    "val": [31, 75, 62, 46, 38],
    "test": [9, 60, 70, 21, 69, 35, 71, 65, 40, 41, 42],
}

# dataset_split/recommended_split.txt (differs from the list above).
V1_RECOMMENDED_USERS = {
    "train": [31, 30, 60, 37, 70, 54, 74, 59, 69, 76, 58, 56, 72, 46, 26, 75, 62, 11, 65, 23, 9, 35, 10,
              29, 21, 5, 51, 52, 4, 8, 55, 66, 34, 12, 67, 73, 20, 13, 71],
    "val": [3, 43, 38, 6, 33],
    "test": [41, 40, 32, 15, 36, 47, 19, 14, 61, 50, 42, 44],
}


def p0_session_split(sessions: pd.DataFrame, seed: int, ratios=(0.7, 0.1, 0.2)) -> dict:
    """v1 'session-level' protocol: shuffle session files, cut 70/10/20. A child's sessions can land
    in train and test. v1 used an unseeded random.shuffle over glob order, so the exact v1 split
    cannot be recovered; we use a seeded permutation of the sorted session ids instead."""
    ids = np.sort(sessions.session_id.unique())
    perm = np.random.default_rng(seed).permutation(ids)
    n = len(perm)
    n_val, n_test = int(ratios[1] * n), int(ratios[2] * n)
    n_train = n - n_val - n_test
    return {
        "protocol": "P0-session", "seed": seed,
        "train": perm[:n_train].tolist(),
        "val": perm[n_train:n_train + n_val].tolist(),
        "test": perm[n_train + n_val:].tolist(),
    }


def p0_user_split(sessions: pd.DataFrame, users: dict = V1_NOTEBOOK_USERS, name="P0-user-v1nb") -> dict:
    out = {"protocol": name, "seed": None}
    for part in ("train", "val", "test"):
        out[part] = sessions.loc[sessions.user.isin(users[part]), "session_id"].astype(int).tolist()
    assigned = set(users["train"]) | set(users["val"]) | set(users["test"])
    out["unassigned_users"] = sorted(set(sessions.user.unique()) - assigned)
    return out


def p0_v1orig_split(sessions: pd.DataFrame, split_file: str) -> dict:
    """The exact session-level split v1 used (dataset_split.json supplied by the authors: seed 42,
    1959/279/559 files). Files are matched to session ids by basename; files absent from our copy of
    DREAMdataset_cleaned are listed under 'missing_files'."""
    d = json.load(open(split_file, encoding="utf-8"))
    base = sessions.file.map(lambda f: os.path.basename(str(f).replace("\\", "/")))
    b2id = dict(zip(base, sessions.session_id.astype(int)))
    out = {"protocol": "P0-session-v1orig", "seed": d.get("seed"), "source": os.path.basename(split_file),
           "missing_files": []}
    for part in ("train", "val", "test"):
        names = [os.path.basename(f.replace("\\", "/")) for f in d[f"{part}_files"]]
        out[part] = [b2id[n] for n in names if n in b2id]
        out["missing_files"] += [n for n in names if n not in b2id]
    return out


SPLIT_SEED = 0  # folds are fixed across all models and seeds -> paired comparisons
N_FOLDS = 5


def p1_user_folds(sessions: pd.DataFrame, n_folds=N_FOLDS, val_frac=0.125, split_seed=SPLIT_SEED) -> list[dict]:
    """P1 (primary, leakage-free): StratifiedGroupKFold over sessions grouped by child. Each fold's test
    children are unseen; validation children are carved out of that fold's training children
    (StratifiedGroupKFold with 1/val_frac splits, first split)."""
    from sklearn.model_selection import StratifiedGroupKFold

    s = sessions.sort_values("session_id").reset_index(drop=True)
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    folds = []
    for k, (tr, te) in enumerate(outer.split(s, s.y, groups=s.user)):
        inner = StratifiedGroupKFold(n_splits=int(round(1 / val_frac)), shuffle=True, random_state=split_seed + k)
        str_ = s.iloc[tr]
        itr, iva = next(inner.split(str_, str_.y, groups=str_.user))
        folds.append({
            "protocol": f"P1-f{k}", "fold": k, "split_seed": split_seed,
            "train": str_.iloc[itr].session_id.astype(int).tolist(),
            "val": str_.iloc[iva].session_id.astype(int).tolist(),
            "test": s.iloc[te].session_id.astype(int).tolist(),
            "test_users": sorted(s.iloc[te].user.unique().tolist()),
            "val_users": sorted(str_.iloc[iva].user.unique().tolist()),
        })
    return folds


def p2_session_folds(sessions: pd.DataFrame, n_folds=N_FOLDS, val_frac=0.125, split_seed=SPLIT_SEED) -> list[dict]:
    """P2 (secondary): StratifiedKFold over sessions. A session's windows never cross splits, but the
    same child appears in train and test (subject-specific patterns can leak)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split

    s = sessions.sort_values("session_id").reset_index(drop=True)
    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    folds = []
    for k, (tr, te) in enumerate(outer.split(s, s.y)):
        str_ = s.iloc[tr]
        itr, iva = train_test_split(np.arange(len(str_)), test_size=val_frac, stratify=str_.y,
                                    random_state=split_seed + k)
        folds.append({
            "protocol": f"P2-f{k}", "fold": k, "split_seed": split_seed,
            "train": str_.iloc[itr].session_id.astype(int).tolist(),
            "val": str_.iloc[iva].session_id.astype(int).tolist(),
            "test": s.iloc[te].session_id.astype(int).tolist(),
        })
    return folds


def sessions_fingerprint(sessions: pd.DataFrame) -> str:
    """Hash of (session_id, file) for the labelled sessions. Frozen splits refer to session ids, so a cache
    built from a different dataset copy (or with a different file order) must be detected, not silently used."""
    import hashlib
    s = sessions.sort_values("session_id")
    txt = "\n".join(f"{i}\t{f.replace(os.sep, '/')}" for i, f in zip(s.session_id, s.file))
    return hashlib.sha1(txt.encode()).hexdigest()


def get_fold_split(protocol: str, sessions: pd.DataFrame, splits_dir: str) -> dict:
    """protocol 'P1-f3' / 'P2-f0'. Folds are generated once and frozen in <splits_dir>/<P>.json."""
    fam, k = protocol.split("-f")
    path = os.path.join(splits_dir, f"{fam}.json")
    fp = sessions_fingerprint(sessions)
    if not os.path.exists(path):
        folds = p1_user_folds(sessions) if fam == "P1" else p2_session_folds(sessions)
        save_split({"protocol": fam, "n_folds": len(folds), "sessions_sha1": fp, "folds": folds}, path)
    sp = load_split(path)
    if sp.get("sessions_sha1") and sp["sessions_sha1"] != fp:
        raise RuntimeError(f"{path} was frozen for a different session list (cache/dataset mismatch). "
                           "Rebuild the cache from the same DREAM copy, or regenerate the splits deliberately.")
    return sp["folds"][int(k)]


def split_summary(split: dict, sessions: pd.DataFrame, win: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for part in ("train", "val", "test"):
        s = sessions[sessions.session_id.isin(split[part])]
        r = {"part": part, "sessions": len(s), "users": s.user.nunique()}
        for lab in ("TT", "JA", "IM"):
            r[f"sess_{lab}"] = int((s.label == lab).sum())
        if win is not None:
            w = win[win.session_id.isin(split[part])]
            r["windows"] = len(w)
            for k, lab in enumerate(("TT", "JA", "IM")):
                r[f"win_{lab}"] = int((w.y == k).sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("part")


def user_overlap(split: dict, sessions: pd.DataFrame) -> dict:
    u = {p: set(sessions.loc[sessions.session_id.isin(split[p]), "user"]) for p in ("train", "val", "test")}
    return {"train&test": len(u["train"] & u["test"]), "train&val": len(u["train"] & u["val"]),
            "val&test": len(u["val"] & u["test"])}


def save_split(split: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f)


def load_split(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
