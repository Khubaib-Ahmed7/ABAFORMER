#!/usr/bin/env python
"""Phase 0 v1 reproduction runs (configs/v1_paper.yaml) outside the notebook.
    python scripts/run_v1paper.py P0-user-v1nb [--seed 0]"""
import argparse, os, sys
import yaml
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abaformer.experiment import run_experiment  # noqa: E402
from abaformer.utils import PROJECT_DIR  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("protocol"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    V1 = yaml.safe_load(open(os.path.join(PROJECT_DIR, "configs", "v1_paper.yaml")))
    r = run_experiment({**V1, "protocol": a.protocol, "seed": a.seed})
    print({k: r["test_window"][k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auc_macro_ovr")})
