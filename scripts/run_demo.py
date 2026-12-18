#!/usr/bin/env python
"""End-to-end demo on synthetic data (CPU, about one minute): create demo data, build the frame cache,
train ABAFormer for two epochs on a session-level split and evaluate it.

    python scripts/run_demo.py [--workdir demo_run] [--device cpu]

The output in <workdir>/results/runs/ has the same structure as a real run. The numbers are meaningless,
because the data are random. The demo only shows that installation and pipeline work.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
from make_demo_data import make_demo_data  # noqa: E402
from abaformer.cache import build_cache  # noqa: E402
from abaformer.experiment import load_config, run_experiment  # noqa: E402


def run_demo(workdir: str = "demo_run", device: str = "cpu", epochs: int = 2) -> dict:
    data = make_demo_data(os.path.join(workdir, "data"))
    paths = {"data_root": data, "cache_dir": os.path.join(workdir, "cache"),
             "results_dir": os.path.join(workdir, "results")}
    build_cache(data, paths["cache_dir"], overwrite=True, log_every=1000)
    cfg = load_config("abaformer", {"name": "demo_abaformer", "protocol": "P0-session", "seed": 0, "device": device,
                                    "train": {"epochs": epochs, "batch_size": 32}})
    return run_experiment(cfg, paths=paths, force=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="demo_run")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    r = run_demo(a.workdir, a.device, a.epochs)
    print(f"\nDemo finished. Outputs in {os.path.join(a.workdir, 'results', 'runs', r['run_id'])}")
