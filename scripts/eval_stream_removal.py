#!/usr/bin/env python
"""E3-ii: evaluate ONE trained full ABAFormer with streams removed at test time (enabled by modality dropout).

For every finished run whose name matches --prefix (default: the main model 'abaformer'), the best checkpoint is
reloaded and the test set (and val set) is re-predicted for all 7 subsets of {eye, head, skel}; removed streams
become [MISSING] tokens and get no gate weight, exactly as during training. Architecture, parameters and input
dimensionality are identical for all subsets. Writes runs/<id>/stream_removal.json (window + session metrics and
mean gate weights per subset) and stream_removal_pred.npz (test probabilities per subset, for the statistics).

    python scripts/eval_stream_removal.py [--prefix abaformer]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abaformer.data import NORMALIZERS, WindowBatches  # noqa: E402
from abaformer.experiment import _prepare, build_model  # noqa: E402
from abaformer.metrics import compute_metrics, session_aggregate  # noqa: E402
from abaformer.train import predict  # noqa: E402
from abaformer.utils import get_device, load_paths, save_json  # noqa: E402

SUBSETS = {"E": ["eye"], "H": ["head"], "S": ["skel"], "E+H": ["eye", "head"], "E+S": ["eye", "skel"],
           "H+S": ["head", "skel"], "E+H+S": ["eye", "head", "skel"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="abaformer")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    P = load_paths()
    dev = get_device("auto")
    for rd in sorted(glob.glob(os.path.join(P["results_dir"], "runs", f"{a.prefix}__*"))):
        out = os.path.join(rd, "stream_removal.json")
        if not os.path.exists(os.path.join(rd, "metrics.json")) or (os.path.exists(out) and not a.force):
            continue
        cfg = json.load(open(os.path.join(rd, "config.json")))["config"]
        fc, sessions, spec, win, split, parts, channels = _prepare(cfg, P, lambda m: None)
        norm = NORMALIZERS[cfg["normalizer"]](channels).load(json.load(open(os.path.join(rd, "norm_stats.json"))))
        model = build_model(cfg["model"], len(channels))
        model.load_state_dict(torch.load(os.path.join(rd, "checkpoint_best.pt"), map_location="cpu"))
        model.to(dev)
        res, preds = {"run_id": os.path.basename(rd)}, {}
        for part in ("val", "test"):
            d = parts[part]
            b = WindowBatches(fc.frames, d, spec.T, norm, 256, shuffle=False)
            for tag, sub in SUBSETS.items():
                model.eval_streams = sub
                p, y, s, _, ex = predict(model, b, dev, return_extras=True)
                ps, ys, _ = session_aggregate(p, y, s)
                res[f"{part}|{tag}"] = {"window": compute_metrics(y, p), "session": compute_metrics(ys, ps),
                                        "alpha_mean": ex["alpha"].mean(0).tolist(),
                                        "alpha_by_class": [ex["alpha"][y == c].mean(0).tolist() for c in range(3)]}
                if part == "test":
                    preds[f"prob_{tag}"] = p.astype(np.float32)
            model.eval_streams = None
        np.savez_compressed(os.path.join(rd, "stream_removal_pred.npz"), **preds)
        save_json(res, out)
        print(os.path.basename(rd), " ".join(f"{t}:{res[f'test|{t}']['window']['macro_f1']:.3f}" for t in SUBSETS),
              flush=True)
