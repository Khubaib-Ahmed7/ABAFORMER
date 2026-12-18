#!/usr/bin/env python
"""Write a small SYNTHETIC dataset in the DREAM JSON format, for testing the pipeline without the real data.

The values are random numbers with a small class-dependent offset. They are not real recordings and the
results obtained on them say nothing about ABAFormer's performance on DREAM.

    python scripts/make_demo_data.py --out demo_data [--users 12 --sessions 9 --frames 420]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abaformer.constants import CLASSES, JOINTS  # noqa: E402


def make_demo_data(out: str, users: int = 12, sessions: int = 9, frames: int = 420, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    for u in range(users):
        uid = 100 + u
        os.makedirs(os.path.join(out, f"User {uid}"), exist_ok=True)
        for k in range(sessions):
            label = CLASSES[k % len(CLASSES)]
            shift = 0.3 * (k % len(CLASSES))
            t = np.arange(frames) / 25.0

            def series(scale=1.0):
                x = shift + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 1.0) * t) + scale * rng.normal(0, 0.2, frames)
                x[rng.random(frames) < 0.02] = np.nan  # a few untracked frames, as in the real data
                return [None if np.isnan(v) else float(v) for v in x]

            d = {
                "participant": {"id": uid, "ageInMonths": 60, "gender": "unknown"},
                "task": {"ability": label, "start": 0, "end": frames - 1, "index": k, "difficultyLevel": 1},
                "frame_rate": 25.0, "condition": "demo", "time": "synthetic",
                "eye_gaze": {a: series() for a in ("rx", "ry", "rz")},
                "head_gaze": {a: series() for a in ("rx", "ry", "rz")},
                "skeleton": {j: {**{a: series(0.5) for a in ("x", "y", "z")}, "confidence": [1.0] * frames}
                             for j in JOINTS},
            }
            name = f"User {uid}_{k}_Intervention {k}_20000101_000000.000000.json"
            with open(os.path.join(out, f"User {uid}", name), "w") as f:
                json.dump(d, f)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_data")
    ap.add_argument("--users", type=int, default=12)
    ap.add_argument("--sessions", type=int, default=9)
    ap.add_argument("--frames", type=int, default=420)
    a = ap.parse_args()
    make_demo_data(a.out, a.users, a.sessions, a.frames)
    print(f"Synthetic demo data written to {a.out}/ ({a.users} children x {a.sessions} sessions)")
