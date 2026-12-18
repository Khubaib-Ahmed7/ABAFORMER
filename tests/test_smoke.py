"""Smoke test: the full pipeline runs end to end on a small synthetic dataset.

    python -m pytest tests        or        python tests/test_smoke.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..", "src")]


def test_pipeline_runs_end_to_end():
    from run_demo import run_demo
    with tempfile.TemporaryDirectory() as tmp:
        res = run_demo(tmp, device="cpu", epochs=1)
        run_dir = os.path.join(tmp, "results", "runs", res["run_id"])
        for f in ("config.json", "metrics.json", "predictions.npz", "history.csv", "split.json"):
            assert os.path.exists(os.path.join(run_dir, f)), f
        assert res["n_params"] == 579147  # same architecture as in the paper
        assert 0.0 <= res["test_window"]["accuracy"] <= 1.0


def test_splits_do_not_leak():
    import json
    root = os.path.join(HERE, "..", "results", "splits")
    for proto in ("P1", "P2"):
        d = json.load(open(os.path.join(root, f"{proto}.json")))
        tests = []
        for f in d["folds"]:
            tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
            assert not (tr & va or tr & te or va & te), f["protocol"]
            tests += f["test"]
        assert len(tests) == len(set(tests)), proto  # every session is tested exactly once


if __name__ == "__main__":
    test_splits_do_not_leak()
    test_pipeline_runs_end_to_end()
    print("all tests passed")
