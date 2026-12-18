#!/usr/bin/env python
"""Run one or more queues of experiments. Safe to kill and relaunch at any time:
finished runs are skipped, an interrupted run resumes from its last completed epoch.

    python scripts/run_queue.py configs/queues/<queue>.yaml [more.yaml ...] [--dry]

Several runners may be started on the same queue(s) to run experiments in parallel (e.g. several
processes sharing one GPU): each run is claimed with runs/<id>/.claim (holding the pid), so two
workers never train the same run; a claim whose process has died is taken over (and resumes).

Queue YAML:
    name: e1_main
    runs:
      - {model: lstm3, protocols: [P1, P2], seeds: [0], overrides: {...}, name: optional_run_name}
"""
import argparse
import os
import sys
import time
import traceback

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abaformer.experiment import expand_protocols, load_config, run_experiment, run_id  # noqa: E402
from abaformer.utils import load_paths  # noqa: E402


def expand(queue):
    for item in queue["runs"]:
        for proto in expand_protocols(item["protocols"]):
            for seed in item.get("seeds", [0]):
                over = {**item.get("overrides", {}), "protocol": proto, "seed": seed}
                if item.get("name"):
                    over["name"] = item["name"]
                yield load_config(item["model"], over, base=item.get("base", "base_revision"))


def _alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:  # POSIX fallback (never os.kill(pid, 0) on Windows: signal 0 is CTRL_C_EVENT)
        if os.name == "nt":
            return True
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def claim(run_dir: str) -> bool:
    """Atomically claim a run for this process. Returns False if a live worker owns it."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, ".claim")
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(open(path).read().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and pid != os.getpid() and _alive(pid):
                return False
            try:
                os.remove(path)  # stale claim
            except OSError:
                return False
    return False


def release(run_dir: str):
    try:
        os.remove(os.path.join(run_dir, ".claim"))
    except OSError:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("queue", nargs="+")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--paths", default=None, help="alternative configs/paths.yaml (e.g. on Colab)")
    a = ap.parse_args()
    P = load_paths(a.paths)
    queues = [yaml.safe_load(open(q)) for q in a.queue]
    queue = {"name": "+".join(q["name"] for q in queues), "runs": [r for q in queues for r in q["runs"]]}
    cfgs = list(expand(queue))
    done = [os.path.exists(os.path.join(P["results_dir"], "runs", run_id(c), "metrics.json")) for c in cfgs]
    print(f"queue {queue['name']}: {len(cfgs)} runs, {sum(done)} already finished")
    if a.dry:
        for c, d in zip(cfgs, done):
            print(("  [done] " if d else "  [todo] ") + run_id(c))
        sys.exit(0)
    qlog = open(os.path.join(P["results_dir"], f"queue_{queue['name']}.log"), "a")
    try:
        for i, c in enumerate(cfgs):
            rid = run_id(c)
            rdir = os.path.join(P["results_dir"], "runs", rid)
            if os.path.exists(os.path.join(rdir, "metrics.json")) or not claim(rdir):
                continue
            if os.path.exists(os.path.join(rdir, "metrics.json")):  # finished by another worker meanwhile
                release(rdir); continue
            qlog.write(f"{time.strftime('%F %T')} start {i+1}/{len(cfgs)} {rid} (pid {os.getpid()})\n"); qlog.flush()
            try:
                r = run_experiment(c, paths=P)
                tw = r["test_window"]
                qlog.write(f"{time.strftime('%F %T')} done  {rid} macroF1 {tw['macro_f1']:.4f} "
                           f"balacc {tw['balanced_accuracy']:.4f} aucM {tw['auc_macro_ovr']:.4f}\n")
            except Exception:
                qlog.write(f"{time.strftime('%F %T')} FAIL  {rid}\n{traceback.format_exc()}\n")
                print(traceback.format_exc(), flush=True)
            finally:
                release(rdir)
            qlog.flush()
    finally:
        qlog.close()
