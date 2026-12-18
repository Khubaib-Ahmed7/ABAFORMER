"""One-pass conversion of the DREAM JSON files into a memory-mapped frame cache.

The raw dataset is ~18 GB of JSON. Loading it into RAM is impossible on an 8 GB
machine, so every session is parsed one at a time and appended to a single
float32 binary file:

    <cache_dir>/frames.f32      (N_total_frames, 36)  eye | head | skeleton xyz, NaN = missing
    <cache_dir>/skel_conf.f16   (N_total_frames, 10)  Kinect joint confidence
    <cache_dir>/manifest.csv    one row per JSON file (label, user, offsets, metadata)
    <cache_dir>/cache_meta.json shapes, dtypes, channel names

Everything downstream opens these with np.memmap, so only the windows touched
by a batch are ever paged into memory.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd

from .constants import CHANNEL_NAMES, JOINTS, N_CHANNELS

try:
    import orjson as _json_fast
except ImportError:  # pragma: no cover
    _json_fast = None

# Files that needed the slow stdlib parser (e.g. they contain bare NaN literals, which orjson rejects).
SLOW_PARSE_FILES: list[str] = []


def _load(path):
    with open(path, "rb") as f:
        raw = f.read()
    if _json_fast is not None:
        try:
            return _json_fast.loads(raw)
        except _json_fast.JSONDecodeError:
            SLOW_PARSE_FILES.append(path)
    return json.loads(raw)  # accepts NaN / Infinity literals


def _arr(seq) -> np.ndarray:
    # numpy maps None -> NaN for float dtypes
    return np.asarray(seq, dtype=np.float32)


def _session_type(fname: str) -> str:
    # "User 58_21_Intervention 2_20180129_142728.580000.json" -> "Intervention 2"
    parts = os.path.basename(fname).split("_")
    return parts[2] if len(parts) > 2 else ""


def parse_session(path: str) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """Parse one JSON file. Returns (metadata, frames (N,36) or None, conf (N,10) or None)."""
    d = _load(path)
    task = d.get("task")
    if isinstance(task, dict):
        label = task.get("ability", "") or ""
        t_start, t_end = task.get("start"), task.get("end")
        t_index, t_diff = task.get("index"), task.get("difficultyLevel")
    else:
        label = task or ""
        t_start = t_end = t_index = t_diff = None

    part = d.get("participant", {}) or {}
    ados = (d.get("ados", {}) or {}).get("preTest", {}) or {}
    meta = {
        "file": path,
        "user": int(part.get("id")) if part.get("id") is not None else int(re.search(r"User (\d+)", path).group(1)),
        "label": label,
        "fps": d.get("frame_rate"),
        "task_start": t_start,
        "task_end": t_end,
        "task_index": t_index,
        "difficulty": t_diff,
        "condition": d.get("condition"),
        "age_months": part.get("ageInMonths"),
        "gender": part.get("gender"),
        "ados_total": ados.get("total"),
        "ados_module": ados.get("module"),
        "ados_communication": ados.get("communication"),
        "ados_interaction": ados.get("interaction"),
        "time": d.get("time"),
        "session_type": _session_type(path),
    }

    try:
        eye = np.stack([_arr(d["eye_gaze"][a]) for a in ("rx", "ry", "rz")], axis=1)
        head = np.stack([_arr(d["head_gaze"][a]) for a in ("rx", "ry", "rz")], axis=1)
        sk = d["skeleton"]
        skel = np.concatenate(
            [np.stack([_arr(sk[j][a]) for a in ("x", "y", "z")], axis=1) for j in JOINTS], axis=1
        )
        conf = np.stack([_arr(sk[j]["confidence"]) for j in JOINTS], axis=1)
    except (KeyError, TypeError, ValueError) as e:
        meta.update(error=f"{type(e).__name__}: {e}", len_eye=0, len_head=0, len_skel=0, n_frames=0)
        return meta, None, None

    meta.update(len_eye=len(eye), len_head=len(head), len_skel=len(skel))
    n = min(len(eye), len(head), len(skel), len(conf))  # streams can differ by one frame
    meta["n_frames"] = n
    meta["slow_parse"] = path in SLOW_PARSE_FILES
    frames = np.concatenate([eye[:n], head[:n], skel[:n]], axis=1).astype(np.float32)
    assert frames.shape[1] == N_CHANNELS
    return meta, frames, conf[:n].astype(np.float16)


def build_cache(data_root: str, cache_dir: str, overwrite: bool = False, log_every: int = 100) -> pd.DataFrame:
    os.makedirs(cache_dir, exist_ok=True)
    man_path = os.path.join(cache_dir, "manifest.csv")
    if os.path.exists(man_path) and not overwrite:
        print(f"Cache already exists at {cache_dir}; pass overwrite=True to rebuild.")
        return pd.read_csv(man_path)

    # session_id = position in this order, and the frozen splits refer to session ids, so the order must not
    # depend on the OS path separator ('\\' sorts differently from '/'): sort on the '/'-joined relative path.
    paths = sorted(glob.glob(os.path.join(data_root, "User *", "*.json")),
                   key=lambda p: os.path.relpath(p, data_root).replace(os.sep, "/"))
    if not paths:
        raise FileNotFoundError(f"No JSON files under {data_root}/User */")
    print(f"Found {len(paths)} JSON files under {data_root}")

    f_frames = open(os.path.join(cache_dir, "frames.f32.tmp"), "wb")
    f_conf = open(os.path.join(cache_dir, "skel_conf.f16.tmp"), "wb")
    rows, row_ptr, t0 = [], 0, time.time()
    for i, p in enumerate(paths):
        meta, frames, conf = parse_session(p)
        meta["file"] = os.path.relpath(p, data_root)
        meta["session_id"] = i
        meta["row_start"] = row_ptr
        if frames is not None:
            f_frames.write(frames.tobytes())
            f_conf.write(conf.tobytes())
            row_ptr += len(frames)
        rows.append(meta)
        del frames, conf
        if (i + 1) % log_every == 0 or i + 1 == len(paths):
            el = time.time() - t0
            print(f"  {i+1}/{len(paths)} files | {row_ptr:,} frames | {el/60:.1f} min elapsed", flush=True)
    f_frames.close()
    f_conf.close()
    os.replace(os.path.join(cache_dir, "frames.f32.tmp"), os.path.join(cache_dir, "frames.f32"))
    os.replace(os.path.join(cache_dir, "skel_conf.f16.tmp"), os.path.join(cache_dir, "skel_conf.f16"))

    man = pd.DataFrame(rows)
    cols = ["session_id", "file", "user", "label", "n_frames", "row_start"] + [
        c for c in man.columns if c not in {"session_id", "file", "user", "label", "n_frames", "row_start"}
    ]
    man = man[cols]
    man.to_csv(man_path, index=False)
    with open(os.path.join(cache_dir, "cache_meta.json"), "w") as f:
        json.dump(
            {
                "data_root": os.path.abspath(data_root),
                "n_files": len(paths),
                "n_frames_total": int(row_ptr),
                "frames": {"file": "frames.f32", "dtype": "float32", "shape": [int(row_ptr), N_CHANNELS]},
                "skel_conf": {"file": "skel_conf.f16", "dtype": "float16", "shape": [int(row_ptr), len(JOINTS)]},
                "channels": CHANNEL_NAMES,
                "build_minutes": round((time.time() - t0) / 60, 2),
            },
            f,
            indent=2,
        )
    print(f"Done: {row_ptr:,} frames from {len(paths)} files in {(time.time()-t0)/60:.1f} min")
    return man


class FrameCache:
    """Read-only, lazily paged view of the cache. Cheap to construct."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, "cache_meta.json")) as f:
            self.meta = json.load(f)
        n = self.meta["n_frames_total"]
        self.frames = np.memmap(os.path.join(cache_dir, "frames.f32"), dtype=np.float32, mode="r", shape=(n, N_CHANNELS))
        self.conf = np.memmap(os.path.join(cache_dir, "skel_conf.f16"), dtype=np.float16, mode="r", shape=(n, len(JOINTS)))
        self.manifest = pd.read_csv(os.path.join(cache_dir, "manifest.csv"))

    def session(self, session_id: int) -> np.ndarray:
        r = self.manifest.loc[self.manifest.session_id == session_id].iloc[0]
        return self.frames[int(r.row_start): int(r.row_start) + int(r.n_frames)]
