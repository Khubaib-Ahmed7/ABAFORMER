"""Windowing, normalisation and lazy batch loading on top of the frame cache.

Nothing here materialises the full window tensor. A window is just
(row offset into frames.f32, label, session, user); batches are gathered from
the memmap on demand, normalised, and handed to torch.

Batches are (x, mask, y, session_id):
    x    (B, T, C) float32, NaN replaced by 0 after normalisation
    mask (B, T, 3) bool, per-frame validity of the [eye, head, skeleton] streams
         (a stream is valid in a frame iff all its channels are observed)
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch

from .cache import FrameCache
from .constants import CLASS_TO_IDX, MODALITY_COLS, N_CHANNELS

STREAMS = ["eye", "head", "skel"]

# --------------------------------------------------------------------------- #
# Window index
# --------------------------------------------------------------------------- #


@dataclass
class WindowSpec:
    T: int = 100                     # frames per window (~4 s at ~25 fps)
    stride: int = 100                # = T -> non-overlapping (v1)
    max_nan: int | None = 15         # v1 rule: drop window if > max_nan NaN values over the used channels
    channels: list = field(default_factory=lambda: list(range(N_CHANNELS)))
    use_task_interval: bool = False  # v1 windowed the whole file, ignoring task.start/end
    min_valid_frac: float | None = None  # revision rule: keep window if >= this fraction of frames have
                                         # at least one fully observed stream (per-stream gaps -> mask)

    def key(self) -> str:
        d = asdict(self)
        if d["min_valid_frac"] is None:  # keep v1 cache keys stable
            d.pop("min_valid_frac")
        h = hashlib.md5(str(d).encode()).hexdigest()[:10]
        return f"T{self.T}_s{self.stride}_n{self.max_nan}_{h}"


def labelled_sessions(man: pd.DataFrame) -> pd.DataFrame:
    m = man[man.label.isin(CLASS_TO_IDX.keys()) & (man.n_frames > 0)].copy()
    m["y"] = m.label.map(CLASS_TO_IDX).astype(int)
    return m.reset_index(drop=True)


def _stream_valid(x: np.ndarray, channels) -> np.ndarray:
    """(N, n_streams_used) per-frame validity for the streams present in `channels`."""
    ch = set(channels)
    cols = []
    for s in STREAMS:
        sc = [c for c in MODALITY_COLS[s] if c in ch]
        if sc:
            cols.append(~np.isnan(x[:, sc]).any(1))
    return np.stack(cols, 1)


def build_window_index(fc: FrameCache, spec: WindowSpec, use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    """One row per kept window: row (global start row), session_id, user, y, n_nan, w_in_session,
    and (revision rule only) valid_frac."""
    idx_dir = os.path.join(fc.cache_dir, "index")
    os.makedirs(idx_dir, exist_ok=True)
    path = os.path.join(idx_dir, f"windows_{spec.key()}.parquet")
    if use_cache and os.path.exists(path):
        return pd.read_parquet(path)

    sess = labelled_sessions(fc.manifest)
    ch = np.asarray(spec.channels)
    out, n_total = [], 0
    for k, r in enumerate(sess.itertuples(index=False)):
        lo, hi = 0, int(r.n_frames)
        if spec.use_task_interval and pd.notna(r.task_start) and pd.notna(r.task_end):
            lo, hi = max(0, int(r.task_start)), min(hi, int(r.task_end) + 1)
        if hi - lo < spec.T:
            continue
        x = fc.frames[int(r.row_start) + lo: int(r.row_start) + hi]  # one session paged in
        starts = np.arange(0, hi - lo - spec.T + 1, spec.stride)
        n_total += len(starts)
        cs = np.concatenate([[0], np.cumsum(np.isnan(x[:, ch]).sum(1))])
        n_nan = cs[starts + spec.T] - cs[starts]
        cols = {}
        if spec.min_valid_frac is not None:
            any_valid = _stream_valid(x, spec.channels).any(1)
            cv = np.concatenate([[0], np.cumsum(any_valid)])
            frac = (cv[starts + spec.T] - cv[starts]) / spec.T
            keep = frac >= spec.min_valid_frac
            cols["valid_frac"] = frac[keep].astype(np.float32)
        else:
            keep = n_nan <= spec.max_nan
        out.append(pd.DataFrame({
            "row": int(r.row_start) + lo + starts[keep],
            "session_id": r.session_id, "user": r.user, "y": r.y,
            "n_nan": n_nan[keep].astype(np.int32), "w_in_session": np.nonzero(keep)[0].astype(np.int32), **cols,
        }))
        if verbose and (k + 1) % 500 == 0:
            print(f"  indexed {k+1}/{len(sess)} sessions", flush=True)
    win = pd.concat(out, ignore_index=True)
    win.attrs["n_candidate_windows"] = n_total
    if verbose:
        print(f"{len(win):,} windows kept of {n_total:,} candidates ({spec.key()})")
    tmp = f"{path}.{os.getpid()}.tmp"
    win.to_parquet(tmp)
    os.replace(tmp, path)  # atomic: parallel workers never read a half-written index
    return win


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #


def gather(frames: np.memmap, rows: np.ndarray, T: int, channels=None) -> np.ndarray:
    """(B,) start rows -> (B, T, C) float32 copy. Rows sorted for locality, order restored."""
    order = np.argsort(rows)
    idx = rows[order][:, None] + np.arange(T)[None, :]
    x = frames[idx]
    if channels is not None:
        x = x[..., channels]
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return np.ascontiguousarray(x[inv])


class V1Normalizer:
    """Exact v1 rule: min-max to [-1,1] on skeleton channels only (train stats), eye/head untouched,
    NaN -> 0 *after* scaling. `channels` are the cache columns fed to the model."""

    kind = "v1_minmax_skel"

    def __init__(self, channels):
        self.channels = list(channels)
        self.skel_pos = [i for i, c in enumerate(self.channels) if c >= 6]
        self.min = self.max = None

    def fit(self, frames, rows, T, chunk=2048):
        mn = np.full(len(self.skel_pos), np.inf, np.float64)
        mx = np.full(len(self.skel_pos), -np.inf, np.float64)
        for i in range(0, len(rows), chunk):
            x = gather(frames, rows[i:i + chunk], T, self.channels)[..., self.skel_pos]
            mn = np.fmin(mn, np.nanmin(x, axis=(0, 1)))
            mx = np.fmax(mx, np.nanmax(x, axis=(0, 1)))
        self.min, self.max = mn.astype(np.float32), mx.astype(np.float32)
        return self

    def _inverse(self):
        """(mean, std) with raw = x * std + mean: exact inverse of transform (eye/head are untouched)."""
        m, s = np.zeros(len(self.channels), np.float32), np.ones(len(self.channels), np.float32)
        half = (self.max - self.min) / 2
        half[half == 0] = 0.5
        s[self.skel_pos], m[self.skel_pos] = half, self.min + half
        return m, s

    mean = property(lambda self: self._inverse()[0])
    std = property(lambda self: self._inverse()[1])

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.skel_pos:
            rng = self.max - self.min
            rng[rng == 0] = 1.0
            x[..., self.skel_pos] = 2 * (x[..., self.skel_pos] - self.min) / rng - 1
        return np.nan_to_num(x, nan=0.0)

    def state(self):
        return {"kind": self.kind, "channels": self.channels, "min": self.min, "max": self.max}

    def load(self, st):
        self.min, self.max = np.asarray(st["min"], np.float32), np.asarray(st["max"], np.float32)
        return self


class ZScoreNormalizer:
    """Revision rule: per-channel z-score with NaN-aware train-only mean/std, then NaN -> 0
    (i.e. the train mean). Missingness is carried separately by the stream mask."""

    kind = "zscore"

    def __init__(self, channels):
        self.channels = list(channels)
        self.mean = self.std = None

    def fit(self, frames, rows, T, chunk=2048):
        s = np.zeros(len(self.channels))
        ss = np.zeros(len(self.channels))
        n = np.zeros(len(self.channels))
        for i in range(0, len(rows), chunk):
            x = gather(frames, rows[i:i + chunk], T, self.channels).reshape(-1, len(self.channels)).astype(np.float64)
            v = ~np.isnan(x)
            x = np.where(v, x, 0.0)
            s += x.sum(0)
            ss += (x * x).sum(0)
            n += v.sum(0)
        mean = s / np.maximum(n, 1)
        var = ss / np.maximum(n, 1) - mean ** 2
        self.mean = mean.astype(np.float32)
        self.std = np.sqrt(np.maximum(var, 1e-12)).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num((x - self.mean) / self.std, nan=0.0)

    def state(self):
        return {"kind": self.kind, "channels": self.channels, "mean": self.mean, "std": self.std}

    def load(self, st):
        self.mean, self.std = np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)
        return self


NORMALIZERS = {"v1_minmax_skel": V1Normalizer, "zscore": ZScoreNormalizer}


# --------------------------------------------------------------------------- #
# Lazy batch iterator
# --------------------------------------------------------------------------- #


class WindowBatches:
    """Iterates (x, mask, y, session_id) torch batches straight from the memmap.

    Shuffling is a pure function of (seed, epoch) so an interrupted run resumes with the
    exact same batch order (call set_epoch before iterating). A single background thread
    prefetches the next batch. Peak RAM ~ 2 batches.

    velocity=True appends the per-frame first difference of the normalised skeleton
    channels (0 where either frame is missing) -> C + n_skel channels.
    """

    def __init__(self, frames, win: pd.DataFrame, T: int, normalizer, batch_size=64,
                 shuffle=False, seed=0, pad_to: int | None = None, velocity: bool = False):
        self.frames, self.T, self.norm = frames, T, normalizer
        self.rows = win.row.to_numpy(np.int64)
        self.y = win.y.to_numpy(np.int64)
        self.sess = win.session_id.to_numpy(np.int64)
        self.bs, self.shuffle, self.seed, self.epoch = batch_size, shuffle, seed, 0
        self.pad_to = pad_to  # zero-pad channel dim (dimensionality-matched control)
        self.velocity = velocity
        ch = list(normalizer.channels)
        self.stream_pos = [[ch.index(c) for c in MODALITY_COLS[s] if c in ch] for s in STREAMS]
        self.skel_pos = self.stream_pos[2]

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return (len(self.rows) + self.bs - 1) // self.bs

    def _load(self, ids):
        raw = gather(self.frames, self.rows[ids], self.T, self.norm.channels)
        mask = np.zeros(raw.shape[:2] + (3,), bool)
        for k, pos in enumerate(self.stream_pos):
            if pos:
                mask[..., k] = ~np.isnan(raw[..., pos]).any(-1)
        x = self.norm.transform(raw)
        if self.velocity and self.skel_pos:
            sk = x[..., self.skel_pos]
            v = np.zeros_like(sk)
            v[:, 1:] = sk[:, 1:] - sk[:, :-1]
            ok = mask[:, 1:, 2] & mask[:, :-1, 2]
            v[:, 1:] *= ok[..., None]
            x = np.concatenate([x, v], -1)
        if self.pad_to and x.shape[-1] < self.pad_to:
            x = np.concatenate([x, np.zeros(x.shape[:-1] + (self.pad_to - x.shape[-1],), np.float32)], -1)
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.from_numpy(mask),
                torch.from_numpy(self.y[ids]), torch.from_numpy(self.sess[ids]))

    def __iter__(self):
        if self.shuffle:
            order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.rows))
        else:
            order = np.arange(len(self.rows))
        chunks = [order[i:i + self.bs] for i in range(0, len(order), self.bs)]
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(self._load, chunks[0]) if chunks else None
            for k in range(len(chunks)):
                batch = fut.result()
                if k + 1 < len(chunks):
                    fut = ex.submit(self._load, chunks[k + 1])
                yield batch
