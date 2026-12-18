"""Paths, seeding, device selection and run provenance."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import time

import numpy as np
import torch
import yaml

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(PKG_DIR, "..", ".."))


def load_paths(cfg_path: str | None = None) -> dict:
    """configs/paths.yaml, overridable per machine with environment variables
    ABAFORMER_DATA_ROOT / ABAFORMER_CACHE_DIR / ABAFORMER_RESULTS_DIR (no file edits needed)."""
    cfg_path = cfg_path or os.path.join(PROJECT_DIR, "configs", "paths.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    for k in ("data_root", "cache_dir", "results_dir"):
        env = os.environ.get(f"ABAFORMER_{k.upper()}")
        if env:
            cfg[k] = env
    base = os.path.dirname(os.path.abspath(cfg_path))
    for k in ("cache_dir", "results_dir"):
        if not os.path.isabs(cfg[k]):
            cfg[k] = os.path.abspath(os.path.join(base, cfg[k]))
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            chip = platform.processor()
        return f"{chip} (MPS)"
    return f"CPU ({platform.processor() or platform.machine()})"


def git_hash() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR, text=True,
                                    stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=PROJECT_DIR, stderr=subprocess.DEVNULL) != 0
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def provenance(device: torch.device) -> dict:
    return {
        "git": git_hash(),
        "device": device_name(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "host": platform.node(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
