#!/usr/bin/env python
"""CLI: python scripts/build_cache.py --data_root /path/to/DREAMdataset --cache_dir cache/"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abaformer.cache import build_cache  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--cache_dir", default=os.path.join(os.path.dirname(__file__), "..", "cache"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    build_cache(a.data_root, a.cache_dir, overwrite=a.overwrite)
