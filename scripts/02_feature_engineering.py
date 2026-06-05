"""
Build the training feature set from the loaded DuckDB data.

Usage:
    .venv/Scripts/python scripts/02_feature_engineering.py
"""

import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.pipeline import build_training_set, FEATURE_COLS
import polars as pl

if __name__ == "__main__":
    t0 = time.time()
    df = build_training_set()

    print(f"\nFeature columns ({len(FEATURE_COLS)}):")
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    for c in available:
        null_pct = df[c].null_count() / len(df) * 100
        print(f"  {c:<40} null={null_pct:.1f}%")
    if missing:
        print(f"\n  Missing (events not yet loaded): {missing}")

    print(f"\nResult distribution:")
    print(df["result"].value_counts().sort("result"))
    print(f"\nTotal time: {time.time()-t0:.1f}s")
