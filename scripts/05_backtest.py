"""
Backtesting on the validation set (post-2022 matches).

Simulates Kelly Criterion betting strategy and computes ROI
assuming flat market odds at 1/3 per outcome (no bookmaker odds available
from StatsBomb — integrate Sportmonks historical odds for realistic sim).

Usage:
    .venv/Scripts/python scripts/05_backtest.py
"""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np

from config import FEATURES_DIR, TRAIN_CUTOFF_YEAR
from src.features.pipeline import FEATURE_COLS, TARGET_LABEL
from src.models.ensemble import StackingEnsemble
from src.models.evaluate import evaluate, simulate_roi


def main():
    print("=== Backtesting ===")

    df = pl.read_parquet(FEATURES_DIR / "training_set.parquet").sort("match_date")
    cutoff = pl.date(TRAIN_CUTOFF_YEAR, 12, 31)
    val = df.filter(pl.col("match_date") > cutoff)

    feature_cols = [c for c in FEATURE_COLS if c in val.columns]
    X_val = val.select(feature_cols).fill_null(0).to_numpy()
    y_val = val[TARGET_LABEL].to_numpy()

    ensemble, _ = StackingEnsemble.load()
    y_prob = ensemble.predict_proba(X_val)

    print(f"\nValidation period: {val['match_date'].min()} to {val['match_date'].max()}")
    print(f"Matches: {len(val):,}")

    metrics = evaluate(y_val, y_prob, "Ensemble (out-of-sample)")

    # Result breakdown
    result_counts = val[TARGET_LABEL].value_counts().sort(TARGET_LABEL)
    print("\nResult distribution (validation):")
    for row in result_counts.iter_rows(named=True):
        label = ["Home win", "Draw", "Away win"][row[TARGET_LABEL]]
        pct = row["count"] / len(val) * 100
        print(f"  {label}: {row['count']:>4}  ({pct:.1f}%)")

    # Flat market baseline (1/3 per outcome)
    print("\n--- Flat market (1/3 odds) simulation ---")
    simulate_roi(y_val, y_prob, kelly_fraction=0.25)

    # Per-competition breakdown
    if "competition_name" in val.columns:
        print("\n--- Per-competition accuracy ---")
        for comp in val["competition_name"].unique().to_list():
            sub = val.filter(pl.col("competition_name") == comp)
            if len(sub) < 10:
                continue
            feat_sub = [c for c in FEATURE_COLS if c in sub.columns]
            X_sub = sub.select(feat_sub).fill_null(0).to_numpy()
            y_sub = sub[TARGET_LABEL].to_numpy()
            y_sub_prob = ensemble.predict_proba(X_sub)
            acc = (np.argmax(y_sub_prob, axis=1) == y_sub).mean()
            print(f"  {comp:<35} {len(sub):>4} matches  acc={acc:.3f}")

    print("\nBacktest complete.")


if __name__ == "__main__":
    main()
