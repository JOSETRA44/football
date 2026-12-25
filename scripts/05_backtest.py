"""
Out-of-sample check of the saved ensemble on the sealed test split
(2023-01-01 → 2025-12-31). No betting / ROI simulation: out of scope.

Usage:
    python scripts/05_backtest.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np

from config import FEATURES_DIR
from src.features.pipeline import FEATURE_COLS, TARGET_LABEL
from src.models.ensemble import StackingEnsemble
from src.models.evaluate import evaluate
from src.evaluation.split import temporal_split


def main():
    print("=== Backtesting (sealed test split) ===")

    df = pl.read_parquet(FEATURES_DIR / "training_set.parquet").sort("match_date")
    _, _, test = temporal_split(df)

    ensemble, feature_cols = StackingEnsemble.load()
    X = test.select(feature_cols).fill_null(0).to_numpy()
    y = test[TARGET_LABEL].to_numpy()
    y_prob = ensemble.predict_proba(X)

    print(f"\nTest period: {test['match_date'].min()} to {test['match_date'].max()}")
    evaluate(y, y_prob, "Ensemble (test)")

    print("\nResult distribution (test):")
    for row in test[TARGET_LABEL].value_counts().sort(TARGET_LABEL).iter_rows(named=True):
        label = ["Home win", "Draw", "Away win"][row[TARGET_LABEL]]
        print(f"  {label}: {row['count']:>4}  ({row['count'] / len(test) * 100:.1f}%)")

    if "competition_name" in test.columns:
        print("\n--- Per-competition accuracy (descriptive) ---")
        comps = test["competition_name"].to_numpy()
        for comp in sorted(set(comps)):
            m = comps == comp
            if m.sum() < 10:
                continue
            acc = (np.argmax(y_prob[m], axis=1) == y[m]).mean()
            print(f"  {comp:<35} {m.sum():>4} matches  acc={acc:.3f}")


if __name__ == "__main__":
    main()
