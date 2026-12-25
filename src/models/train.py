"""
Model training with a sealed temporal split (docs/evaluacion-regla-sellada.md).

Split: train ≤ 2021-12-31 (base models), validation 2022 (stacking
meta-learner only), test 2023-01-01 → 2025-12-31 (measurement only).
No random shuffle across the split boundaries.
"""

from datetime import date
from pathlib import Path

import polars as pl
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import lightgbm as lgb
import joblib

from config import FEATURES_DIR, MODELS_DIR, RANDOM_SEED
from src.features.pipeline import FEATURE_COLS, TARGET_LABEL
from src.features.time_decay import compute_sample_weights
from src.evaluation.split import TRAIN_END, temporal_split


def xy(df: pl.DataFrame, feature_cols: list[str]):
    return df.select(feature_cols).fill_null(0).to_numpy(), df[TARGET_LABEL].to_numpy()


def time_decay_weights(df: pl.DataFrame, reference: date) -> np.ndarray:
    return compute_sample_weights(df["match_date"], reference_date=reference).to_numpy()


def load_data():
    """Return dict with train/val/test (X, y), feature columns and train weights."""
    path = FEATURES_DIR / "training_set.parquet"
    df = pl.read_parquet(path).sort("match_date")

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(feature_cols)
    if missing:
        print(f"  Warning: {len(missing)} features not available: {sorted(missing)}")

    train, val, test = temporal_split(df)
    out = {"feature_cols": feature_cols}
    for name, part in (("train", train), ("val", val), ("test", test)):
        out[name] = xy(part, feature_cols)
    out["w_train"] = time_decay_weights(train, TRAIN_END)

    print(f"  Train: {len(train):,}  |  Val: {len(val):,}  |  Test: {len(test):,}")
    print(f"  Features used: {len(feature_cols)}")
    return out


def train_xgboost(X_train, y_train, sample_weight=None) -> CalibratedClassifierCV:
    base = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    calibrated = CalibratedClassifierCV(base, cv=5, method="isotonic")
    calibrated.fit(X_train, y_train, sample_weight=sample_weight)
    return calibrated


def train_lightgbm(X_train, y_train, sample_weight=None) -> CalibratedClassifierCV:
    base = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multiclass",
        num_class=3,
        random_state=RANDOM_SEED,
        verbosity=-1,
    )
    calibrated = CalibratedClassifierCV(base, cv=5, method="isotonic")
    calibrated.fit(X_train, y_train, sample_weight=sample_weight)
    return calibrated


def save_model(model, name: str, feature_cols: list[str]) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump({"model": model, "feature_cols": feature_cols}, path)
    print(f"  Saved: {path}")
    return path
