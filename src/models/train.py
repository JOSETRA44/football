"""
Model training with temporal cross-validation.

Split strategy: all matches up to TRAIN_CUTOFF_YEAR for training,
everything after for validation. No random shuffle to prevent leakage.
"""

from pathlib import Path

import polars as pl
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
import joblib

from config import FEATURES_DIR, MODELS_DIR, TRAIN_CUTOFF_YEAR, RANDOM_SEED
from src.features.pipeline import FEATURE_COLS, TARGET_LABEL


def load_data():
    path = FEATURES_DIR / "training_set.parquet"
    df = pl.read_parquet(path).sort("match_date")

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(feature_cols)
    if missing:
        print(f"  Warning: {len(missing)} features not available: {sorted(missing)}")

    cutoff = pl.date(TRAIN_CUTOFF_YEAR, 12, 31)
    train = df.filter(pl.col("match_date") <= cutoff)
    val = df.filter(pl.col("match_date") > cutoff)

    X_train = train.select(feature_cols).fill_null(0).to_numpy()
    y_train = train[TARGET_LABEL].to_numpy()
    X_val = val.select(feature_cols).fill_null(0).to_numpy()
    y_val = val[TARGET_LABEL].to_numpy()

    # sample_weight column added by time_decay step in pipeline
    w_train = (
        train["sample_weight"].to_numpy()
        if "sample_weight" in train.columns
        else np.ones(len(train))
    )

    print(f"  Train: {len(train):,} matches  |  Val: {len(val):,} matches")
    print(f"  Features used: {len(feature_cols)}")
    print(f"  Weight range: [{w_train.min():.4f}, {w_train.max():.4f}]  mean={w_train.mean():.4f}")
    return X_train, y_train, X_val, y_val, feature_cols, w_train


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
