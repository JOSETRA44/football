"""
Train XGBoost + LightGBM ensemble and evaluate on temporal holdout.

Usage:
    .venv/Scripts/python scripts/03_train_models.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.train import load_data, train_xgboost, train_lightgbm, save_model
from src.models.ensemble import StackingEnsemble
from src.models.evaluate import evaluate, simulate_roi


def main():
    print("=== Model Training ===")
    t0 = time.time()

    print("\n[1/4] Loading data...")
    X_train, y_train, X_val, y_val, feature_cols, w_train = load_data()

    print("\n[2/4] Training XGBoost (with isotonic calibration, time-decay weights)...")
    xgb_model = train_xgboost(X_train, y_train, sample_weight=w_train)
    save_model(xgb_model, "xgboost", feature_cols)
    xgb_proba = xgb_model.predict_proba(X_val)
    evaluate(y_val, xgb_proba, "XGBoost (calibrated)")

    print("\n[3/4] Training LightGBM (with isotonic calibration, time-decay weights)...")
    lgb_model = train_lightgbm(X_train, y_train, sample_weight=w_train)
    save_model(lgb_model, "lightgbm", feature_cols)
    lgb_proba = lgb_model.predict_proba(X_val)
    evaluate(y_val, lgb_proba, "LightGBM (calibrated)")

    print("\n[4/4] Building stacking ensemble...")
    ensemble = StackingEnsemble(xgb_model, lgb_model)
    ensemble.fit(X_val, y_val)
    ensemble.save(feature_cols)

    ens_proba = ensemble.predict_proba(X_val)
    evaluate(y_val, ens_proba, "Ensemble (XGB + LGB stack)")

    print("\n--- Simulated ROI (validation set) ---")
    simulate_roi(y_val, ens_proba, kelly_fraction=0.25)

    print(f"\nTotal time: {time.time()-t0:.1f}s")
    print("Models saved to data/models/")


if __name__ == "__main__":
    main()
