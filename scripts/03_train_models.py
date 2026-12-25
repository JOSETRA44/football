"""
Train XGBoost + LightGBM ensemble with the sealed temporal split.

Base models: train (≤ 2021). Meta-learner: validation (2022) only.
Metrics: test (2023 → 2025), never used for fitting.
The reference evaluation (baselines, bootstrap, adoption rule) is
scripts/07_sealed_evaluation.py.

Usage:
    python scripts/03_train_models.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.train import load_data, train_xgboost, train_lightgbm, save_model
from src.models.ensemble import StackingEnsemble
from src.models.evaluate import evaluate


def main():
    print("=== Model Training ===")
    t0 = time.time()

    print("\n[1/4] Loading data...")
    d = load_data()
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = d["train"], d["val"], d["test"]
    feature_cols = d["feature_cols"]

    print("\n[2/4] Training XGBoost (isotonic calibration, time-decay weights)...")
    xgb_model = train_xgboost(X_tr, y_tr, sample_weight=d["w_train"])
    save_model(xgb_model, "xgboost", feature_cols)
    evaluate(y_te, xgb_model.predict_proba(X_te), "XGBoost (test)")

    print("\n[3/4] Training LightGBM (isotonic calibration, time-decay weights)...")
    lgb_model = train_lightgbm(X_tr, y_tr, sample_weight=d["w_train"])
    save_model(lgb_model, "lightgbm", feature_cols)
    evaluate(y_te, lgb_model.predict_proba(X_te), "LightGBM (test)")

    print("\n[4/4] Stacking meta-learner on the 2022 validation split...")
    ensemble = StackingEnsemble(xgb_model, lgb_model)
    ensemble.fit(X_va, y_va)
    ensemble.save(feature_cols)
    evaluate(y_te, ensemble.predict_proba(X_te), "Ensemble (test)")

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
