"""
Stacking ensemble: XGBoost + LightGBM predictions combined with
a meta-learner (LogisticRegression) trained on their probability outputs.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
import joblib
from pathlib import Path

from config import MODELS_DIR, RANDOM_SEED


class StackingEnsemble:
    def __init__(self, xgb_model, lgb_model):
        self.xgb_model = xgb_model
        self.lgb_model = lgb_model
        self.meta_learner = LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED
        )
        self.is_fitted = False

    def _stack_features(self, X: np.ndarray) -> np.ndarray:
        p_xgb = self.xgb_model.predict_proba(X)
        p_lgb = self.lgb_model.predict_proba(X)
        return np.hstack([p_xgb, p_lgb])

    def fit(self, X_val: np.ndarray, y_val: np.ndarray) -> "StackingEnsemble":
        meta_X = self._stack_features(X_val)
        self.meta_learner.fit(meta_X, y_val)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            # Simple average fallback if meta-learner not fitted
            p_xgb = self.xgb_model.predict_proba(X)
            p_lgb = self.lgb_model.predict_proba(X)
            return (p_xgb + p_lgb) / 2.0
        meta_X = self._stack_features(X)
        return self.meta_learner.predict_proba(meta_X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def save(self, feature_cols: list[str]) -> Path:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = MODELS_DIR / "ensemble.joblib"
        joblib.dump({
            "xgb_model": self.xgb_model,
            "lgb_model": self.lgb_model,
            "meta_learner": self.meta_learner,
            "is_fitted": self.is_fitted,
            "feature_cols": feature_cols,
        }, path)
        print(f"  Saved ensemble: {path}")
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> "StackingEnsemble":
        path = path or (MODELS_DIR / "ensemble.joblib")
        data = joblib.load(path)
        obj = cls.__new__(cls)
        obj.xgb_model = data["xgb_model"]
        obj.lgb_model = data["lgb_model"]
        obj.meta_learner = data["meta_learner"]
        obj.is_fitted = data["is_fitted"]
        return obj, data["feature_cols"]
