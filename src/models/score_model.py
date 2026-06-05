"""
Score prediction: XGBoost regressors for expected goals (lambda, mu),
then Dixon-Coles bivariate Poisson for the full score probability matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
import joblib
from scipy.optimize import minimize_scalar
import xgboost as xgb

from config import MODELS_DIR, FEATURES_DIR, TRAIN_CUTOFF_YEAR, RANDOM_SEED
from src.features.pipeline import FEATURE_COLS
from src.models.dixon_coles import dixon_coles_matrix


@dataclass
class ScorePrediction:
    expected_goals_home: float
    expected_goals_away: float
    top_scores: list[dict]          # [{"score": "2-1", "probability": 0.112}, ...]
    over_2_5: float
    btts: float
    score_matrix: list[list[float]] # 11x11 matrix, P(home=i, away=j)

    def to_dict(self) -> dict:
        return {
            "expected_goals": {
                "home": self.expected_goals_home,
                "away": self.expected_goals_away,
            },
            "top_scores": self.top_scores,
            "over_2_5": self.over_2_5,
            "btts": self.btts,
            "score_matrix": self.score_matrix,
        }


def _estimate_rho(
    y_home: np.ndarray,
    y_away: np.ndarray,
    lam: np.ndarray,
    mu: np.ndarray,
) -> float:
    """Global MLE of Dixon-Coles rho from training set goals and predicted lambdas."""

    def neg_log_likelihood(rho: float) -> float:
        total = 0.0
        for i_h, i_a, l, m in zip(y_home.astype(int), y_away.astype(int), lam, mu):
            if i_h == 0 and i_a == 0:
                tau = 1.0 - l * m * rho
            elif i_h == 0 and i_a == 1:
                tau = 1.0 + l * rho
            elif i_h == 1 and i_a == 0:
                tau = 1.0 + m * rho
            elif i_h == 1 and i_a == 1:
                tau = 1.0 - rho
            else:
                tau = 1.0
            if tau <= 0:
                return 1e10
            total += math.log(tau)
        return -total

    result = minimize_scalar(neg_log_likelihood, bounds=(-0.5, 0.0), method="bounded")
    return float(result.x)


class ScorePredictor:
    """Trained score prediction model (lambda + mu regressors + Dixon-Coles)."""

    def __init__(
        self,
        lambda_model,
        mu_model,
        rho: float,
        feature_cols: list[str],
    ):
        self.lambda_model = lambda_model
        self.mu_model     = mu_model
        self.rho          = rho
        self.feature_cols = feature_cols

    def predict(self, X: np.ndarray, max_goals: int = 10) -> ScorePrediction:
        lam = float(max(0.05, self.lambda_model.predict(X)[0]))
        mu  = float(max(0.05, self.mu_model.predict(X)[0]))

        matrix = dixon_coles_matrix(lam, mu, self.rho, max_goals)
        n = max_goals + 1

        # All scores ranked by probability
        scores = [
            {"score": f"{i}-{j}", "probability": float(matrix[i, j])}
            for i in range(n) for j in range(n)
        ]
        scores.sort(key=lambda x: x["probability"], reverse=True)

        # Over 2.5
        over_2_5 = float(sum(
            matrix[i, j] for i in range(n) for j in range(n) if i + j > 2
        ))
        # BTTS
        btts = float(sum(
            matrix[i, j] for i in range(1, n) for j in range(1, n)
        ))

        return ScorePrediction(
            expected_goals_home=round(lam, 3),
            expected_goals_away=round(mu, 3),
            top_scores=[
                {"score": s["score"], "probability": round(s["probability"], 4)}
                for s in scores[:5]
            ],
            over_2_5=round(over_2_5, 4),
            btts=round(btts, 4),
            score_matrix=[[round(float(matrix[i, j]), 5) for j in range(n)] for i in range(n)],
        )

    def save(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = MODELS_DIR / "score_model.joblib"
        joblib.dump({
            "lambda_model": self.lambda_model,
            "mu_model":     self.mu_model,
            "rho":          self.rho,
            "feature_cols": self.feature_cols,
        }, path)
        print(f"  Saved: {path}")

    @classmethod
    def load(cls) -> ScorePredictor | None:
        path = MODELS_DIR / "score_model.joblib"
        if not path.exists():
            return None
        data = joblib.load(path)
        return cls(
            lambda_model=data["lambda_model"],
            mu_model=     data["mu_model"],
            rho=          data["rho"],
            feature_cols= data["feature_cols"],
        )


def train_score_model() -> ScorePredictor:
    """Train lambda/mu regressors and estimate rho from the training set."""
    df = pl.read_parquet(FEATURES_DIR / "training_set.parquet").sort("match_date")
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    cutoff  = pl.date(TRAIN_CUTOFF_YEAR, 12, 31)
    train   = df.filter(pl.col("match_date") <= cutoff)
    X_train = train.select(feature_cols).fill_null(0).to_numpy()
    y_home  = train["home_score"].cast(pl.Float64).to_numpy()
    y_away  = train["away_score"].cast(pl.Float64).to_numpy()
    w_train = (
        train["sample_weight"].to_numpy()
        if "sample_weight" in train.columns
        else np.ones(len(train))
    )

    print("  Training lambda regressor (home goals)...")
    lambda_model = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_SEED, verbosity=0,
    )
    lambda_model.fit(X_train, y_home, sample_weight=w_train)

    print("  Training mu regressor (away goals)...")
    mu_model = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_SEED, verbosity=0,
    )
    mu_model.fit(X_train, y_away, sample_weight=w_train)

    print("  Estimating Dixon-Coles rho via MLE...")
    lam_pred = np.clip(lambda_model.predict(X_train), 0.05, 10.0)
    mu_pred  = np.clip(mu_model.predict(X_train),  0.05, 10.0)
    rho = _estimate_rho(y_home, y_away, lam_pred, mu_pred)
    print(f"  Estimated rho = {rho:.6f}")

    return ScorePredictor(
        lambda_model=lambda_model,
        mu_model=mu_model,
        rho=rho,
        feature_cols=feature_cols,
    )
