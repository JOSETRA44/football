"""
Train the Dixon-Coles score prediction model.

Trains two XGBoost regressors (home goals, away goals) + estimates rho
via MLE, then evaluates on the temporal validation set.

Usage:
    .venv/Scripts/python scripts/06_train_score_model.py
"""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import polars as pl

from src.models.score_model import train_score_model
from config import FEATURES_DIR, TRAIN_CUTOFF_YEAR
from src.features.pipeline import FEATURE_COLS


def main():
    print("=== Score Model Training (Dixon-Coles) ===\n")
    t0 = time.time()

    predictor = train_score_model()
    predictor.save()

    # --- Validation ---
    df = pl.read_parquet(FEATURES_DIR / "training_set.parquet").sort("match_date")
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    cutoff = pl.date(TRAIN_CUTOFF_YEAR, 12, 31)
    val = df.filter(pl.col("match_date") > cutoff)

    X_val  = val.select(feature_cols).fill_null(0).to_numpy()
    y_home = val["home_score"].to_numpy().astype(float)
    y_away = val["away_score"].to_numpy().astype(float)

    lam_pred = predictor.lambda_model.predict(X_val)
    mu_pred  = predictor.mu_model.predict(X_val)

    rmse_h = float(np.sqrt(np.mean((lam_pred - y_home) ** 2)))
    rmse_a = float(np.sqrt(np.mean((mu_pred  - y_away) ** 2)))
    mae_h  = float(np.mean(np.abs(lam_pred - y_home)))
    mae_a  = float(np.mean(np.abs(mu_pred  - y_away)))

    print(f"\nValidation ({len(val):,} matches):")
    print(f"  Home goals  RMSE={rmse_h:.4f}  MAE={mae_h:.4f}  "
          f"pred={lam_pred.mean():.3f}  actual={y_home.mean():.3f}")
    print(f"  Away goals  RMSE={rmse_a:.4f}  MAE={mae_a:.4f}  "
          f"pred={mu_pred.mean():.3f}  actual={y_away.mean():.3f}")
    print(f"  rho = {predictor.rho:.6f}")

    # Sample prediction on first validation match
    row = val[0]
    x = X_val[[0]]
    score_pred = predictor.predict(x)
    home_name = row["home_team_name"][0] if "home_team_name" in row.columns else "Home"
    away_name = row["away_team_name"][0] if "away_team_name" in row.columns else "Away"
    actual_h  = int(y_home[0])
    actual_a  = int(y_away[0])

    print(f"\nSample: {home_name} vs {away_name}  (actual: {actual_h}-{actual_a})")
    print(f"  E[goals]: {score_pred.expected_goals_home} - {score_pred.expected_goals_away}")
    print(f"  Top 5 predicted scores:")
    for s in score_pred.top_scores:
        print(f"    {s['score']}  {s['probability']*100:.2f}%")
    print(f"  Over 2.5: {score_pred.over_2_5:.3f}  |  BTTS: {score_pred.btts:.3f}")

    matrix_sum = sum(sum(row_) for row_ in score_pred.score_matrix)
    print(f"  Matrix sum = {matrix_sum:.6f}  (should be ~1.000)")

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
