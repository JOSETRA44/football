"""
Master feature pipeline: loads matches from DuckDB, attaches all features,
and writes training_set.parquet ready for model training.
"""

import polars as pl
from pathlib import Path

from config import FEATURES_DIR, DB_PATH
from src.data.db.duckdb import get_connection
from src.features.elo import compute_elo_features
from src.features.form import compute_form_features
from src.features.h2h import compute_h2h_features
from src.features.xg import attach_xg_to_matches


TARGET_LABEL = "result"  # 0=home_win, 1=draw, 2=away_win


def _add_target(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("home_score") > pl.col("away_score")).then(0)
        .when(pl.col("home_score") == pl.col("away_score")).then(1)
        .otherwise(2)
        .cast(pl.Int8)
        .alias(TARGET_LABEL)
    )


def _add_days_rest(df: pl.DataFrame) -> pl.DataFrame:
    """Days since each team last played (from the same dataset)."""
    df = df.sort("match_date")

    home_last = (
        pl.concat([
            df.select(pl.col("match_date").alias("d"), pl.col("home_team_id").alias("t")),
            df.select(pl.col("match_date").alias("d"), pl.col("away_team_id").alias("t")),
        ])
        .sort(["t", "d"])
        .with_columns(pl.col("d").shift(1).over("t").alias("prev_d"))
        .with_columns(
            (pl.col("d") - pl.col("prev_d")).dt.total_days().alias("days_rest")
        )
    )

    home_rest = (
        home_last
        .join(df.select(["match_id", "match_date", "home_team_id"]),
              left_on=["d", "t"], right_on=["match_date", "home_team_id"])
        .select(["match_id", pl.col("days_rest").alias("days_rest_home")])
    )
    away_rest = (
        home_last
        .join(df.select(["match_id", "match_date", "away_team_id"]),
              left_on=["d", "t"], right_on=["match_date", "away_team_id"])
        .select(["match_id", pl.col("days_rest").alias("days_rest_away")])
    )

    return (
        df
        .join(home_rest, on="match_id", how="left")
        .join(away_rest, on="match_id", how="left")
        .with_columns([
            pl.col("days_rest_home").fill_null(7).cast(pl.Int32),
            pl.col("days_rest_away").fill_null(7).cast(pl.Int32),
        ])
    )


def build_training_set(output_path: Path | None = None) -> pl.DataFrame:
    """
    Full feature pipeline. Returns the enriched DataFrame and optionally
    writes it to Parquet.
    """
    output_path = output_path or (FEATURES_DIR / "training_set.parquet")

    print("Loading matches from DuckDB...")
    con = get_connection(read_only=True)
    matches = con.execute("""
        SELECT * FROM matches
        WHERE home_score IS NOT NULL AND away_score IS NOT NULL
        ORDER BY match_date
    """).pl()
    con.close()
    print(f"  {len(matches):,} completed matches")

    print("Attaching xG features...")
    matches = attach_xg_to_matches(matches)

    print("Computing ELO features...")
    matches = compute_elo_features(matches)

    print("Computing form features...")
    matches = compute_form_features(matches)

    print("Computing H2H features...")
    matches = compute_h2h_features(matches)

    print("Adding days rest...")
    matches = _add_days_rest(matches)

    print("Adding target label...")
    matches = _add_target(matches)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matches.write_parquet(output_path, compression="zstd")
    print(f"Training set written: {output_path}  ({len(matches):,} rows, {len(matches.columns)} cols)")

    return matches


FEATURE_COLS = [
    "elo_home_pre", "elo_away_pre", "elo_diff_pre",
    "form_pts_5_home", "form_pts_5_away",
    "form_pts_10_home", "form_pts_10_away",
    "form_gf_5_home", "form_ga_5_home",
    "form_gf_5_away", "form_ga_5_away",
    "form_gf_10_home", "form_ga_10_home",
    "form_gf_10_away", "form_ga_10_away",
    "form_xgf_5_home", "form_xga_5_home",
    "form_xgf_5_away", "form_xga_5_away",
    "xg_home", "xg_away",
    "shots_home", "shots_away",
    "shots_on_target_home", "shots_on_target_away",
    "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_total", "h2h_home_win_pct",
    "days_rest_home", "days_rest_away",
]
