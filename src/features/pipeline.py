"""
Master feature pipeline: loads matches from DuckDB, attaches all features,
and writes training_set.parquet ready for model training.
"""

import polars as pl
from pathlib import Path
from datetime import date

from config import FEATURES_DIR, TRAIN_CUTOFF_YEAR
from src.features.elo import compute_elo_features
from src.features.form import compute_form_features
from src.features.h2h import compute_h2h_features
from src.features.xg import attach_xg_to_matches
from src.features.time_decay import compute_sample_weights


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


def _add_season_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Days since the first match of the same competition-season in the data.

    StatsBomb's season_id is shared across competitions (e.g. 27 = 2015/2016
    for every league), so the group is (competition_id, season_id). The
    minimum date of the group is never after the match itself, so this does
    not look into the future.

    The former `season_progress` (match_week / max match_week of the season)
    was removed: the max match_week comes from matches played later, i.e. it
    leaked future information (docs/evaluacion-regla-sellada.md §2).
    """
    group = ["competition_id", "season_id"] if "competition_id" in df.columns else ["season_id"]
    return df.with_columns(
        (
            (pl.col("match_date") - pl.col("match_date").min().over(group))
            .dt.total_days()
            .fill_null(0)
        ).alias("days_since_season_start"),
    )


def build_features(matches: pl.DataFrame, with_xg: bool = True) -> pl.DataFrame:
    """
    Pure feature pipeline on a DataFrame of completed matches (no I/O except
    the optional xG event Parquets). Every feature uses only matches that
    precede the one being described; see tests/test_no_leakage.py.
    """
    matches = matches.filter(
        pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()
    ).sort("match_date")
    if with_xg:
        matches = attach_xg_to_matches(matches)
    matches = compute_elo_features(matches)
    matches = compute_form_features(matches)
    matches = compute_h2h_features(matches)
    matches = _add_days_rest(matches)
    matches = _add_season_features(matches)
    matches = _add_target(matches)
    return matches.sort("match_date")


def build_training_set(output_path: Path | None = None) -> pl.DataFrame:
    """
    Full feature pipeline from DuckDB. Returns the enriched DataFrame and
    writes it to Parquet.
    """
    from src.data.db.duckdb import get_connection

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

    print("Computing features (xG, ELO, form, H2H, rest, season, target)...")
    matches = build_features(matches)

    print("Computing sample weights (time decay)...")
    # Use training cutoff date as reference so weights are fixed and reproducible
    ref = date(TRAIN_CUTOFF_YEAR, 12, 31)
    sample_weights = compute_sample_weights(matches["match_date"], reference_date=ref)
    matches = matches.with_columns(sample_weights)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matches.write_parquet(output_path, compression="zstd")
    print(f"Training set written: {output_path}  ({len(matches):,} rows, {len(matches.columns)} cols)")

    return matches


# Statistics of the match being predicted. They are only known after the
# final whistle, so using them as features leaks the result. Kept as columns
# (rolling form uses them shifted) but never as model inputs.
LEAKY_SAME_MATCH_COLS = [
    "xg_home", "xg_away",
    "shots_home", "shots_away",
    "shots_on_target_home", "shots_on_target_away",
]

FEATURE_COLS = [
    # ELO (static + momentum)
    "elo_home_pre", "elo_away_pre", "elo_diff_pre",
    "elo_momentum_home", "elo_momentum_away",
    # Rolling form (windows 5 and 10)
    "form_pts_5_home", "form_pts_5_away",
    "form_pts_10_home", "form_pts_10_away",
    "form_gf_5_home", "form_ga_5_home",
    "form_gf_5_away", "form_ga_5_away",
    "form_gf_10_home", "form_ga_10_home",
    "form_gf_10_away", "form_ga_10_away",
    "form_xgf_5_home", "form_xga_5_home",
    "form_xgf_5_away", "form_xga_5_away",
    # EWMA form (short alpha ~5m, long alpha ~10m)
    "form_ewma_pts_s_home", "form_ewma_pts_s_away",
    "form_ewma_gf_s_home",  "form_ewma_ga_s_home",
    "form_ewma_gf_s_away",  "form_ewma_ga_s_away",
    "form_ewma_xgf_s_home", "form_ewma_xga_s_home",
    "form_ewma_xgf_s_away", "form_ewma_xga_s_away",
    "form_ewma_pts_l_home", "form_ewma_pts_l_away",
    "form_ewma_gf_l_home",  "form_ewma_ga_l_home",
    "form_ewma_gf_l_away",  "form_ewma_ga_l_away",
    # H2H
    "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_total", "h2h_home_win_pct",
    # Rest and season context (season_progress removed: future leakage)
    "days_rest_home", "days_rest_away",
    "days_since_season_start",
]
