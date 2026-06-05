"""
Rolling form features: points, goals, xG over last N matches (per team).

Each match is unpivoted into two rows (one per team) to compute
per-team rolling stats, then re-pivoted back to one row per match.
"""

import polars as pl

from config import FORM_WINDOW, FORM_WINDOW_LONG, EWMA_ALPHA_SHORT, EWMA_ALPHA_LONG


def _result_points(goals_for: pl.Expr, goals_against: pl.Expr) -> pl.Expr:
    return (
        pl.when(goals_for > goals_against).then(3)
        .when(goals_for == goals_against).then(1)
        .otherwise(0)
    )


def compute_form_features(matches: pl.DataFrame) -> pl.DataFrame:
    """
    Returns the input DataFrame enriched with per-team rolling features.
    Columns added (suffix _home / _away):
        form_pts_{W}  - avg points last W matches
        form_gf_{W}   - avg goals scored last W matches
        form_ga_{W}   - avg goals conceded last W matches
        form_xgf_{W}  - avg xG scored last W matches (0 if not available)
        form_xga_{W}  - avg xG conceded last W matches
    """
    df = matches.sort("match_date")

    # Build team-centric view (two rows per match)
    home = df.select([
        "match_id", "match_date", "season_id",
        pl.col("home_team_id").alias("team_id"),
        pl.col("away_team_id").alias("opp_id"),
        pl.col("home_score").alias("gf"),
        pl.col("away_score").alias("ga"),
        pl.lit(True).alias("is_home"),
        pl.col("xg_home").alias("xgf") if "xg_home" in df.columns else pl.lit(0.0).alias("xgf"),
        pl.col("xg_away").alias("xga") if "xg_away" in df.columns else pl.lit(0.0).alias("xga"),
    ])
    away = df.select([
        "match_id", "match_date", "season_id",
        pl.col("away_team_id").alias("team_id"),
        pl.col("home_team_id").alias("opp_id"),
        pl.col("away_score").alias("gf"),
        pl.col("home_score").alias("ga"),
        pl.lit(False).alias("is_home"),
        pl.col("xg_away").alias("xgf") if "xg_away" in df.columns else pl.lit(0.0).alias("xgf"),
        pl.col("xg_home").alias("xga") if "xg_home" in df.columns else pl.lit(0.0).alias("xga"),
    ])

    team_view = pl.concat([home, away]).sort(["team_id", "match_date"])
    team_view = team_view.with_columns(
        _result_points(pl.col("gf"), pl.col("ga")).alias("pts")
    )

    # Rolling stats per team (using shift to avoid leakage — stats from PAST matches only)
    result_parts = []
    for w in [FORM_WINDOW, FORM_WINDOW_LONG]:
        rolled = (
            team_view
            .sort(["team_id", "match_date"])
            .with_columns([
                pl.col("pts").shift(1).rolling_mean(w, min_periods=1).over("team_id").alias(f"form_pts_{w}"),
                pl.col("gf").shift(1).rolling_mean(w, min_periods=1).over("team_id").alias(f"form_gf_{w}"),
                pl.col("ga").shift(1).rolling_mean(w, min_periods=1).over("team_id").alias(f"form_ga_{w}"),
                pl.col("xgf").shift(1).rolling_mean(w, min_periods=1).over("team_id").alias(f"form_xgf_{w}"),
                pl.col("xga").shift(1).rolling_mean(w, min_periods=1).over("team_id").alias(f"form_xga_{w}"),
            ])
            .select(["match_id", "team_id", f"form_pts_{w}", f"form_gf_{w}", f"form_ga_{w}",
                     f"form_xgf_{w}", f"form_xga_{w}"])
        )
        result_parts.append(rolled)

    # EWMA features — shift(1) prevents leakage; two alpha scales
    ewma_cols = (
        team_view
        .sort(["team_id", "match_date"])
        .with_columns([
            pl.col("pts").shift(1).ewm_mean(alpha=EWMA_ALPHA_SHORT, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_pts_s"),
            pl.col("gf").shift(1).ewm_mean(alpha=EWMA_ALPHA_SHORT, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_gf_s"),
            pl.col("ga").shift(1).ewm_mean(alpha=EWMA_ALPHA_SHORT, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_ga_s"),
            pl.col("xgf").shift(1).ewm_mean(alpha=EWMA_ALPHA_SHORT, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_xgf_s"),
            pl.col("xga").shift(1).ewm_mean(alpha=EWMA_ALPHA_SHORT, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_xga_s"),
            pl.col("pts").shift(1).ewm_mean(alpha=EWMA_ALPHA_LONG, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_pts_l"),
            pl.col("gf").shift(1).ewm_mean(alpha=EWMA_ALPHA_LONG, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_gf_l"),
            pl.col("ga").shift(1).ewm_mean(alpha=EWMA_ALPHA_LONG, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_ga_l"),
            pl.col("xgf").shift(1).ewm_mean(alpha=EWMA_ALPHA_LONG, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_xgf_l"),
            pl.col("xga").shift(1).ewm_mean(alpha=EWMA_ALPHA_LONG, adjust=False, ignore_nulls=True)
              .over("team_id").alias("form_ewma_xga_l"),
        ])
        .select(["match_id", "team_id"] + [
            "form_ewma_pts_s", "form_ewma_gf_s", "form_ewma_ga_s",
            "form_ewma_xgf_s", "form_ewma_xga_s",
            "form_ewma_pts_l", "form_ewma_gf_l", "form_ewma_ga_l",
            "form_ewma_xgf_l", "form_ewma_xga_l",
        ])
    )

    # Merge all window sizes + EWMA
    team_form = result_parts[0]
    for part in result_parts[1:]:
        team_form = team_form.join(part, on=["match_id", "team_id"], how="left")
    team_form = team_form.join(ewma_cols, on=["match_id", "team_id"], how="left")

    # Split back into home/away columns
    form_cols = [c for c in team_form.columns if c.startswith("form_")]
    home_form = (
        team_form
        .join(df.select(["match_id", "home_team_id"]), left_on=["match_id", "team_id"], right_on=["match_id", "home_team_id"])
        .rename({c: f"{c}_home" for c in form_cols})
        .select(["match_id"] + [f"{c}_home" for c in form_cols])
    )
    away_form = (
        team_form
        .join(df.select(["match_id", "away_team_id"]), left_on=["match_id", "team_id"], right_on=["match_id", "away_team_id"])
        .rename({c: f"{c}_away" for c in form_cols})
        .select(["match_id"] + [f"{c}_away" for c in form_cols])
    )

    return df.join(home_form, on="match_id", how="left").join(away_form, on="match_id", how="left")
