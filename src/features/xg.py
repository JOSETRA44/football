"""
xG feature aggregation from StatsBomb event Parquets.

Reads pre-built events_comp_*.parquet files and returns
per-match xG totals for home and away teams.
Falls back gracefully to 0.0 if no event Parquets exist yet.
"""

from pathlib import Path

import polars as pl

from config import FEATURES_DIR


def compute_xg_per_match() -> pl.DataFrame:
    """
    Returns DataFrame with columns:
        match_id, team_id, xg_total, shots_total, shots_on_target
    """
    parquets = list(FEATURES_DIR.glob("events_comp_*.parquet"))
    if not parquets:
        return pl.DataFrame(schema={
            "match_id":        pl.Int32,   # matches EVENTS_SCHEMA
            "team_id":         pl.Int32,   # matches EVENTS_SCHEMA
            "xg_total":        pl.Float32,
            "shots_total":     pl.UInt32,
            "shots_on_target": pl.Int32,
        })

    dfs = []
    for p in parquets:
        df = pl.scan_parquet(p).filter(
            pl.col("type") == "Shot"
        ).select([
            "match_id", "team_id",
            pl.col("shot_statsbomb_xg").fill_null(0.0),
            pl.col("shot_outcome"),
        ])
        dfs.append(df)

    shots = pl.concat(dfs).collect()

    return (
        shots
        .with_columns([
            pl.col("match_id").cast(pl.Int32),
            pl.col("team_id").cast(pl.Int32),
        ])
        .group_by(["match_id", "team_id"])
        .agg([
            pl.col("shot_statsbomb_xg").sum().alias("xg_total"),
            pl.len().alias("shots_total"),
            (pl.col("shot_outcome").is_in(["Saved", "Goal", "Saved To Post"]))
                .sum().cast(pl.Int32).alias("shots_on_target"),
        ])
    )


def attach_xg_to_matches(matches: pl.DataFrame) -> pl.DataFrame:
    """
    Join xG data onto the matches DataFrame.
    Adds columns: xg_home, xg_away, shots_home, shots_away,
                  shots_on_target_home, shots_on_target_away.
    """
    xg = compute_xg_per_match()

    if len(xg) == 0:
        return matches.with_columns([
            pl.lit(0.0).alias("xg_home"),
            pl.lit(0.0).alias("xg_away"),
            pl.lit(0).cast(pl.Int32).alias("shots_home"),
            pl.lit(0).cast(pl.Int32).alias("shots_away"),
            pl.lit(0).cast(pl.Int32).alias("shots_on_target_home"),
            pl.lit(0).cast(pl.Int32).alias("shots_on_target_away"),
        ])

    xg_home = xg.rename({
        "team_id":         "home_team_id",
        "xg_total":        "xg_home",
        "shots_total":     "shots_home",
        "shots_on_target": "shots_on_target_home",
    })
    xg_away = xg.rename({
        "team_id":         "away_team_id",
        "xg_total":        "xg_away",
        "shots_total":     "shots_away",
        "shots_on_target": "shots_on_target_away",
    })

    # Cast join keys to Int32 to match EVENTS_SCHEMA — prevents silent type coercions
    matches = matches.with_columns([
        pl.col("match_id").cast(pl.Int32),
        pl.col("home_team_id").cast(pl.Int32),
        pl.col("away_team_id").cast(pl.Int32),
    ])

    return (
        matches
        .join(xg_home.select(["match_id", "home_team_id", "xg_home", "shots_home", "shots_on_target_home"]),
              on=["match_id", "home_team_id"], how="left")
        .join(xg_away.select(["match_id", "away_team_id", "xg_away", "shots_away", "shots_on_target_away"]),
              on=["match_id", "away_team_id"], how="left")
        .with_columns([
            pl.col("xg_home").fill_null(0.0),
            pl.col("xg_away").fill_null(0.0),
            pl.col("shots_home").fill_null(0).cast(pl.Int32),
            pl.col("shots_away").fill_null(0).cast(pl.Int32),
            pl.col("shots_on_target_home").fill_null(0).cast(pl.Int32),
            pl.col("shots_on_target_away").fill_null(0).cast(pl.Int32),
        ])
    )
