"""
Head-to-head historical features (computed as of match date to avoid leakage).
"""

import polars as pl


def compute_h2h_features(matches: pl.DataFrame) -> pl.DataFrame:
    """
    For each match, compute from all PRIOR matches between the same pair of teams:
        h2h_home_wins    - # times the current home team won (as either home or away)
        h2h_away_wins    - # times the current away team won
        h2h_draws        - # draws
        h2h_total        - total prior encounters
        h2h_home_win_pct - win% for the current home team
    """
    df = matches.sort("match_date").with_row_index("_row_idx")

    team_pair = df.with_columns([
        pl.min_horizontal("home_team_id", "away_team_id").alias("team_a"),
        pl.max_horizontal("home_team_id", "away_team_id").alias("team_b"),
    ])

    h2h_home_wins, h2h_away_wins, h2h_draws, h2h_total = [], [], [], []

    for row in team_pair.iter_rows(named=True):
        rid = row["_row_idx"]
        h_id = row["home_team_id"]
        a_id = row["away_team_id"]

        prior = team_pair.filter(
            (pl.col("_row_idx") < rid) &
            (pl.col("team_a") == min(h_id, a_id)) &
            (pl.col("team_b") == max(h_id, a_id))
        )

        total = len(prior)
        if total == 0:
            h2h_home_wins.append(0)
            h2h_away_wins.append(0)
            h2h_draws.append(0)
            h2h_total.append(0)
            continue

        home_w = prior.filter(
            ((pl.col("home_team_id") == h_id) & (pl.col("home_score") > pl.col("away_score"))) |
            ((pl.col("away_team_id") == h_id) & (pl.col("away_score") > pl.col("home_score")))
        ).height
        away_w = prior.filter(
            ((pl.col("home_team_id") == a_id) & (pl.col("home_score") > pl.col("away_score"))) |
            ((pl.col("away_team_id") == a_id) & (pl.col("away_score") > pl.col("home_score")))
        ).height
        draws = total - home_w - away_w

        h2h_home_wins.append(home_w)
        h2h_away_wins.append(away_w)
        h2h_draws.append(draws)
        h2h_total.append(total)

    return df.drop("_row_idx").with_columns([
        pl.Series("h2h_home_wins", h2h_home_wins),
        pl.Series("h2h_away_wins", h2h_away_wins),
        pl.Series("h2h_draws", h2h_draws),
        pl.Series("h2h_total", h2h_total),
    ]).with_columns(
        (pl.col("h2h_home_wins") / (pl.col("h2h_total") + 1)).alias("h2h_home_win_pct")
    )
