"""
Regression tests for the leakage audit (docs/evaluacion-regla-sellada.md §2):
every model feature of a match must depend only on matches strictly before it.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.features.pipeline import FEATURE_COLS, LEAKY_SAME_MATCH_COLS, build_features
from src.evaluation.split import canonical_sort, temporal_split


def synthetic_matches(n_rounds: int = 60, n_teams: int = 8, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows, mid = [], 1000
    start = date(2021, 6, 1)
    teams = list(range(1, n_teams + 1))
    for r in range(n_rounds):
        d = start + timedelta(days=4 * r)
        perm = rng.permutation(teams)
        for i in range(0, n_teams, 2):
            mid += 1
            rows.append({
                "match_id": mid, "match_date": d, "kick_off": "20:00:00.000",
                "competition_id": 1 if r < n_rounds // 2 else 2,
                "competition_name": "A" if r < n_rounds // 2 else "B",
                "season_id": 7, "season_name": "x",
                "home_team_id": int(perm[i]), "away_team_id": int(perm[i + 1]),
                "home_team_name": f"T{perm[i]}", "away_team_name": f"T{perm[i + 1]}",
                "home_score": int(rng.poisson(1.5)), "away_score": int(rng.poisson(1.1)),
                "match_week": r + 1,
            })
    return pl.DataFrame(rows).with_columns(pl.col("match_date").cast(pl.Date))


def features(df: pl.DataFrame) -> pl.DataFrame:
    return canonical_sort(build_features(df, with_xg=False))


def test_leaky_columns_are_not_model_features():
    for c in LEAKY_SAME_MATCH_COLS + ["season_progress"]:
        assert c not in FEATURE_COLS


@pytest.mark.parametrize("cut_round", [5, 20, 41])
def test_changing_current_and_future_results_does_not_change_features(cut_round):
    base = synthetic_matches()
    cut_date = base["match_date"].unique().sort()[cut_round]
    rng = np.random.default_rng(99)
    future = base["match_date"] >= cut_date
    n = int(future.sum())
    perturbed = base.with_columns([
        pl.when(future).then(pl.Series(rng.integers(0, 7, len(base)))).otherwise(pl.col("home_score")).alias("home_score"),
        pl.when(future).then(pl.Series(rng.integers(0, 7, len(base)))).otherwise(pl.col("away_score")).alias("away_score"),
    ])
    assert n > 0
    fa = features(base).filter(pl.col("match_date") <= cut_date)
    fb = features(perturbed).filter(pl.col("match_date") <= cut_date)
    assert fa["match_id"].to_list() == fb["match_id"].to_list()
    for c in FEATURE_COLS:
        np.testing.assert_allclose(
            fa[c].cast(pl.Float64).to_numpy(), fb[c].cast(pl.Float64).to_numpy(),
            err_msg=f"feature {c} depends on the result of the same or a later match",
        )


def test_removing_future_matches_does_not_change_past_features():
    base = synthetic_matches()
    cut_date = base["match_date"].unique().sort()[30]
    fa = features(base).filter(pl.col("match_date") <= cut_date)
    fb = features(base.filter(pl.col("match_date") <= cut_date))
    for c in FEATURE_COLS:
        np.testing.assert_allclose(
            fa[c].cast(pl.Float64).to_numpy(), fb[c].cast(pl.Float64).to_numpy(),
            err_msg=f"feature {c} uses information from future matches",
        )


def test_first_match_of_each_team_has_neutral_elo_and_empty_form():
    f = features(synthetic_matches())
    first = f.head(4)  # round 1: every team plays its first match
    assert (first["elo_home_pre"] == 1500).all() and (first["elo_away_pre"] == 1500).all()
    assert first["form_pts_5_home"].is_null().all()
    assert (first["h2h_total"] == 0).all()


def test_days_since_season_start_groups_by_competition():
    f = features(synthetic_matches())
    first_b = f.filter(pl.col("competition_id") == 2)["days_since_season_start"].min()
    assert first_b == 0  # competition B starts its own clock despite sharing season_id


def test_temporal_split_boundaries():
    df = pl.DataFrame({
        "match_id": [1, 2, 3, 4, 5, 6],
        "match_date": [date(2021, 12, 31), date(2022, 1, 1), date(2022, 12, 31),
                       date(2023, 1, 1), date(2025, 12, 31), date(2026, 1, 1)],
    })
    tr, va, te = temporal_split(df)
    assert tr["match_id"].to_list() == [1]
    assert va["match_id"].to_list() == [2, 3]
    assert te["match_id"].to_list() == [4, 5]  # 2026 dropped
