"""
Dynamic ELO rating system for teams.

K factor is adaptive:
  - K=40 for a team's first 10 matches of a season (high uncertainty)
  - K=20 thereafter

Home advantage: +100 ELO points added to expected score calculation.

Season regression: at each team's first match of a new calendar year,
ratings regress 20% toward the global mean (1500) to account for
transfers, manager changes, and squad evolution between seasons.

ELO momentum: delta between current pre-match ELO and ELO 3 matches
ago, capturing whether a team is in an upward or downward trajectory.
"""

from dataclasses import dataclass, field
from collections import deque

import polars as pl

from config import (
    ELO_INITIAL, ELO_K_EARLY, ELO_K_LATE,
    ELO_HOME_ADVANTAGE, ELO_SEASON_REGRESSION,
)


@dataclass
class EloEngine:
    ratings: dict[int, float] = field(default_factory=dict)
    season_match_count: dict[tuple, int] = field(default_factory=dict)

    def _get(self, team_id: int) -> float:
        return self.ratings.get(team_id, ELO_INITIAL)

    def _k(self, team_id: int, season_id: int) -> float:
        count = self.season_match_count.get((team_id, season_id), 0)
        return ELO_K_EARLY if count < 10 else ELO_K_LATE

    def expected(self, elo_a: float, elo_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))

    def apply_season_regression(self, team_id: int) -> None:
        if team_id in self.ratings:
            self.ratings[team_id] = (
                self.ratings[team_id] * (1.0 - ELO_SEASON_REGRESSION)
                + ELO_INITIAL * ELO_SEASON_REGRESSION
            )

    def update(
        self,
        home_id: int,
        away_id: int,
        home_score: int,
        away_score: int,
        season_id: int,
    ) -> tuple[float, float]:
        """Return (new_elo_home, new_elo_away) and update internal state."""
        elo_h = self._get(home_id) + ELO_HOME_ADVANTAGE
        elo_a = self._get(away_id)

        exp_h = self.expected(elo_h, elo_a)
        exp_a = 1.0 - exp_h

        if home_score > away_score:
            actual_h, actual_a = 1.0, 0.0
        elif home_score == away_score:
            actual_h, actual_a = 0.5, 0.5
        else:
            actual_h, actual_a = 0.0, 1.0

        k_h = self._k(home_id, season_id)
        k_a = self._k(away_id, season_id)

        new_h = self._get(home_id) + k_h * (actual_h - exp_h)
        new_a = self._get(away_id) + k_a * (actual_a - exp_a)

        self.ratings[home_id] = new_h
        self.ratings[away_id] = new_a
        self.season_match_count[(home_id, season_id)] = (
            self.season_match_count.get((home_id, season_id), 0) + 1
        )
        self.season_match_count[(away_id, season_id)] = (
            self.season_match_count.get((away_id, season_id), 0) + 1
        )
        return new_h, new_a


def compute_elo_features(matches: pl.DataFrame) -> pl.DataFrame:
    """
    Given a DataFrame of matches sorted by date, compute ELO ratings
    BEFORE each match (the pre-match ELO used as a feature).

    Returns matches enriched with:
        elo_home_pre, elo_away_pre, elo_diff_pre,
        elo_momentum_home, elo_momentum_away
    """
    df = matches.sort("match_date")
    engine = EloEngine()

    elo_home_pre: list[float] = []
    elo_away_pre: list[float] = []
    elo_momentum_home: list[float] = []
    elo_momentum_away: list[float] = []

    # Track last calendar year per team to apply regression once per season
    team_last_year: dict[int, int] = {}
    # Track last 4 pre-match ELOs per team for momentum computation
    team_elo_history: dict[int, deque] = {}

    for row in df.iter_rows(named=True):
        h, a = row["home_team_id"], row["away_team_id"]
        match_year = row["match_date"].year

        # Season regression: fires once at first match of a new calendar year
        for team_id in (h, a):
            last_year = team_last_year.get(team_id)
            if last_year is not None and match_year > last_year:
                engine.apply_season_regression(team_id)
            team_last_year[team_id] = match_year

        pre_h = engine._get(h)
        pre_a = engine._get(a)
        elo_home_pre.append(pre_h)
        elo_away_pre.append(pre_a)

        # ELO momentum: current pre-match ELO vs 3 matches ago
        hist_h = team_elo_history.setdefault(h, deque(maxlen=4))
        hist_a = team_elo_history.setdefault(a, deque(maxlen=4))
        mom_h = pre_h - hist_h[-3] if len(hist_h) >= 3 else 0.0
        mom_a = pre_a - hist_a[-3] if len(hist_a) >= 3 else 0.0
        elo_momentum_home.append(mom_h)
        elo_momentum_away.append(mom_a)

        hist_h.append(pre_h)
        hist_a.append(pre_a)

        if row["home_score"] is not None and row["away_score"] is not None:
            engine.update(h, a, row["home_score"], row["away_score"], row["season_id"])

    return df.with_columns([
        pl.Series("elo_home_pre",      elo_home_pre,      dtype=pl.Float64),
        pl.Series("elo_away_pre",      elo_away_pre,      dtype=pl.Float64),
        pl.Series("elo_momentum_home", elo_momentum_home, dtype=pl.Float64),
        pl.Series("elo_momentum_away", elo_momentum_away, dtype=pl.Float64),
    ]).with_columns(
        (pl.col("elo_home_pre") - pl.col("elo_away_pre")).alias("elo_diff_pre")
    )
