"""
Served predictor: the model adopted by the sealed evaluation (ELO-logit, C1).

For a (home, away, as_of) query it
  1. takes the completed matches with match_date STRICTLY BEFORE `as_of`,
  2. replays them with the same ELO code used to build the evaluation features
     (src.features.elo.compute_elo_features, including the calendar-year
     regression), with the query appended as a score-less row dated `as_of`,
  3. feeds that row's pre-match `elo_diff_pre` to the ELO-logit fitted under
     the sealed rule (≤ 2022-12-31; models/elo_logit_sealed.json).

Only final scores of earlier matches are used: no xG, shots, lineups or any
statistic of the match being predicted, and nothing dated on/after `as_of`.

Teams without any earlier match in the data have no ELO history. The served
path refuses them (UnknownTeamError -> HTTP 422) instead of silently giving
them the initial rating of 1500 (see README, "Teams without ELO history").
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import polars as pl

from config import ROOT, STATSBOMB_DIR
from src.features.elo import compute_elo_features
from src.models.elo_logit import EloLogitModel

DEFAULT_MODEL_PATH = ROOT / "models" / "elo_logit_sealed.json"
_ELO_COLS = ["match_date", "home_team_id", "away_team_id", "home_score", "away_score", "season_id"]


class UnknownTeamError(ValueError):
    """One or both teams have no completed match before `as_of`: no ELO history."""

    def __init__(self, team_ids: list[int], as_of: date):
        self.team_ids = team_ids
        self.as_of = as_of
        super().__init__(
            f"no ELO history before {as_of} for team id(s) {team_ids}: "
            "no prediction is served for teams without earlier matches in the data"
        )


@dataclass
class Prediction:
    home_team_id: int
    away_team_id: int
    home_team: str
    away_team: str
    as_of: date
    p_home_win: float
    p_draw: float
    p_away_win: float
    elo_home: float
    elo_away: float
    home_matches_before: int
    away_matches_before: int
    ratings_through: date          # date of the last match used for the ratings
    model: dict = field(default_factory=dict)

    @property
    def elo_diff(self) -> float:
        return self.elo_home - self.elo_away

    def to_dict(self) -> dict:
        return {
            "home_team": {"id": self.home_team_id, "name": self.home_team,
                          "elo_pre": self.elo_home, "matches_before": self.home_matches_before},
            "away_team": {"id": self.away_team_id, "name": self.away_team,
                          "elo_pre": self.elo_away, "matches_before": self.away_matches_before},
            "as_of": self.as_of.isoformat(),
            "ratings_through": self.ratings_through.isoformat(),
            "elo_diff_pre": self.elo_diff,
            # unrounded: identical to what the evaluated model produces
            "probabilities": {"home_win": self.p_home_win, "draw": self.p_draw,
                              "away_win": self.p_away_win},
            "model": self.model,
        }


def clean_matches(raw: pl.DataFrame) -> pl.DataFrame:
    """Same cleaning as scripts/07_sealed_evaluation.py: first row per match_id, scores present."""
    return (raw.unique(subset="match_id", keep="first", maintain_order=True)
               .filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()))


class Predictor:
    def __init__(self, matches: pl.DataFrame, model: EloLogitModel):
        self.model = model
        self.matches = clean_matches(matches)
        if self.matches.is_empty():
            raise ValueError("no completed matches to build ELO ratings from")
        self._names = self._team_names(self.matches)

    @classmethod
    def from_config(cls, data_dir: Path | None = None, model_path: Path | None = None) -> Predictor:
        from src.data.statsbomb.loader import load_matches

        data_dir = Path(data_dir or os.getenv("STATSBOMB_DATA_DIR", STATSBOMB_DIR))
        model_path = Path(model_path or os.getenv("ELO_LOGIT_MODEL_PATH", DEFAULT_MODEL_PATH))
        if not (data_dir / "matches").is_dir():
            raise FileNotFoundError(f"StatsBomb match files not found under {data_dir}/matches")
        return cls(load_matches(data_dir), EloLogitModel.load(model_path))

    @staticmethod
    def _team_names(m: pl.DataFrame) -> dict[int, str]:
        names: dict[int, str] = {}
        rows = pl.concat([
            m.select("match_date", pl.col("home_team_id").alias("id"), pl.col("home_team_name").alias("name")),
            m.select("match_date", pl.col("away_team_id").alias("id"), pl.col("away_team_name").alias("name")),
        ]).sort("match_date")
        for tid, name in zip(rows["id"].to_list(), rows["name"].to_list()):
            if name:
                names[int(tid)] = name  # latest name wins
        return names

    @property
    def data_last_match_date(self) -> date:
        return self.matches["match_date"].max()

    def teams(self) -> list[dict]:
        m = self.matches
        t = pl.concat([
            m.select("match_date", pl.col("home_team_id").alias("id")),
            m.select("match_date", pl.col("away_team_id").alias("id")),
        ]).group_by("id").agg(pl.len().alias("matches"), pl.col("match_date").max().alias("last_match"))
        return [{"id": int(r["id"]), "name": self._names.get(int(r["id"])), "matches": int(r["matches"]),
                 "last_match_date": r["last_match"].isoformat()}
                for r in t.sort("id").iter_rows(named=True)]

    def predict(self, home_team_id: int, away_team_id: int, as_of: date | None = None) -> Prediction:
        if home_team_id == away_team_id:
            raise ValueError("home and away team must differ")
        as_of = as_of or date.today()
        hist = self.matches.filter(pl.col("match_date") < as_of)

        counts = {tid: int(((hist["home_team_id"] == tid) | (hist["away_team_id"] == tid)).sum())
                  for tid in (home_team_id, away_team_id)}
        missing = [tid for tid, n in counts.items() if n == 0]
        if missing:
            raise UnknownTeamError(missing, as_of)

        query = pl.DataFrame(
            {"match_date": [as_of], "home_team_id": [home_team_id], "away_team_id": [away_team_id],
             "home_score": [None], "away_score": [None], "season_id": [None]},
            schema={c: hist.schema[c] for c in _ELO_COLS},
        )
        feats = compute_elo_features(pl.concat([
            hist.select(_ELO_COLS).with_columns(pl.lit(False).alias("_query")),
            query.with_columns(pl.lit(True).alias("_query")),
        ]))
        row = feats.filter(pl.col("_query")).row(0, named=True)
        p = self.model.predict_proba_diff([row["elo_diff_pre"]])[0]

        return Prediction(
            home_team_id=home_team_id, away_team_id=away_team_id,
            home_team=self._names.get(home_team_id, str(home_team_id)),
            away_team=self._names.get(away_team_id, str(away_team_id)),
            as_of=as_of,
            p_home_win=float(p[0]), p_draw=float(p[1]), p_away_win=float(p[2]),
            elo_home=float(row["elo_home_pre"]), elo_away=float(row["elo_away_pre"]),
            home_matches_before=counts[home_team_id], away_matches_before=counts[away_team_id],
            ratings_through=hist["match_date"].max(),
            model={"name": "elo_logit", **self.model.metadata},
        )
