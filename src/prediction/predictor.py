"""
Core predictor: given two team IDs (or a Sportmonks fixture),
builds features in real-time and returns calibrated probabilities.
"""

from __future__ import annotations
import numpy as np
import polars as pl
import joblib
from pathlib import Path
from dataclasses import dataclass

from config import MODELS_DIR, FEATURES_DIR
from src.models.ensemble import StackingEnsemble
from src.features.elo import EloEngine


@dataclass
class Prediction:
    fixture_id: int | None
    home_team: str
    away_team: str
    p_home_win: float
    p_draw: float
    p_away_win: float
    # Optional: EV vs market odds
    ev_home: float | None = None
    ev_draw: float | None = None
    ev_away: float | None = None
    implied_probs: dict | None = None

    def to_dict(self) -> dict:
        return {
            "fixture_id": self.fixture_id,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "probabilities": {
                "home_win": round(self.p_home_win, 4),
                "draw": round(self.p_draw, 4),
                "away_win": round(self.p_away_win, 4),
            },
            "expected_value": {
                "home": round(self.ev_home, 4) if self.ev_home is not None else None,
                "draw": round(self.ev_draw, 4) if self.ev_draw is not None else None,
                "away": round(self.ev_away, 4) if self.ev_away is not None else None,
            },
            "implied_market_probs": self.implied_probs,
        }


class Predictor:
    _instance: Predictor | None = None

    def __init__(self):
        self._ensemble, self._feature_cols = StackingEnsemble.load()
        self._training_set = pl.read_parquet(FEATURES_DIR / "training_set.parquet")
        self._elo = self._rebuild_elo()

    @classmethod
    def get(cls) -> Predictor:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _rebuild_elo(self) -> EloEngine:
        """Replay all historical matches to get current ELO ratings."""
        from src.features.elo import EloEngine
        df = self._training_set.sort("match_date")
        engine = EloEngine()
        for row in df.iter_rows(named=True):
            if row["home_score"] is not None and row["away_score"] is not None:
                engine.update(
                    row["home_team_id"], row["away_team_id"],
                    row["home_score"], row["away_score"],
                    row["season_id"]
                )
        return engine

    def _get_team_form(self, team_id: int, n: int = 5) -> dict:
        """Last N matches for this team."""
        df = self._training_set
        home = df.filter(pl.col("home_team_id") == team_id).select([
            "match_date",
            pl.col("home_score").alias("gf"),
            pl.col("away_score").alias("ga"),
            pl.col("xg_home").alias("xgf"),
            pl.col("xg_away").alias("xga"),
        ])
        away = df.filter(pl.col("away_team_id") == team_id).select([
            "match_date",
            pl.col("away_score").alias("gf"),
            pl.col("home_score").alias("ga"),
            pl.col("xg_away").alias("xgf"),
            pl.col("xg_home").alias("xga"),
        ])
        combined = pl.concat([home, away]).sort("match_date", descending=True).head(n)
        if len(combined) == 0:
            return {"pts": 0, "gf": 0, "ga": 0, "xgf": 0, "xga": 0}

        pts_list = []
        for r in combined.iter_rows(named=True):
            if r["gf"] > r["ga"]: pts_list.append(3)
            elif r["gf"] == r["ga"]: pts_list.append(1)
            else: pts_list.append(0)

        return {
            "pts": np.mean(pts_list),
            "gf": combined["gf"].mean() or 0.0,
            "ga": combined["ga"].mean() or 0.0,
            "xgf": combined["xgf"].mean() or 0.0,
            "xga": combined["xga"].mean() or 0.0,
        }

    def _get_h2h(self, home_id: int, away_id: int) -> dict:
        df = self._training_set
        pair = df.filter(
            ((pl.col("home_team_id") == home_id) & (pl.col("away_team_id") == away_id)) |
            ((pl.col("home_team_id") == away_id) & (pl.col("away_team_id") == home_id))
        )
        total = len(pair)
        if total == 0:
            return {"home_wins": 0, "away_wins": 0, "draws": 0, "total": 0, "home_win_pct": 0.0}

        home_w = pair.filter(
            ((pl.col("home_team_id") == home_id) & (pl.col("home_score") > pl.col("away_score"))) |
            ((pl.col("away_team_id") == home_id) & (pl.col("away_score") > pl.col("home_score")))
        ).height
        away_w = pair.filter(
            ((pl.col("home_team_id") == away_id) & (pl.col("home_score") > pl.col("away_score"))) |
            ((pl.col("away_team_id") == away_id) & (pl.col("away_score") > pl.col("home_score")))
        ).height

        return {
            "home_wins": home_w,
            "away_wins": away_w,
            "draws": total - home_w - away_w,
            "total": total,
            "home_win_pct": home_w / total,
        }

    def predict(
        self,
        home_team_id: int,
        away_team_id: int,
        home_team_name: str = "Home",
        away_team_name: str = "Away",
        fixture_id: int | None = None,
        implied_probs: dict | None = None,
    ) -> Prediction:
        elo_h = self._elo._get(home_team_id)
        elo_a = self._elo._get(away_team_id)
        form_h = self._get_team_form(home_team_id, 5)
        form_a = self._get_team_form(away_team_id, 5)
        form_h10 = self._get_team_form(home_team_id, 10)
        form_a10 = self._get_team_form(away_team_id, 10)
        h2h = self._get_h2h(home_team_id, away_team_id)

        feature_map = {
            "elo_home_pre": elo_h,
            "elo_away_pre": elo_a,
            "elo_diff_pre": elo_h - elo_a,
            "form_pts_5_home": form_h["pts"],
            "form_pts_5_away": form_a["pts"],
            "form_pts_10_home": form_h10["pts"],
            "form_pts_10_away": form_a10["pts"],
            "form_gf_5_home": form_h["gf"],
            "form_ga_5_home": form_h["ga"],
            "form_gf_5_away": form_a["gf"],
            "form_ga_5_away": form_a["ga"],
            "form_gf_10_home": form_h10["gf"],
            "form_ga_10_home": form_h10["ga"],
            "form_gf_10_away": form_a10["gf"],
            "form_ga_10_away": form_a10["ga"],
            "form_xgf_5_home": form_h["xgf"],
            "form_xga_5_home": form_h["xga"],
            "form_xgf_5_away": form_a["xgf"],
            "form_xga_5_away": form_a["xga"],
            "xg_home": 0.0,
            "xg_away": 0.0,
            "shots_home": 0,
            "shots_away": 0,
            "shots_on_target_home": 0,
            "shots_on_target_away": 0,
            "h2h_home_wins": h2h["home_wins"],
            "h2h_away_wins": h2h["away_wins"],
            "h2h_draws": h2h["draws"],
            "h2h_total": h2h["total"],
            "h2h_home_win_pct": h2h["home_win_pct"],
            "days_rest_home": 7,
            "days_rest_away": 7,
        }

        X = np.array([[feature_map.get(c, 0.0) for c in self._feature_cols]])
        proba = self._ensemble.predict_proba(X)[0]
        p_home, p_draw, p_away = float(proba[0]), float(proba[1]), float(proba[2])

        # Expected value vs market
        ev_home = ev_draw = ev_away = None
        if implied_probs:
            ip_h = implied_probs.get("home", 1/3)
            ip_d = implied_probs.get("draw", 1/3)
            ip_a = implied_probs.get("away", 1/3)
            ev_home = p_home / ip_h - 1 if ip_h else None
            ev_draw = p_draw / ip_d - 1 if ip_d else None
            ev_away = p_away / ip_a - 1 if ip_a else None

        return Prediction(
            fixture_id=fixture_id,
            home_team=home_team_name,
            away_team=away_team_name,
            p_home_win=p_home,
            p_draw=p_draw,
            p_away_win=p_away,
            ev_home=ev_home,
            ev_draw=ev_draw,
            ev_away=ev_away,
            implied_probs=implied_probs,
        )
