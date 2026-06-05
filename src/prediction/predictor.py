"""
Core predictor: given two team IDs, builds features in real-time
and returns calibrated 1X2 probabilities + Dixon-Coles score matrix.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import joblib

from config import MODELS_DIR, FEATURES_DIR, EWMA_ALPHA_SHORT, EWMA_ALPHA_LONG
from src.models.ensemble import StackingEnsemble
from src.models.score_model import ScorePredictor, ScorePrediction
from src.features.elo import EloEngine


@dataclass
class Prediction:
    fixture_id: int | None
    home_team: str
    away_team: str
    p_home_win: float
    p_draw: float
    p_away_win: float
    ev_home: float | None = None
    ev_draw: float | None = None
    ev_away: float | None = None
    implied_probs: dict | None = None
    score_prediction: ScorePrediction | None = None

    def to_dict(self) -> dict:
        result = {
            "fixture_id": self.fixture_id,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "probabilities": {
                "home_win": round(self.p_home_win, 4),
                "draw":     round(self.p_draw, 4),
                "away_win": round(self.p_away_win, 4),
            },
            "expected_value": {
                "home": round(self.ev_home, 4) if self.ev_home is not None else None,
                "draw": round(self.ev_draw, 4) if self.ev_draw is not None else None,
                "away": round(self.ev_away, 4) if self.ev_away is not None else None,
            },
            "implied_market_probs": self.implied_probs,
            "score_prediction": self.score_prediction.to_dict() if self.score_prediction else None,
        }
        return result


class Predictor:
    _instance: Predictor | None = None

    def __init__(self):
        self._ensemble, self._feature_cols = StackingEnsemble.load()
        self._score_predictor = ScorePredictor.load()
        self._training_set = pl.read_parquet(FEATURES_DIR / "training_set.parquet")
        self._elo, self._elo_momentum = self._rebuild_elo()

    @classmethod
    def get(cls) -> Predictor:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _rebuild_elo(self) -> tuple[EloEngine, dict[int, float]]:
        """
        Replay all historical matches to get current ELO ratings + per-team momentum.
        Momentum = current ELO - pre-match ELO from 3 matches ago.
        """
        df = self._training_set.sort("match_date")
        engine = EloEngine()
        team_elo_history: dict[int, deque] = {}

        for row in df.iter_rows(named=True):
            h, a = row["home_team_id"], row["away_team_id"]
            if row["home_score"] is not None and row["away_score"] is not None:
                pre_h = engine._get(h)
                pre_a = engine._get(a)
                for team_id, pre_elo in ((h, pre_h), (a, pre_a)):
                    hist = team_elo_history.setdefault(team_id, deque(maxlen=4))
                    hist.append(pre_elo)
                engine.update(h, a, row["home_score"], row["away_score"], row["season_id"])

        momentum: dict[int, float] = {}
        for team_id, hist in team_elo_history.items():
            curr = engine._get(team_id)
            momentum[team_id] = curr - hist[-3] if len(hist) >= 3 else 0.0

        return engine, momentum

    def _get_recent_matches(self, team_id: int, n: int = 20) -> pl.DataFrame:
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
        return pl.concat([home, away]).sort("match_date").tail(n)

    def _compute_form(self, team_id: int, n: int) -> dict:
        combined = self._get_recent_matches(team_id, n)
        if len(combined) == 0:
            return {"pts": 0.0, "gf": 0.0, "ga": 0.0, "xgf": 0.0, "xga": 0.0}

        pts_list = []
        for r in combined.iter_rows(named=True):
            if r["gf"] > r["ga"]:      pts_list.append(3)
            elif r["gf"] == r["ga"]:   pts_list.append(1)
            else:                       pts_list.append(0)

        return {
            "pts":  float(np.mean(pts_list)),
            "gf":   float(combined["gf"].mean() or 0.0),
            "ga":   float(combined["ga"].mean() or 0.0),
            "xgf":  float(combined["xgf"].mean() or 0.0),
            "xga":  float(combined["xga"].mean() or 0.0),
        }

    def _compute_ewma_form(self, team_id: int, alpha: float) -> dict:
        """EWMA over the team's recent match history (last 20 matches)."""
        combined = self._get_recent_matches(team_id, 20)
        if len(combined) == 0:
            return {"pts": 0.0, "gf": 0.0, "ga": 0.0, "xgf": 0.0, "xga": 0.0}

        ewma: dict[str, float | None] = {"pts": None, "gf": None, "ga": None, "xgf": None, "xga": None}
        for r in combined.iter_rows(named=True):
            pts = 3 if r["gf"] > r["ga"] else (1 if r["gf"] == r["ga"] else 0)
            vals = {"pts": float(pts), "gf": float(r["gf"] or 0), "ga": float(r["ga"] or 0),
                    "xgf": float(r["xgf"] or 0), "xga": float(r["xga"] or 0)}
            for k in ewma:
                ewma[k] = vals[k] if ewma[k] is None else alpha * vals[k] + (1 - alpha) * ewma[k]

        return {k: float(v or 0.0) for k, v in ewma.items()}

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

        form_h   = self._compute_form(home_team_id, 5)
        form_a   = self._compute_form(away_team_id, 5)
        form_h10 = self._compute_form(home_team_id, 10)
        form_a10 = self._compute_form(away_team_id, 10)
        ewma_h_s = self._compute_ewma_form(home_team_id, EWMA_ALPHA_SHORT)
        ewma_a_s = self._compute_ewma_form(away_team_id, EWMA_ALPHA_SHORT)
        ewma_h_l = self._compute_ewma_form(home_team_id, EWMA_ALPHA_LONG)
        ewma_a_l = self._compute_ewma_form(away_team_id, EWMA_ALPHA_LONG)
        h2h = self._get_h2h(home_team_id, away_team_id)

        feature_map = {
            # ELO
            "elo_home_pre":      elo_h,
            "elo_away_pre":      elo_a,
            "elo_diff_pre":      elo_h - elo_a,
            "elo_momentum_home": self._elo_momentum.get(home_team_id, 0.0),
            "elo_momentum_away": self._elo_momentum.get(away_team_id, 0.0),
            # Rolling form 5
            "form_pts_5_home":   form_h["pts"],
            "form_pts_5_away":   form_a["pts"],
            "form_gf_5_home":    form_h["gf"],
            "form_ga_5_home":    form_h["ga"],
            "form_gf_5_away":    form_a["gf"],
            "form_ga_5_away":    form_a["ga"],
            "form_xgf_5_home":   form_h["xgf"],
            "form_xga_5_home":   form_h["xga"],
            "form_xgf_5_away":   form_a["xgf"],
            "form_xga_5_away":   form_a["xga"],
            # Rolling form 10
            "form_pts_10_home":  form_h10["pts"],
            "form_pts_10_away":  form_a10["pts"],
            "form_gf_10_home":   form_h10["gf"],
            "form_ga_10_home":   form_h10["ga"],
            "form_gf_10_away":   form_a10["gf"],
            "form_ga_10_away":   form_a10["ga"],
            # EWMA form (short)
            "form_ewma_pts_s_home":  ewma_h_s["pts"],
            "form_ewma_pts_s_away":  ewma_a_s["pts"],
            "form_ewma_gf_s_home":   ewma_h_s["gf"],
            "form_ewma_ga_s_home":   ewma_h_s["ga"],
            "form_ewma_gf_s_away":   ewma_a_s["gf"],
            "form_ewma_ga_s_away":   ewma_a_s["ga"],
            "form_ewma_xgf_s_home":  ewma_h_s["xgf"],
            "form_ewma_xga_s_home":  ewma_h_s["xga"],
            "form_ewma_xgf_s_away":  ewma_a_s["xgf"],
            "form_ewma_xga_s_away":  ewma_a_s["xga"],
            # EWMA form (long)
            "form_ewma_pts_l_home":  ewma_h_l["pts"],
            "form_ewma_pts_l_away":  ewma_a_l["pts"],
            "form_ewma_gf_l_home":   ewma_h_l["gf"],
            "form_ewma_ga_l_home":   ewma_h_l["ga"],
            "form_ewma_gf_l_away":   ewma_a_l["gf"],
            "form_ewma_ga_l_away":   ewma_a_l["ga"],
            # xG (unavailable at inference time, use 0)
            "xg_home": 0.0, "xg_away": 0.0,
            "shots_home": 0, "shots_away": 0,
            "shots_on_target_home": 0, "shots_on_target_away": 0,
            # H2H
            "h2h_home_wins":    h2h["home_wins"],
            "h2h_away_wins":    h2h["away_wins"],
            "h2h_draws":        h2h["draws"],
            "h2h_total":        h2h["total"],
            "h2h_home_win_pct": h2h["home_win_pct"],
            # Rest / season (neutral defaults)
            "days_rest_home": 7,
            "days_rest_away": 7,
            "season_progress": 0.5,
            "days_since_season_start": 90,
        }

        X = np.array([[feature_map.get(c, 0.0) for c in self._feature_cols]])
        proba = self._ensemble.predict_proba(X)[0]
        p_home, p_draw, p_away = float(proba[0]), float(proba[1]), float(proba[2])

        # EV vs market odds
        ev_home = ev_draw = ev_away = None
        if implied_probs:
            ip_h = implied_probs.get("home", 1/3)
            ip_d = implied_probs.get("draw", 1/3)
            ip_a = implied_probs.get("away", 1/3)
            ev_home = p_home / ip_h - 1 if ip_h else None
            ev_draw = p_draw / ip_d - 1 if ip_d else None
            ev_away = p_away / ip_a - 1 if ip_a else None

        # Score prediction (Dixon-Coles)
        score_pred = None
        if self._score_predictor is not None:
            score_feature_cols = self._score_predictor.feature_cols
            X_score = np.array([[feature_map.get(c, 0.0) for c in score_feature_cols]])
            score_pred = self._score_predictor.predict(X_score)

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
            score_prediction=score_pred,
        )
