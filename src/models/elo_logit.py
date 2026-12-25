"""
ELO-logit: multinomial logistic regression on the pre-match ELO difference.

This is candidate C1 of the sealed evaluation (docs/evaluacion-regla-sellada.md
§3) and the model adopted by its rule (§5). The SAME class is used by the
evaluation (scripts/07_sealed_evaluation.py) and by the API
(src/prediction/predictor.py), so the served probabilities are computed by the
code that was measured.

Parameters are stored as plain JSON (models/elo_logit_sealed.json): the
standardisation (mu, sd) and the coefficients of the logistic regression.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from config import RANDOM_SEED

FEATURE = "elo_diff_pre"
CLASSES = ("home_win", "draw", "away_win")  # label 0, 1, 2


@dataclass
class EloLogitModel:
    mu: float
    sd: float
    coef: list[float]        # one coefficient per class (single feature)
    intercept: list[float]   # one intercept per class
    metadata: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, df_fit: pl.DataFrame, target: str = "result", metadata: dict | None = None) -> EloLogitModel:
        """Same procedure as the sealed evaluation: standardise with the fit set, LR(max_iter=1000, seed 42)."""
        x = df_fit[FEATURE].to_numpy().astype(float)
        mu, sd = float(x.mean()), float(x.std() or 1.0)
        lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
        lr.fit(((x - mu) / sd).reshape(-1, 1), df_fit[target].to_numpy())
        if list(lr.classes_) != [0, 1, 2]:
            raise ValueError(f"expected classes [0, 1, 2], got {list(lr.classes_)}")
        return cls(mu=mu, sd=sd, coef=[float(c) for c in lr.coef_[:, 0]],
                   intercept=[float(b) for b in lr.intercept_], metadata=dict(metadata or {}))

    def predict_proba_diff(self, elo_diff) -> np.ndarray:
        """P(home win, draw, away win) for an array of ELO differences (home − away)."""
        z = (np.asarray(elo_diff, dtype=float).reshape(-1, 1) - self.mu) / self.sd
        logits = z * np.asarray(self.coef)[None, :] + np.asarray(self.intercept)[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        return self.predict_proba_diff(df[FEATURE].to_numpy())

    # ── persistence ────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {"model": "elo_logit", "feature": FEATURE, "classes": list(CLASSES),
                "mu": self.mu, "sd": self.sd, "coef": self.coef, "intercept": self.intercept,
                "metadata": self.metadata}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> EloLogitModel:
        d = json.loads(Path(path).read_text())
        if d.get("model") != "elo_logit" or d.get("feature") != FEATURE or tuple(d.get("classes", ())) != CLASSES:
            raise ValueError(f"{path} is not an elo_logit model file")
        if len(d["coef"]) != 3 or len(d["intercept"]) != 3 or not d["sd"] > 0:
            raise ValueError(f"{path}: malformed parameters")
        return cls(mu=float(d["mu"]), sd=float(d["sd"]), coef=[float(c) for c in d["coef"]],
                   intercept=[float(b) for b in d["intercept"]], metadata=d.get("metadata", {}))
