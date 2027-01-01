"""
Walk-forward experiment of ELO / feature variants (docs/experimento-walkforward-regla.md).

Only matches before 2023-01-01 are allowed in here: the sealed test set
(2023 → 2025-07-27) is never read. Nothing in this module is used by the API.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from config import ELO_HOME_ADVANTAGE, ELO_INITIAL, ELO_K_EARLY, ELO_K_LATE, ELO_SEASON_REGRESSION, RANDOM_SEED
from src.evaluation.metrics import brier_per_match
from src.features.pipeline import LEAKY_SAME_MATCH_COLS, TARGET_LABEL

HARD_BOUNDARY = date(2023, 1, 1)           # first day of the sealed test set
FOLDS = (2018, 2019, 2020, 2021, 2022)
MIN_POOLED_N = 300
MIN_BRIER_IMPROVEMENT = 0.002
FORBIDDEN_FEATURES = set(LEAKY_SAME_MATCH_COLS) | {"season_progress"}
FORM5 = ["form_pts_5_home", "form_pts_5_away", "form_gf_5_home", "form_gf_5_away",
         "form_ga_5_home", "form_ga_5_away"]


@dataclass(frozen=True)
class EloParams:
    k_early: float = ELO_K_EARLY
    k_late: float = ELO_K_LATE
    home_adv: float = ELO_HOME_ADVANTAGE
    regression: float = ELO_SEASON_REGRESSION
    margin: bool = False      # World-Football-Elo goal-margin multiplier
    neutral: bool = False     # no home advantage when the match is flagged neutral


@dataclass(frozen=True)
class Variant:
    id: str
    description: str
    elo: EloParams
    features: tuple[str, ...]                 # "elo_diff_pre" is the variant's own ELO diff
    extra: tuple[str, ...] = field(default=())


VARIANTS: tuple[Variant, ...] = (
    Variant("V0", "served ELO-logit (baseline)", EloParams(), ("elo_diff_pre",)),
    Variant("V1", "no calendar-year regression", EloParams(regression=0.0), ("elo_diff_pre",)),
    Variant("V2", "K x1.5 (60/30)", EloParams(k_early=60, k_late=30), ("elo_diff_pre",)),
    Variant("V3", "goal-margin K multiplier", EloParams(margin=True), ("elo_diff_pre",)),
    Variant("V4", "neutral venue: no home advantage in international competitions",
            EloParams(neutral=True), ("elo_diff_pre", "neutral")),
    Variant("V5", "V0 ELO + 5-match form", EloParams(), ("elo_diff_pre", *FORM5)),
    Variant("V6", "V0 ELO + squared ELO difference", EloParams(), ("elo_diff_pre", "elo_diff_sq")),
)


def restrict_before_boundary(df: pl.DataFrame) -> pl.DataFrame:
    out = df.filter(pl.col("match_date") < HARD_BOUNDARY)
    assert out.is_empty() or out["match_date"].max() < HARD_BOUNDARY
    return out


def margin_multiplier(goal_diff: int) -> float:
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0


def elo_diff_variant(matches: pl.DataFrame, p: EloParams) -> pl.DataFrame:
    """
    Same loop as src.features.elo.compute_elo_features (pre-match rating recorded
    before the update, regression at a team's first match of a new calendar
    year), parametrised. Returns match_id + elo_diff_pre.
    """
    df = matches.sort("match_date")
    ratings: dict[int, float] = {}
    season_count: dict[tuple, int] = {}
    last_year: dict[int, int] = {}
    get = lambda t: ratings.get(t, ELO_INITIAL)  # noqa: E731
    out: list[float] = []
    has_neutral = "neutral" in df.columns
    for row in df.iter_rows(named=True):
        h, a, year = row["home_team_id"], row["away_team_id"], row["match_date"].year
        for t in (h, a):
            ly = last_year.get(t)
            if ly is not None and year > ly and t in ratings:
                ratings[t] = ratings[t] * (1.0 - p.regression) + ELO_INITIAL * p.regression
            last_year[t] = year
        out.append(get(h) - get(a))
        hs, as_ = row["home_score"], row["away_score"]
        if hs is None or as_ is None:
            continue
        neutral = p.neutral and has_neutral and bool(row["neutral"])
        exp_h = 1.0 / (1.0 + 10 ** ((get(a) - (get(h) + (0.0 if neutral else p.home_adv))) / 400.0))
        act_h = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        g = margin_multiplier(hs - as_) if p.margin else 1.0
        sid = row["season_id"]
        k_h = (p.k_early if season_count.get((h, sid), 0) < 10 else p.k_late) * g
        k_a = (p.k_early if season_count.get((a, sid), 0) < 10 else p.k_late) * g
        new_h = get(h) + k_h * (act_h - exp_h)
        new_a = get(a) + k_a * ((1.0 - act_h) - (1.0 - exp_h))
        ratings[h], ratings[a] = new_h, new_a
        season_count[(h, sid)] = season_count.get((h, sid), 0) + 1
        season_count[(a, sid)] = season_count.get((a, sid), 0) + 1
    return pl.DataFrame({"match_id": df["match_id"], "elo_diff_pre": pl.Series(out, dtype=pl.Float64)})


def variant_frame(feats: pl.DataFrame, v: Variant) -> pl.DataFrame:
    """Model matrix of a variant: the pipeline frame with elo_diff_pre replaced by the variant's ELO."""
    assert not (set(v.features) & FORBIDDEN_FEATURES)
    elo = elo_diff_variant(feats, v.elo)
    df = feats.drop("elo_diff_pre").join(elo, on="match_id", how="left")
    df = df.with_columns((pl.col("elo_diff_pre") ** 2).alias("elo_diff_sq"))
    return df.sort(["match_date", "match_id"])


def fit_predict(fit: pl.DataFrame, ev: pl.DataFrame, cols: tuple[str, ...]) -> np.ndarray:
    X = fit.select(cols).fill_null(0).to_numpy().astype(float)
    Xe = ev.select(cols).fill_null(0).to_numpy().astype(float)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    lr.fit((X - mu) / sd, fit[TARGET_LABEL].to_numpy())
    assert list(lr.classes_) == [0, 1, 2]
    return lr.predict_proba((Xe - mu) / sd)


def walk_forward(df: pl.DataFrame, cols: tuple[str, ...], folds=FOLDS):
    """Returns (pooled eval frame, pooled probabilities, per-fold info)."""
    assert df["match_date"].max() < HARD_BOUNDARY
    evs, probs, info = [], [], []
    for y in folds:
        start, end = date(y, 1, 1), date(y + 1, 1, 1)
        fit = df.filter(pl.col("match_date") < start)
        ev = df.filter((pl.col("match_date") >= start) & (pl.col("match_date") < end))
        if ev.is_empty():
            info.append({"fold": y, "n_fit": fit.height, "n_eval": 0})
            continue
        assert fit["match_date"].max() < start <= ev["match_date"].min()
        evs.append(ev)
        probs.append(fit_predict(fit, ev, cols))
        info.append({"fold": y, "n_fit": fit.height, "n_eval": ev.height,
                     "fit_last": str(fit["match_date"].max()), "eval_first": str(ev["match_date"].min()),
                     "eval_last": str(ev["match_date"].max())})
    return pl.concat(evs), np.vstack(probs), info


def paired_bootstrap(y, pa, pb, levels=(0.95,), n_boot: int = 2000, seed: int = 42) -> dict:
    """Δ = Brier(a) − Brier(b) with percentile CIs at the requested levels (same resampling as metrics.py)."""
    d = brier_per_match(y, pa) - brier_per_match(y, pb)
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    out = {"delta": float(d.mean()), "n_boot": n_boot, "seed": seed}
    for lv in levels:
        lo, hi = np.percentile(boots, [100 * (1 - lv) / 2, 100 * (1 + lv) / 2])
        out[f"ci{lv * 100:.2f}"] = [float(lo), float(hi)]
    return out


def decide(pooled_n: int, results: dict, boots: dict, ci_key: str) -> dict:
    """Pre-registered rule §5. results[vid] = metrics, boots[vid] = bootstrap vs V0."""
    if pooled_n < MIN_POOLED_N:
        return {"verdict": "no_verdict_insufficient_n", "winners": [], "candidate": None}
    base_ll = results["V0"]["log_loss"]
    winners = [vid for vid, b in boots.items()
               if b["delta"] <= -MIN_BRIER_IMPROVEMENT and b[ci_key][1] < 0
               and results[vid]["log_loss"] <= base_ll]
    if not winners:
        return {"verdict": "negative_V0_kept", "winners": [], "candidate": None}
    nfeat = {v.id: len(v.features) for v in VARIANTS}
    cand = sorted(winners, key=lambda v: (round(results[v]["brier"], 4), nfeat[v], v))[0]
    return {"verdict": "candidate_found_not_adopted", "winners": winners, "candidate": cand}
