"""
Served model (ELO-logit) = evaluated model. Synthetic data only; the check on
the real pinned StatsBomb data is scripts/08_serving_parity.py (GitHub Actions).
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression

from config import RANDOM_SEED
from src.evaluation.split import canonical_sort
from src.features.pipeline import TARGET_LABEL, build_features
from src.models.elo_logit import EloLogitModel
from src.prediction.predictor import Predictor, UnknownTeamError

ROOT = Path(__file__).resolve().parent.parent
CUTOFF = date(2021, 12, 31)
NEWCOMER = 99  # first match on 2023-03-01


def synthetic(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, 0.5, 11)
    rows, mid = [], 1
    for year in range(2019, 2024):
        for r in range(20):
            d = date(year, 2, 1) + timedelta(days=7 * r)
            perm = rng.permutation(10) + 1
            pairs = [(int(perm[i]), int(perm[i + 1])) for i in range(0, 10, 2)]
            if d == date(2023, 3, 1) or (year == 2023 and d > date(2023, 3, 1) and r % 2 == 0):
                pairs[0] = (NEWCOMER, pairs[0][1])
            for h, a in pairs:
                sh, sa = strength[h % 11], strength[a % 11]
                rows.append({
                    "match_id": mid, "match_date": d, "kick_off": "18:00:00.000",
                    "competition_id": 1, "competition_name": "Synthetic", "season_id": year,
                    "season_name": str(year), "home_team_id": h, "home_team_name": f"T{h}",
                    "away_team_id": a, "away_team_name": f"T{a}",
                    "home_score": int(rng.poisson(np.exp(0.25 + sh - sa))),
                    "away_score": int(rng.poisson(np.exp(sa - sh))),
                    "match_week": r + 1, "stadium_name": None, "competition_stage": "Regular Season",
                })
                mid += 1
    return pl.DataFrame(rows).with_columns(
        pl.col(c).cast(pl.Int32) for c in ("match_id", "competition_id", "season_id", "home_team_id", "away_team_id")
    ).with_columns(pl.col(c).cast(pl.Int16) for c in ("home_score", "away_score", "match_week"))


@pytest.fixture(scope="module")
def data():
    raw = synthetic()
    feats = canonical_sort(build_features(raw, with_xg=False))
    model = EloLogitModel.fit(feats.filter(pl.col("match_date") <= CUTOFF), TARGET_LABEL,
                              metadata={"fit_period": f"<= {CUTOFF}"})
    return raw, feats, model, Predictor(raw, model)


def test_softmax_equals_sklearn_predict_proba(data):
    _, feats, model, _ = data
    fit = feats.filter(pl.col("match_date") <= CUTOFF)
    x = fit["elo_diff_pre"].to_numpy()
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(
        ((x - x.mean()) / x.std()).reshape(-1, 1), fit[TARGET_LABEL].to_numpy())
    grid = np.linspace(-600, 600, 241)
    np.testing.assert_allclose(model.predict_proba_diff(grid),
                               lr.predict_proba(((grid - x.mean()) / x.std()).reshape(-1, 1)), atol=1e-12)


def test_served_equals_evaluated_for_every_later_match(data):
    """Predicting each post-cutoff match with as_of = its date reproduces the evaluation exactly."""
    _, feats, model, pred = data
    later = feats.filter(pl.col("match_date") > CUTOFF)
    expected = model.predict_proba(later)
    n_cmp = n_years = 0
    for i, r in enumerate(later.iter_rows(named=True)):
        if NEWCOMER in (r["home_team_id"], r["away_team_id"]) and r["match_date"] == date(2023, 3, 1):
            continue  # cold start: covered below
        p = pred.predict(r["home_team_id"], r["away_team_id"], as_of=r["match_date"])
        assert p.elo_diff == pytest.approx(r["elo_diff_pre"], abs=1e-9)
        np.testing.assert_allclose([p.p_home_win, p.p_draw, p.p_away_win], expected[i], atol=1e-12)
        n_cmp += 1
        n_years = max(n_years, r["match_date"].year)
    assert n_cmp >= 150 and n_years == 2023  # crosses 2 calendar-year ELO regressions


def test_results_on_or_after_as_of_and_match_stats_do_not_change_prediction(data):
    raw, _, model, pred = data
    as_of = date(2022, 6, 4)
    later = raw["match_date"] >= as_of
    rng = np.random.default_rng(7)
    perturbed = raw.with_columns(
        pl.when(later).then(pl.Series(rng.integers(0, 9, raw.height))).otherwise(pl.col("home_score"))
          .cast(pl.Int16).alias("home_score"),
        pl.when(later).then(pl.Series(rng.integers(0, 9, raw.height))).otherwise(pl.col("away_score"))
          .cast(pl.Int16).alias("away_score"),
        pl.Series("xg_home", rng.random(raw.height) * 4), pl.Series("shots_home", rng.integers(0, 30, raw.height)),
    )
    p2 = Predictor(perturbed, model)
    for h, a in [(1, 2), (3, 4), (5, 10)]:
        assert pred.predict(h, a, as_of=as_of).to_dict() == p2.predict(h, a, as_of=as_of).to_dict()


def test_team_without_history_is_refused_not_given_1500(data):
    _, _, _, pred = data
    with pytest.raises(UnknownTeamError) as e:
        pred.predict(NEWCOMER, 1, as_of=date(2023, 3, 1))  # its first match day
    assert e.value.team_ids == [NEWCOMER]
    with pytest.raises(UnknownTeamError) as e:
        pred.predict(123456, 654321, as_of=date(2023, 1, 1))
    assert e.value.team_ids == [123456, 654321]
    p = pred.predict(NEWCOMER, 1, as_of=date(2023, 3, 2))  # after one match: served
    assert p.home_matches_before == 1
    with pytest.raises(ValueError):
        pred.predict(1, 1)


def test_model_json_roundtrip(tmp_path, data):
    _, _, model, _ = data
    model.save(tmp_path / "m.json")
    m2 = EloLogitModel.load(tmp_path / "m.json")
    assert m2 == model
    np.testing.assert_array_equal(m2.predict_proba_diff([-100, 0, 250]), model.predict_proba_diff([-100, 0, 250]))


def test_committed_served_model_file():
    m = EloLogitModel.load(ROOT / "models" / "elo_logit_sealed.json")
    assert m.metadata["fit_period"] == "<= 2022-12-31"
    assert m.metadata["open_data_commit"] == "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
    assert m.metadata["test_metrics"]["n"] == 1060
    p = m.predict_proba_diff([-300, 0, 300])
    assert np.allclose(p.sum(axis=1), 1) and p[0, 0] < p[1, 0] < p[2, 0]  # P(home) rises with ELO diff


def test_parity_fixture_is_the_sealed_c1_output():
    ref = pl.read_csv(ROOT / "tests" / "fixtures" / "sealed_run_51736293611_c1_test_predictions.csv")
    assert ref.height == 1060 and ref["match_id"].n_unique() == 1060
    np.testing.assert_allclose(ref.select(pl.exclude("match_id")).to_numpy().sum(axis=1), 1, atol=1e-12)


# ── API ────────────────────────────────────────────────────────────────────

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import app  # noqa: E402


@pytest.fixture
def client(data):
    app.state.predictor, app.state.load_error = data[3], None
    with TestClient(app) as c:
        yield c
    app.state.predictor = None


def test_api_serves_elo_logit_with_unrounded_evaluated_probabilities(client, data):
    _, _, _, pred = data
    r = client.get("/predict/teams", params={"home_id": 3, "away_id": 7, "as_of": "2023-05-01"})
    assert r.status_code == 200, r.text
    body = r.json()
    p = pred.predict(3, 7, as_of=date(2023, 5, 1))
    assert body["probabilities"] == {"home_win": p.p_home_win, "draw": p.p_draw, "away_win": p.p_away_win}
    assert body["model"]["name"] == "elo_logit"
    assert body["as_of"] == "2023-05-01" and body["ratings_through"] < "2023-05-01"
    assert body["home_team"]["matches_before"] > 0
    assert not any(k in body for k in ("expected_value", "implied_market_probs", "score_prediction"))
    assert client.get("/health").json()["model"] == "elo_logit"
    assert any("73%" in s for s in client.get("/model").json()["limits"])


def test_api_refuses_team_without_history_with_explicit_422(client):
    r = client.get("/predict/teams", params={"home_id": NEWCOMER, "away_id": 1, "as_of": "2023-02-01"})
    assert r.status_code == 422
    d = r.json()["detail"]
    assert d["error"] == "no_elo_history" and d["team_ids"] == [NEWCOMER]
    assert "probabilities" not in r.json()
    assert client.get("/predict/teams", params={"home_id": 1, "away_id": 1}).status_code == 422


def test_api_teams_lists_history(client):
    teams = client.get("/teams").json()
    assert teams["count"] == 11 and {t["id"] for t in teams["teams"]} >= {1, NEWCOMER}


def test_api_without_data_reports_503_not_a_guess(tmp_path, monkeypatch):
    monkeypatch.setenv("STATSBOMB_DATA_DIR", str(tmp_path))
    app.state.predictor = None
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["model_loaded"] is False and "not found" in h["load_error"]
        assert c.get("/predict/teams", params={"home_id": 1, "away_id": 2}).status_code == 503
    app.state.predictor = None
