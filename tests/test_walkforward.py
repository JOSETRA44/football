"""Regression tests for the walk-forward experiment (docs/experimento-walkforward-regla.md)."""

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.evaluation.split import canonical_sort
from src.experiments.walkforward import (
    FORBIDDEN_FEATURES, HARD_BOUNDARY, VARIANTS, EloParams, decide, elo_diff_variant,
    margin_multiplier, restrict_before_boundary, variant_frame, walk_forward,
)
from src.features.pipeline import build_features

ROOT = Path(__file__).resolve().parent.parent


def synthetic(years=range(2016, 2025), seed=1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 0.5, 13)
    rows, mid = [], 1
    for year in years:
        for r in range(16):
            d = date(year, 3, 1) + timedelta(days=7 * r)
            perm = rng.permutation(12) + 1
            for i in range(0, 12, 2):
                h, a = int(perm[i]), int(perm[i + 1])
                intl = r >= 12
                rows.append({"match_id": mid, "match_date": d, "kick_off": None,
                             "competition_id": 2 if intl else 1, "competition_name": "I" if intl else "L",
                             "season_id": year, "season_name": str(year),
                             "home_team_id": h, "home_team_name": f"T{h}", "away_team_id": a, "away_team_name": f"T{a}",
                             "home_score": int(rng.poisson(np.exp((0 if intl else 0.25) + s[h] - s[a]))),
                             "away_score": int(rng.poisson(np.exp(s[a] - s[h]))), "match_week": r + 1})
                mid += 1
    return pl.DataFrame(rows).with_columns(pl.col("match_date").cast(pl.Date))


def feats_of(raw):
    f = canonical_sort(build_features(restrict_before_boundary(raw), with_xg=False))
    return f.with_columns((pl.col("competition_id") == 2).cast(pl.Int8).alias("neutral"))


def test_v0_elo_is_exactly_the_served_pipeline_elo():
    f = feats_of(synthetic())
    v0 = elo_diff_variant(f, EloParams()).join(f.select("match_id", pl.col("elo_diff_pre").alias("p")), on="match_id")
    assert float((v0["elo_diff_pre"] - v0["p"]).abs().max()) == 0.0


def test_variants_use_no_leaky_features_and_v0_is_baseline():
    assert VARIANTS[0].id == "V0" and VARIANTS[0].elo == EloParams() and VARIANTS[0].features == ("elo_diff_pre",)
    assert len(VARIANTS) == 7
    for v in VARIANTS:
        assert not set(v.features) & FORBIDDEN_FEATURES
        assert {"xg_home", "shots_home", "season_progress"} <= FORBIDDEN_FEATURES


def test_hard_boundary_drops_sealed_test_period():
    raw = synthetic()
    assert raw["match_date"].max() >= HARD_BOUNDARY
    kept = restrict_before_boundary(raw)
    assert kept["match_date"].max() < HARD_BOUNDARY and kept.height < raw.height


@pytest.mark.parametrize("v", VARIANTS, ids=lambda v: v.id)
def test_variant_features_ignore_current_and_future_results(v):
    raw = restrict_before_boundary(synthetic())
    cut = date(2019, 4, 12)
    rng = np.random.default_rng(5)
    fut = raw["match_date"] >= cut
    pert = raw.with_columns(
        pl.when(fut).then(pl.Series(rng.integers(0, 8, raw.height))).otherwise(pl.col("home_score")).alias("home_score"),
        pl.when(fut).then(pl.Series(rng.integers(0, 8, raw.height))).otherwise(pl.col("away_score")).alias("away_score"),
    )
    a = variant_frame(feats_of(raw), v).filter(pl.col("match_date") <= cut)
    b = variant_frame(feats_of(pert), v).filter(pl.col("match_date") <= cut)
    for c in v.features:
        np.testing.assert_allclose(a[c].fill_null(0).cast(pl.Float64).to_numpy(),
                                   b[c].fill_null(0).cast(pl.Float64).to_numpy(), err_msg=f"{v.id}:{c}")


def test_walk_forward_fits_strictly_before_each_fold_and_not_on_eval():
    f = variant_frame(feats_of(synthetic()), VARIANTS[0])
    ev, p, info = walk_forward(f, ("elo_diff_pre",))
    assert ev["match_date"].min() >= date(2018, 1, 1) and ev["match_date"].max() < HARD_BOUNDARY
    for i in info:
        assert i["fit_last"] < f"{i['fold']}-01-01" <= i["eval_first"]
    assert p.shape == (ev.height, 3) and np.allclose(p.sum(axis=1), 1)


def test_neutral_variant_changes_elo_only_with_neutral_flag():
    f = feats_of(synthetic())
    a = elo_diff_variant(f, EloParams(neutral=True))["elo_diff_pre"].to_numpy()
    b = elo_diff_variant(f.drop("neutral"), EloParams(neutral=True))["elo_diff_pre"].to_numpy()
    c = elo_diff_variant(f, EloParams())["elo_diff_pre"].to_numpy()
    assert not np.array_equal(a, c) and np.array_equal(b, c)


def test_margin_multiplier():
    assert [margin_multiplier(g) for g in (0, 1, -1, 2, 3, -5)] == [1, 1, 1, 1.5, 14 / 8, 16 / 8]


def test_decision_rule():
    res = {k: {"brier": 0.2, "log_loss": 1.0} for k in ("V0", "V1", "V2")}
    ok = {"delta": -0.003, "c": [-0.005, -0.001]}
    assert decide(299, res, {"V1": ok}, "c")["verdict"] == "no_verdict_insufficient_n"
    assert decide(500, res, {"V1": {"delta": -0.003, "c": [-0.005, 0.0001]}}, "c")["verdict"] == "negative_V0_kept"
    assert decide(500, res, {"V1": {"delta": -0.0019, "c": [-0.004, -0.001]}}, "c")["verdict"] == "negative_V0_kept"
    res_worse_ll = {**res, "V1": {"brier": 0.197, "log_loss": 1.01}}
    assert decide(500, res_worse_ll, {"V1": ok}, "c")["verdict"] == "negative_V0_kept"
    res2 = {**res, "V1": {"brier": 0.1971, "log_loss": 0.99}, "V2": {"brier": 0.1969, "log_loss": 0.99}}
    d = decide(500, res2, {"V1": ok, "V2": ok}, "c")
    assert d == {"verdict": "candidate_found_not_adopted", "winners": ["V1", "V2"], "candidate": "V2"}


def test_script_end_to_end_never_uses_2023_onwards(tmp_path):
    raw = synthetic()
    data = tmp_path / "data"
    (data / "matches" / "1").mkdir(parents=True)
    (data / "competitions.json").write_text(json.dumps(
        [{"competition_id": 1, "season_id": 1, "competition_international": False},
         {"competition_id": 2, "season_id": 1, "competition_international": True}]))
    recs = [{"match_id": r["match_id"], "match_date": r["match_date"].isoformat(), "kick_off": None,
             "competition": {"competition_id": r["competition_id"], "competition_name": r["competition_name"]},
             "season": {"season_id": r["season_id"], "season_name": r["season_name"]},
             "home_team": {"home_team_id": r["home_team_id"], "home_team_name": r["home_team_name"]},
             "away_team": {"away_team_id": r["away_team_id"], "away_team_name": r["away_team_name"]},
             "home_score": r["home_score"], "away_score": r["away_score"], "match_week": r["match_week"]}
            for r in raw.iter_rows(named=True)]
    (data / "matches" / "1" / "all.json").write_text(json.dumps(recs))
    out = tmp_path / "out"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "09_walkforward_experiment.py"),
                           "--data-dir", str(data), "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    m = json.loads((out / "walkforward.json").read_text())
    assert m["data"]["last_date_used"] < "2023-01-01"
    assert m["data"]["dropped_on_or_after_2023"] == 2 * 16 * 6
    assert m["data"]["pooled_eval_n"] == 5 * 16 * 6
    assert m["v0_elo_vs_served_pipeline_max_abs_diff"] == 0.0
    assert set(m["metrics_pooled"]) == {v.id for v in VARIANTS}
    assert m["decision"]["verdict"] in {"negative_V0_kept", "candidate_found_not_adopted", "no_verdict_insufficient_n"}
    assert (out / "walkforward.md").exists()
