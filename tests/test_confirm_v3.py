"""Regression tests for the V3 confirmatory measurement (docs/confirmacion-v3-regla.md)."""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.experiments.confirm_v3 import V3_PARAMS, decide, run
from src.experiments.walkforward import EloParams
from src.models import elo_logit
from tests.test_walkforward import synthetic

ROOT = Path(__file__).resolve().parent.parent


def raw_data(seed=1):
    return synthetic(years=range(2017, 2025), seed=seed).with_columns(
        pl.col(c).cast(pl.Int32) for c in ("match_id", "competition_id", "season_id", "home_team_id", "away_team_id")
    ).with_columns(pl.col(c).cast(pl.Int16) for c in ("home_score", "away_score", "match_week"))


def write_open_data(raw: pl.DataFrame, root: Path) -> None:
    (root / "matches" / "1").mkdir(parents=True)
    recs = [{"match_id": r["match_id"], "match_date": r["match_date"].isoformat(), "kick_off": None,
             "competition": {"competition_id": r["competition_id"], "competition_name": r["competition_name"]},
             "season": {"season_id": r["season_id"], "season_name": r["season_name"]},
             "home_team": {"home_team_id": r["home_team_id"], "home_team_name": r["home_team_name"]},
             "away_team": {"away_team_id": r["away_team_id"], "away_team_name": r["away_team_name"]},
             "home_score": r["home_score"], "away_score": r["away_score"], "match_week": r["match_week"]}
            for r in raw.iter_rows(named=True)]
    (root / "matches" / "1" / "all.json").write_text(json.dumps(recs))


def test_v3_is_exactly_the_walkforward_v3_and_model_has_one_pre_match_feature():
    assert V3_PARAMS == EloParams(margin=True)
    assert elo_logit.FEATURE == "elo_diff_pre"


def test_fit_is_pre_2023_and_baseline_checked_before_any_verdict():
    raw = raw_data()
    first = run(raw, None, None, reference_brier=0.0, reference_n=None)
    assert first["verdict"] == "stopped_baseline_not_reproduced" and "metrics_test" not in first
    assert first["fit_last_date"] < "2023-01-01" <= first["test_first_date"]
    res = run(raw, None, None, reference_brier=first["checks"]["baseline_brier"], reference_n=None)
    assert res["checks"]["baseline_reproduced"] and res["checks"]["v0_elo_vs_pipeline_max_abs_diff"] == 0.0
    assert res["verdict"] in {"V3_adoptable_candidate", "negative_served_kept"}
    assert res["metrics_test"]["V3"]["n"] == res["checks"]["test_n"]


def test_current_and_future_results_do_not_change_earlier_test_predictions():
    raw = raw_data()
    cut = date(2023, 5, 1)
    rng = np.random.default_rng(3)
    fut = raw["match_date"] >= cut
    pert = raw.with_columns(
        pl.when(fut).then(pl.Series(rng.integers(0, 8, raw.height))).otherwise(pl.col("home_score")).cast(pl.Int16).alias("home_score"),
        pl.when(fut).then(pl.Series(rng.integers(0, 8, raw.height))).otherwise(pl.col("away_score")).cast(pl.Int16).alias("away_score"),
        pl.Series("xg_home", rng.random(raw.height) * 4), pl.Series("shots_home", rng.integers(0, 30, raw.height)),
    )
    ref = run(raw, None, None, reference_brier=run(raw, None, None, 0.0, None)["checks"]["baseline_brier"], reference_n=None)
    ref_p = run(pert, None, None, reference_brier=run(pert, None, None, 0.0, None)["checks"]["baseline_brier"], reference_n=None)
    assert ref["v3_model"] == ref_p["v3_model"]                     # fit untouched by test-period results
    dates = raw.filter(pl.col("match_date") >= date(2023, 1, 1)).sort(["match_date", "match_id"])
    ids_before = set(raw.filter((pl.col("match_date") >= date(2023, 1, 1)) & (pl.col("match_date") < cut))["match_id"].to_list())
    for k in ("served", "V3"):
        a = {m: p for m, p in zip(ref["predictions"]["match_id"], ref["predictions"][k])}
        b = {m: p for m, p in zip(ref_p["predictions"]["match_id"], ref_p["predictions"][k])}
        assert ids_before and all(np.array_equal(a[m], b[m]) for m in ids_before), k
        assert any(not np.array_equal(a[m], b[m]) for m in a if m not in ids_before)  # later ones do move
    assert len(dates) > len(ids_before)


def test_decision_criterion():
    b = {"delta": -0.0021, "ci95_high": -0.0001}
    assert decide(b, 0.95, 0.96)
    assert not decide({**b, "delta": -0.0019}, 0.95, 0.96)
    assert not decide({**b, "ci95_high": 0.0}, 0.95, 0.96)
    assert not decide(b, 0.9601, 0.96)


def test_script_stops_without_verdict_when_served_baseline_is_not_reproduced(tmp_path):
    write_open_data(raw_data(), tmp_path / "data")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_confirm_v3.py"), "--data-dir",
                           str(tmp_path / "data"), "--out", str(tmp_path / "o")], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 2, proc.stderr[-3000:]
    m = json.loads((tmp_path / "o" / "confirm_v3.json").read_text())
    assert m["verdict"] == "stopped_baseline_not_reproduced" and "metrics_test" not in m
    assert not (tmp_path / "o" / "elo_logit_v3_model.json").exists()


def test_script_end_to_end_measures_when_baseline_matches(tmp_path):
    raw = raw_data()
    write_open_data(raw, tmp_path / "data")
    bb = run(raw, None, None, 0.0, None)["checks"]["baseline_brier"]
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_confirm_v3.py"), "--data-dir", str(tmp_path / "data"),
                           "--out", str(tmp_path / "o"), "--no-served-checks", "--reference-brier", repr(bb)],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    m = json.loads((tmp_path / "o" / "confirm_v3.json").read_text())
    assert m["verdict"] in {"V3_adoptable_candidate", "negative_served_kept"} and m["served_checks"] is False
    assert (tmp_path / "o" / "elo_logit_v3_model.json").exists() and (tmp_path / "o" / "test_predictions_v3.csv").exists()
