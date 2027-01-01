"""
Single confirmatory measurement of V3 on the sealed test set
(docs/confirmacion-v3-regla.md). Mirror of the served pipeline
(scripts/07_sealed_evaluation.py, C1); the only difference is the ELO update
of V3 (K x goal-margin multiplier).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from src.evaluation import metrics as M
from src.evaluation.split import canonical_sort, temporal_split
from src.experiments.walkforward import VARIANTS, EloParams, elo_diff_variant
from src.features.pipeline import TARGET_LABEL, build_features
from src.models.elo_logit import EloLogitModel
from src.prediction.predictor import clean_matches

FIT_BOUNDARY = date(2023, 1, 1)
V3_PARAMS = next(v for v in VARIANTS if v.id == "V3").elo
REFERENCE_BRIER = 0.18791968206804044   # C1 of sealed run 51736293611
REFERENCE_N = 1060
TOL = 1e-9
MIN_BRIER_IMPROVEMENT = 0.002


def _with_elo(df: pl.DataFrame, mapping: dict[int, float]) -> pl.DataFrame:
    return df.with_columns(pl.col("match_id").replace_strict(mapping, return_dtype=pl.Float64).alias("elo_diff_pre"))


def decide(boot: dict, ll_v3: float, ll_base: float) -> bool:
    return boot["delta"] <= -MIN_BRIER_IMPROVEMENT and boot["ci95_high"] < 0 and ll_v3 <= ll_base


def run(raw: pl.DataFrame, served: EloLogitModel | None, fixture: pl.DataFrame | None,
        reference_brier: float = REFERENCE_BRIER, reference_n: int | None = REFERENCE_N) -> dict:
    assert V3_PARAMS == EloParams(margin=True)
    feats = canonical_sort(build_features(clean_matches(raw), with_xg=False))
    train, val, test = temporal_split(feats)
    fit_all = pl.concat([train, val])
    assert fit_all["match_date"].max() < FIT_BOUNDARY <= test["match_date"].min()
    y = test[TARGET_LABEL].to_numpy()

    # Baseline = served procedure, reproduced in this run
    base = EloLogitModel.fit(fit_all, TARGET_LABEL)
    p_base = base.predict_proba(test)

    v0 = elo_diff_variant(feats, EloParams()).join(
        feats.select("match_id", pl.col("elo_diff_pre").alias("pipe")), on="match_id")
    checks = {"v0_elo_vs_pipeline_max_abs_diff": float((v0["elo_diff_pre"] - v0["pipe"]).abs().max())}
    checks["baseline_brier"] = M.brier(y, p_base)
    checks["baseline_brier_abs_diff_vs_reference"] = abs(checks["baseline_brier"] - reference_brier)
    checks["test_n"] = int(len(y))
    if served is not None:
        checks["params_max_abs_diff_vs_served"] = max(
            abs(base.mu - served.mu), abs(base.sd - served.sd),
            *(abs(a - b) for a, b in zip(base.coef, served.coef)),
            *(abs(a - b) for a, b in zip(base.intercept, served.intercept)))
    if fixture is not None:
        ref = test.select("match_id").join(fixture, on="match_id", how="left", maintain_order="left")
        cols = [f"C1_elo_logit_p{j}" for j in range(3)]
        covered = ref.height == test.height and ref.select(cols).null_count().sum_horizontal().item() == 0
        checks["fixture_covers_test"] = bool(covered)
        checks["probs_max_abs_diff_vs_fixture"] = (
            float(np.abs(ref.select(cols).to_numpy() - p_base).max()) if covered else float("inf"))
    ok = (checks["v0_elo_vs_pipeline_max_abs_diff"] == 0.0
          and checks["baseline_brier_abs_diff_vs_reference"] <= TOL
          and (reference_n is None or checks["test_n"] == reference_n)
          and checks.get("params_max_abs_diff_vs_served", 0.0) <= TOL
          and checks.get("probs_max_abs_diff_vs_fixture", 0.0) <= TOL)
    checks["baseline_reproduced"] = bool(ok)

    out = {"checks": checks, "n_fit": fit_all.height, "fit_last_date": str(fit_all["match_date"].max()),
           "test_first_date": str(test["match_date"].min()), "test_last_date": str(test["match_date"].max())}
    if not ok:
        out["verdict"] = "stopped_baseline_not_reproduced"
        return out

    # V3: identical procedure, only the ELO update differs
    e3 = elo_diff_variant(feats, V3_PARAMS)
    elo3 = dict(zip(e3["match_id"].to_list(), e3["elo_diff_pre"].to_list()))
    v3 = EloLogitModel.fit(_with_elo(fit_all, elo3), TARGET_LABEL)
    test3 = _with_elo(test, elo3)
    p_v3 = v3.predict_proba(test3)

    r_base, r_v3 = M.summarize(y, p_base), M.summarize(y, p_v3)
    boot = M.paired_bootstrap_brier_diff(y, p_v3, p_base)
    adoptable = decide(boot, r_v3["log_loss"], r_base["log_loss"])
    keep = ("n", "brier", "brier_sum", "log_loss", "accuracy", "ece_mean")
    out.update({
        "metrics_test": {"served_C1": {k: r_base[k] for k in keep}, "V3": {k: r_v3[k] for k in keep}},
        "bootstrap_delta_brier_V3_minus_served": boot,
        "criterion": {"delta_le": -MIN_BRIER_IMPROVEMENT, "ci95_high_lt": 0.0, "log_loss_not_worse": True,
                      "delta_ok": boot["delta"] <= -MIN_BRIER_IMPROVEMENT, "ci_ok": boot["ci95_high"] < 0,
                      "log_loss_ok": r_v3["log_loss"] <= r_base["log_loss"]},
        "verdict": "V3_adoptable_candidate" if adoptable else "negative_served_kept",
        "v3_model": v3, "predictions": {"match_id": test["match_id"].to_list(), "served": p_base, "V3": p_v3},
    })
    return out
