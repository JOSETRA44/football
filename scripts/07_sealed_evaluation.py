"""
Sealed out-of-sample evaluation (docs/evaluacion-regla-sellada.md).

Reads StatsBomb open-data match files (match level only), builds pre-match
features, fits baselines and candidates with the sealed split, and writes
metrics.json, metrics.md and test_predictions.csv to --out.

Usage:
    python scripts/07_sealed_evaluation.py --data-dir open-data/data --out results/
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import polars as pl

from config import RANDOM_SEED
from src.data.statsbomb.loader import load_matches
from src.features.pipeline import FEATURE_COLS, TARGET_LABEL, build_features
from src.models.train import train_xgboost, train_lightgbm, xy, time_decay_weights
from src.models.ensemble import StackingEnsemble
from src.models.elo_logit import EloLogitModel
from src.evaluation import metrics as M
from src.evaluation.split import (
    TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END, canonical_sort, temporal_split,
)
from src.evaluation.decision import (
    beats, adoption_verdict, readme_claim_reproduced, README_CLAIM, MIN_BRIER_IMPROVEMENT,
)

# Feature list of the original pipeline (commit f3f8dca). Used ONLY for the
# non-adoptable diagnostic D1. At match level xg/shots columns are all 0.
ORIGINAL_FEATURE_COLS = FEATURE_COLS[:-1] + [
    "xg_home", "xg_away", "shots_home", "shots_away",
    "shots_on_target_home", "shots_on_target_away",
    "season_progress", "days_since_season_start_orig",
]


def add_original_season_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Original (leaky / mis-grouped) season features, for diagnostic D1 only.
    Same-match xG/shot columns are 0, exactly what the original pipeline
    produced without event Parquets (attach_xg_to_matches fallback).
    """
    df = df.with_columns([pl.lit(0.0).alias(c) for c in
                          ("xg_home", "xg_away", "shots_home", "shots_away",
                           "shots_on_target_home", "shots_on_target_away")])
    return df.with_columns([
        (pl.col("match_week").cast(pl.Float64)
         / pl.col("match_week").max().over("season_id").cast(pl.Float64)
         ).fill_nan(0.5).fill_null(0.5).alias("season_progress"),
        ((pl.col("match_date") - pl.col("match_date").min().over("season_id"))
         .dt.total_days().fill_null(0)).alias("days_since_season_start_orig"),
    ])


def class_freq(y: np.ndarray) -> np.ndarray:
    return np.bincount(y, minlength=3) / len(y)


def fmt(x: float) -> str:
    return f"{x:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--open-data-commit", default="unknown")
    ap.add_argument("--run-url", default="")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = load_matches(args.data_dir)
    n_raw = len(raw)
    raw = raw.unique(subset="match_id", keep="first", maintain_order=True)
    n_dupes = n_raw - len(raw)
    raw = raw.filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())
    print(f"Matches: {n_raw} rows, {n_dupes} duplicate ids dropped, {len(raw)} with score")

    df = canonical_sort(build_features(raw, with_xg=False))
    df = add_original_season_features(df)
    train, val, test = temporal_split(df)
    fit_all = pl.concat([train, val])  # ≤ 2022-12-31
    assert train["match_date"].max() <= TRAIN_END
    assert val["match_date"].min() >= VAL_START and val["match_date"].max() <= VAL_END
    assert test["match_date"].min() >= TEST_START and test["match_date"].max() <= TEST_END
    y_test = test[TARGET_LABEL].to_numpy()
    n_te = len(test)

    probs: dict[str, np.ndarray] = {}
    # B0 / B1
    probs["B0_uniform"] = np.full((n_te, 3), 1 / 3)
    freq = class_freq(fit_all[TARGET_LABEL].to_numpy())
    probs["B1_naive_freq"] = np.tile(freq, (n_te, 1))
    # C1
    # Same class the API serves (src/prediction/predictor.py); parameters exported below.
    c1 = EloLogitModel.fit(fit_all, TARGET_LABEL, metadata={
        "fit_period": f"<= {VAL_END}", "n_fit": len(fit_all),
        "open_data_commit": args.open_data_commit, "run_url": args.run_url,
        "rule": "docs/evaluacion-regla-sellada.md"})
    probs["C1_elo_logit"] = c1.predict_proba(test)
    # C2: bases on train, meta on val
    Xtr, ytr = xy(train, FEATURE_COLS)
    Xva, yva = xy(val, FEATURE_COLS)
    Xte, _ = xy(test, FEATURE_COLS)
    w = time_decay_weights(train, TRAIN_END)
    xgb_m = train_xgboost(Xtr, ytr, sample_weight=w)
    lgb_m = train_lightgbm(Xtr, ytr, sample_weight=w)
    ens = StackingEnsemble(xgb_m, lgb_m).fit(Xva, yva)
    probs["C2_ensemble_corrected"] = ens.predict_proba(Xte)
    component = {
        "C2_xgboost_only": xgb_m.predict_proba(Xte),
        "C2_lightgbm_only": lgb_m.predict_proba(Xte),
    }
    # D1: original procedure — bases on ≤2022, meta-learner fitted ON THE TEST SET
    Xfa_o, yfa_o = xy(fit_all, ORIGINAL_FEATURE_COLS)
    Xte_o, _ = xy(test, ORIGINAL_FEATURE_COLS)
    w_o = time_decay_weights(fit_all, VAL_END)
    ens_o = StackingEnsemble(
        train_xgboost(Xfa_o, yfa_o, sample_weight=w_o),
        train_lightgbm(Xfa_o, yfa_o, sample_weight=w_o),
    ).fit(Xte_o, y_test)
    probs["D1_original_as_is_LEAKY"] = ens_o.predict_proba(Xte_o)

    results = {k: M.summarize(y_test, p) for k, p in {**probs, **component}.items()}

    base = probs["B1_naive_freq"]
    boot = {
        "C1_vs_B1": M.paired_bootstrap_brier_diff(y_test, probs["C1_elo_logit"], base),
        "C2_vs_B1": M.paired_bootstrap_brier_diff(y_test, probs["C2_ensemble_corrected"], base),
        "C2_vs_C1": M.paired_bootstrap_brier_diff(y_test, probs["C2_ensemble_corrected"], probs["C1_elo_logit"]),
        "D1_vs_C2": M.paired_bootstrap_brier_diff(y_test, probs["D1_original_as_is_LEAKY"], probs["C2_ensemble_corrected"]),
    }
    ll = {k: results[k]["log_loss"] for k in results}
    c1b = beats(boot["C1_vs_B1"], ll["C1_elo_logit"], ll["B1_naive_freq"])
    c2b = beats(boot["C2_vs_B1"], ll["C2_ensemble_corrected"], ll["B1_naive_freq"])
    c21 = beats(boot["C2_vs_C1"], ll["C2_ensemble_corrected"], ll["C1_elo_logit"])
    verdict = adoption_verdict(c1b, c2b, c21)
    c2 = results["C2_ensemble_corrected"]
    claim_ok = readme_claim_reproduced(c2["brier"], c2["accuracy"])

    comp_rows = []
    comps = test["competition_name"].to_numpy()
    for comp in sorted(set(comps)):
        m = comps == comp
        comp_rows.append({
            "competition": comp, "n": int(m.sum()),
            **{f"brier_{k}": M.brier(y_test[m], probs[k][m])
               for k in ("B1_naive_freq", "C1_elo_logit", "C2_ensemble_corrected")},
        })

    def dist(part):
        c = np.bincount(part[TARGET_LABEL].to_numpy(), minlength=3)
        return {"home_win": int(c[0]), "draw": int(c[1]), "away_win": int(c[2])}

    out = {
        "rule": "docs/evaluacion-regla-sellada.md",
        "data": {"source": "statsbomb/open-data (match level only)",
                 "commit": args.open_data_commit, "rows_raw": n_raw,
                 "duplicate_ids_dropped": n_dupes, "matches_with_score": len(raw)},
        "split": {
            "train": {"end": str(TRAIN_END), "n": len(train),
                      "first": str(train["match_date"].min()), "class_counts": dist(train)},
            "val": {"start": str(VAL_START), "end": str(VAL_END), "n": len(val), "class_counts": dist(val)},
            "test": {"start": str(TEST_START), "end": str(TEST_END), "n": n_te,
                     "last": str(test["match_date"].max()), "class_counts": dist(test)},
        },
        "brier_definition": "mean over 3 classes: (1/N) sum_i (1/3) sum_k (p_ik - o_ik)^2; brier_sum = 3*brier",
        "naive_frequencies_fit_le_2022": dict(zip(M.CLASS_NAMES, map(float, freq))),
        "features_C2": FEATURE_COLS,
        "metrics_test": results,
        "bootstrap_brier_delta": boot,
        "adoption": {"min_brier_improvement": MIN_BRIER_IMPROVEMENT,
                     "C1_beats_B1": c1b, "C2_beats_B1": c2b, "C2_beats_C1": c21,
                     "adopted": verdict},
        "readme_claim": {**README_CLAIM, "reproduced_by_C2": claim_ok},
        "per_competition_test": comp_rows,
        "env": {"python": platform.python_version(), "seed": RANDOM_SEED, "run_url": args.run_url},
    }
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2))
    c1r = results["C1_elo_logit"]
    c1.metadata["test_metrics"] = {
        "period": f"{TEST_START} -> {test['match_date'].max()}", "n": n_te,
        "brier": c1r["brier"], "log_loss": c1r["log_loss"], "accuracy": c1r["accuracy"]}
    c1.save(args.out / "elo_logit_model.json")

    pred = test.select(["match_id", "match_date", "competition_name", "season_name",
                        "home_team_name", "away_team_name", "home_score", "away_score", TARGET_LABEL])
    for k, p in probs.items():
        pred = pred.with_columns([pl.Series(f"{k}_p{j}", p[:, j]) for j in range(3)])
    pred.write_csv(args.out / "test_predictions.csv")

    # Markdown report
    L = ["# Sealed evaluation results", "",
         f"Rule: `docs/evaluacion-regla-sellada.md`. Data: StatsBomb open-data `{args.open_data_commit}` (match level).",
         f"Run: {args.run_url or 'local'}", "",
         f"Split: train ≤ {TRAIN_END} (n={len(train)}), val {VAL_START}→{VAL_END} (n={len(val)}), "
         f"test {TEST_START}→{test['match_date'].max()} (n={n_te}).",
         f"Test class counts: {dist(test)}.", "",
         "Brier = mean over the 3 classes (same definition as the README's 0.1858); Brier_sum = 3·Brier.", "",
         "| Model | Brier | Brier_sum | Log-loss | Accuracy | ECE (mean of classes) |",
         "|---|---|---|---|---|---|"]
    for k, r in results.items():
        L.append(f"| {k} | {fmt(r['brier'])} | {fmt(r['brier_sum'])} | {fmt(r['log_loss'])} | "
                 f"{r['accuracy']*100:.1f}% | {fmt(r['ece_mean'])} |")
    L += ["", "D1 fits the meta-learner on the test set (original procedure): leaky, never adoptable.", "",
          "## Paired bootstrap of ΔBrier (2000 resamples, seed 42)", "",
          "| Comparison | ΔBrier | 95% CI |", "|---|---|---|"]
    for k, b in boot.items():
        L.append(f"| {k} | {b['delta']:+.4f} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] |")
    L += ["", "## Verdict", "",
          f"- C1 beats B1: {c1b}; C2 beats B1: {c2b}; C2 beats C1: {c21}.",
          f"- **Adopted model: {verdict}**",
          f"- README claim (Brier 0.1858, acc 55.6%) reproduced by C2: **{claim_ok}** "
          f"(C2: Brier {fmt(c2['brier'])}, acc {c2['accuracy']*100:.1f}%).", "",
          "## Calibration: reliability of P(home win) by deciles", ""]
    for k in ("B1_naive_freq", "C1_elo_logit", "C2_ensemble_corrected"):
        L += [f"**{k}** (ECE per class: " + ", ".join(f"{c} {fmt(v)}" for c, v in results[k]["ece_per_class"].items()) + ")", "",
              "| Decile | n | mean predicted | observed |", "|---|---|---|---|"]
        for r in results[k]["reliability_home_deciles"]:
            L.append(f"| {r['decile']} | {r['n']} | {fmt(r['mean_predicted'])} | {fmt(r['observed_freq'])} |")
        L.append("")
    L += ["## Per-competition Brier on test (descriptive only)", "",
          "| Competition | n | B1 | C1 | C2 |", "|---|---|---|---|---|"]
    for r in comp_rows:
        L.append(f"| {r['competition']} | {r['n']} | {fmt(r['brier_B1_naive_freq'])} | "
                 f"{fmt(r['brier_C1_elo_logit'])} | {fmt(r['brier_C2_ensemble_corrected'])} |")
    (args.out / "metrics.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
