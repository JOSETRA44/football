"""
Serving parity check: the API's predictor must return the probabilities the
sealed evaluation measured for the adopted ELO-logit (C1).

For every match of each reference file (match_id + C1_elo_logit_p0..p2), it
calls the served predictor exactly as the API does — teams + as_of = match
date, i.e. only matches strictly before kick-off — and compares.

Also checks that the served parameters (models/elo_logit_sealed.json) equal a
fresh fit with the sealed procedure on matches ≤ 2022-12-31, and that the
served pre-match ELO difference equals the evaluation feature `elo_diff_pre`.

Usage (needs the pinned StatsBomb match files; runs in GitHub Actions):
    python scripts/08_serving_parity.py --data-dir open-data/data \
        --model models/elo_logit_sealed.json \
        --reference tests/fixtures/sealed_run_51736293611_c1_test_predictions.csv \
        --out parity/
Exit code 1 if any comparison exceeds --tol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import polars as pl

from src.data.statsbomb.loader import load_matches
from src.evaluation import metrics as M
from src.evaluation.split import canonical_sort, temporal_split
from src.features.pipeline import TARGET_LABEL, build_features
from src.models.elo_logit import EloLogitModel
from src.prediction.predictor import Predictor, UnknownTeamError, clean_matches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--reference", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = load_matches(args.data_dir)
    model = EloLogitModel.load(args.model)
    predictor = Predictor(raw, model)

    # Evaluation features, built exactly as scripts/07_sealed_evaluation.py does
    feats = canonical_sort(build_features(clean_matches(raw), with_xg=False))
    train, val, test = temporal_split(feats)
    fit_all = pl.concat([train, val])
    refit = EloLogitModel.fit(fit_all, TARGET_LABEL)
    param_diff = max(
        abs(refit.mu - model.mu), abs(refit.sd - model.sd),
        *(abs(a - b) for a, b in zip(refit.coef, model.coef)),
        *(abs(a - b) for a, b in zip(refit.intercept, model.intercept)),
    )
    eval_rows = {r["match_id"]: r for r in feats.select(
        ["match_id", "match_date", "home_team_id", "away_team_id", "elo_diff_pre", TARGET_LABEL]
    ).iter_rows(named=True)}

    report = {"model": str(args.model), "tol": args.tol, "n_matches_loaded": predictor.matches.height,
              "param_max_abs_diff_vs_refit_le_2022": param_diff, "references": []}
    ok = param_diff <= args.tol
    cols = [f"C1_elo_logit_p{j}" for j in range(3)]

    for ref_path in args.reference:
        ref = pl.read_csv(ref_path).select(["match_id", *cols])
        served, expected, labels, cold, diff_feat = [], [], [], [], []
        for r in ref.iter_rows(named=True):
            e = eval_rows[r["match_id"]]
            try:
                pred = predictor.predict(e["home_team_id"], e["away_team_id"], as_of=e["match_date"])
            except UnknownTeamError as err:
                cold.append({"match_id": r["match_id"], "team_ids": err.team_ids,
                             "eval_elo_diff_pre": e["elo_diff_pre"]})
                continue
            served.append([pred.p_home_win, pred.p_draw, pred.p_away_win])
            expected.append([r[c] for c in cols])
            labels.append(e[TARGET_LABEL])
            diff_feat.append(abs(pred.elo_diff - e["elo_diff_pre"]))
        served_a, exp_a, y = np.array(served), np.array(expected), np.array(labels)
        max_diff = float(np.abs(served_a - exp_a).max())
        y_all = np.array([eval_rows[m][TARGET_LABEL] for m in ref["match_id"].to_list()])
        entry = {
            "reference": str(ref_path), "n_reference": ref.height, "n_compared": len(served),
            "n_refused_no_elo_history": len(cold), "refused": cold,
            "prob_max_abs_diff": max_diff,
            "elo_diff_pre_max_abs_diff": float(max(diff_feat)),
            "reference_metrics_all": M.summarize(y_all, ref.select(cols).to_numpy()),
            "served_metrics_compared_subset": M.summarize(y, served_a),
            "reference_metrics_compared_subset": M.summarize(y, exp_a),
        }
        for k in ("reference_metrics_all", "served_metrics_compared_subset", "reference_metrics_compared_subset"):
            entry[k] = {m: entry[k][m] for m in ("n", "brier", "log_loss", "accuracy")}
        report["references"].append(entry)
        ok &= max_diff <= args.tol and entry["elo_diff_pre_max_abs_diff"] <= args.tol

    report["pass"] = bool(ok)
    (args.out / "parity.json").write_text(json.dumps(report, indent=2, default=str))

    L = ["# Serving parity (API predictor vs sealed evaluation, C1 ELO-logit)", "",
         f"Model file: `{args.model}`. Tolerance: {args.tol:g}. Matches loaded: {predictor.matches.height}.", "",
         f"- Served parameters vs fresh sealed fit (≤ 2022): max |Δ| = {param_diff:.3g}", ""]
    for e in report["references"]:
        a, s, r = e["reference_metrics_all"], e["served_metrics_compared_subset"], e["reference_metrics_compared_subset"]
        L += [f"## `{e['reference']}`", "",
              f"- Reference matches: {e['n_reference']}; compared: {e['n_compared']}; "
              f"refused (no ELO history, HTTP 422): {e['n_refused_no_elo_history']}",
              f"- Max |Δ probability|: {e['prob_max_abs_diff']:.3g}; max |Δ elo_diff_pre|: {e['elo_diff_pre_max_abs_diff']:.3g}",
              f"- Reference, all {a['n']}: Brier {a['brier']:.4f}, log-loss {a['log_loss']:.4f}, accuracy {a['accuracy']*100:.1f}%",
              f"- Compared subset ({s['n']}), served: Brier {s['brier']:.4f}, log-loss {s['log_loss']:.4f}, "
              f"accuracy {s['accuracy']*100:.1f}% (reference on same subset: Brier {r['brier']:.4f})", ""]
    L.append(f"**Result: {'PASS' if ok else 'FAIL'}**")
    (args.out / "parity.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
