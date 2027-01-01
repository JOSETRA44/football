"""
Single confirmatory measurement of V3 on the sealed test set (docs/confirmacion-v3-regla.md).

Usage (GitHub Actions, workflow confirm-v3.yml, workflow_dispatch only):
    python scripts/10_confirm_v3.py --data-dir open-data/data --out confirm_v3/
Exit codes: 0 measured (any verdict), 2 stopped because the baseline was not reproduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl

from src.data.statsbomb.loader import load_matches
from src.experiments.confirm_v3 import REFERENCE_BRIER, REFERENCE_N, run
from src.models.elo_logit import EloLogitModel

ROOT = Path(__file__).parent.parent
RULE = ROOT / "docs" / "confirmacion-v3-regla.md"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--open-data-commit", default="unknown")
    ap.add_argument("--run-url", default="")
    # Overrides only for the synthetic smoke test; CI uses the defaults (docs §3).
    ap.add_argument("--reference-brier", type=float, default=REFERENCE_BRIER)
    ap.add_argument("--no-served-checks", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    served = None if args.no_served_checks else EloLogitModel.load(ROOT / "models" / "elo_logit_sealed.json")
    fixture = None if args.no_served_checks else pl.read_csv(
        ROOT / "tests" / "fixtures" / "sealed_run_51736293611_c1_test_predictions.csv")
    res = run(load_matches(args.data_dir), served, fixture, args.reference_brier,
              None if args.no_served_checks else REFERENCE_N)

    meta = {"rule": "docs/confirmacion-v3-regla.md", "rule_sha256": hashlib.sha256(RULE.read_bytes()).hexdigest(),
            "open_data_commit": args.open_data_commit, "run_url": args.run_url,
            "python": platform.python_version(), "served_checks": not args.no_served_checks}
    v3_model = res.pop("v3_model", None)
    preds = res.pop("predictions", None)
    (args.out / "confirm_v3.json").write_text(json.dumps({**meta, **res}, indent=2))
    c = res["checks"]
    L = ["# Confirmatory measurement of V3 on the sealed test set", "",
         f"Rule: `docs/confirmacion-v3-regla.md` (sha256 `{meta['rule_sha256'][:16]}…`). "
         f"Data: StatsBomb `{args.open_data_commit}`. Run: {args.run_url or 'local'}", "",
         f"Fit: n={res['n_fit']} matches ≤ {res['fit_last_date']}; test {res['test_first_date']} → {res['test_last_date']}, n={c['test_n']}.", "",
         "## Baseline reproduction (stop condition, docs §3)", "",
         f"- Served-procedure Brier in this run: {c['baseline_brier']:.17f} (|Δ| vs reference {c['baseline_brier_abs_diff_vs_reference']:.3g})",
         f"- V0 ELO vs pipeline: max |Δ| {c['v0_elo_vs_pipeline_max_abs_diff']}",
         f"- Params vs models/elo_logit_sealed.json: max |Δ| {c.get('params_max_abs_diff_vs_served', 'not checked')}",
         f"- C1 probabilities vs sealed-run fixture: max |Δ| {c.get('probs_max_abs_diff_vs_fixture', 'not checked')}",
         f"- **Baseline reproduced: {c['baseline_reproduced']}**", ""]
    if res["verdict"] == "stopped_baseline_not_reproduced":
        L.append("**STOPPED: baseline not reproduced; no verdict.**")
        (args.out / "confirm_v3.md").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return 2
    b, m = res["bootstrap_delta_brier_V3_minus_served"], res["metrics_test"]
    L += ["## Test metrics", "", "| Model | n | Brier | Log-loss | Accuracy | ECE (mean) |", "|---|---|---|---|---|---|"]
    for k in ("served_C1", "V3"):
        r = m[k]
        L.append(f"| {k} | {r['n']} | {r['brier']:.4f} | {r['log_loss']:.4f} | {r['accuracy']*100:.1f}% | {r['ece_mean']:.4f} |")
    cr = res["criterion"]
    L += ["", f"ΔBrier (V3 − served) = {b['delta']:+.4f}, paired bootstrap 95% CI [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] "
          f"({b['n_boot']} resamples, seed {b['seed']}).", "",
          f"Criterion: ΔBrier ≤ −0.002: {cr['delta_ok']}; CI high < 0: {cr['ci_ok']}; log-loss not worse: {cr['log_loss_ok']}.", "",
          f"**Verdict: {res['verdict']}**"]
    (args.out / "confirm_v3.md").write_text("\n".join(L) + "\n")
    v3_model.metadata = {"variant": "V3 (K x goal-margin multiplier)", "fit_period": "<= 2022-12-31",
                         "n_fit": res["n_fit"], "open_data_commit": args.open_data_commit, "run_url": args.run_url,
                         "rule": "docs/confirmacion-v3-regla.md", "verdict": res["verdict"],
                         "test_metrics": {k: m["V3"][k] for k in ("n", "brier", "log_loss", "accuracy")}}
    v3_model.save(args.out / "elo_logit_v3_model.json")
    pl.DataFrame({"match_id": preds["match_id"],
                  **{f"served_p{j}": preds["served"][:, j] for j in range(3)},
                  **{f"V3_p{j}": preds["V3"][:, j] for j in range(3)}}).write_csv(args.out / "test_predictions_v3.csv")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
