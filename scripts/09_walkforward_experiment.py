"""
Walk-forward experiment of ELO / feature variants, pre-2023 data only
(docs/experimento-walkforward-regla.md). Never reads the sealed test set.

Usage:
    python scripts/09_walkforward_experiment.py --data-dir open-data/data --out walkforward/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import polars as pl

from src.data.statsbomb.loader import load_matches
from src.evaluation import metrics as M
from src.evaluation.split import canonical_sort
from src.experiments.walkforward import (
    FOLDS, HARD_BOUNDARY, VARIANTS, decide, paired_bootstrap, restrict_before_boundary,
    variant_frame, walk_forward,
)
from src.features.pipeline import TARGET_LABEL, build_features
from src.prediction.predictor import clean_matches

RULE = Path(__file__).parent.parent / "docs" / "experimento-walkforward-regla.md"
LEVEL_BONF = 1 - 0.05 / (len(VARIANTS) - 1)   # 6 comparisons vs V0 -> 0.991667
CI_KEY = f"ci{LEVEL_BONF * 100:.2f}"


def international_flags(data_dir: Path) -> pl.DataFrame:
    comps = json.loads((data_dir / "competitions.json").read_text())
    flags: dict[int, bool] = {}
    for c in comps:
        if "competition_international" not in c:
            raise KeyError("competition_international missing in competitions.json")
        cid, f = int(c["competition_id"]), bool(c["competition_international"])
        if flags.setdefault(cid, f) != f:
            raise ValueError(f"competition {cid} has inconsistent competition_international")
    return pl.DataFrame({"competition_id": list(flags), "neutral": list(flags.values())},
                        schema={"competition_id": pl.Int32, "neutral": pl.Boolean})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--open-data-commit", default="unknown")
    ap.add_argument("--run-url", default="")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = clean_matches(load_matches(args.data_dir))
    n_all = raw.height
    raw = restrict_before_boundary(raw)            # sealed test set dropped BEFORE any feature
    assert raw["match_date"].max() < HARD_BOUNDARY
    feats = canonical_sort(build_features(raw, with_xg=False))
    feats = feats.join(international_flags(args.data_dir), on="competition_id", how="left") \
                 .with_columns(pl.col("neutral").fill_null(False).cast(pl.Int8))

    frames = {v.id: variant_frame(feats, v) for v in VARIANTS}
    # V0 must be exactly the served pipeline's ELO
    chk = frames["V0"].select("match_id", "elo_diff_pre").join(
        feats.select("match_id", pl.col("elo_diff_pre").alias("pipe")), on="match_id")
    v0_vs_pipeline = float((chk["elo_diff_pre"] - chk["pipe"]).abs().max())
    assert v0_vs_pipeline == 0.0, v0_vs_pipeline

    probs, folds_info, ev_ids = {}, {}, None
    for v in VARIANTS:
        ev, p, info = walk_forward(frames[v.id], v.features)
        ids = ev["match_id"].to_list()
        assert ev_ids is None or ids == ev_ids      # identical pooled set for every variant
        ev_ids, probs[v.id], folds_info[v.id] = ids, p, info
        y = ev[TARGET_LABEL].to_numpy()
        years = ev["match_date"].dt.year().to_numpy()
    n = len(ev_ids)

    res = {k: M.summarize(y, p) for k, p in probs.items()}
    boots = {k: paired_bootstrap(y, probs[k], probs["V0"], levels=(0.95, LEVEL_BONF))
             for k in probs if k != "V0"}
    per_fold = {k: [{"fold": f, "n": int((years == f).sum()),
                     "brier": M.brier(y[years == f], p[years == f]) if (years == f).any() else None}
                    for f in FOLDS] for k, p in probs.items()}
    verdict = decide(n, res, boots, CI_KEY)
    neutral_n = int(frames["V0"].filter(pl.col("match_id").is_in(ev_ids))["neutral"].sum())

    out = {
        "rule": str(RULE.relative_to(RULE.parent.parent)),
        "rule_sha256": hashlib.sha256(RULE.read_bytes()).hexdigest(),
        "data": {"commit": args.open_data_commit, "matches_with_score_all": n_all,
                 "matches_used_before_2023": raw.height, "dropped_on_or_after_2023": n_all - raw.height,
                 "last_date_used": str(raw["match_date"].max()),
                 "pooled_eval_n": n, "pooled_eval_neutral_n": neutral_n,
                 "pooled_class_counts": np.bincount(y, minlength=3).tolist()},
        "v0_elo_vs_served_pipeline_max_abs_diff": v0_vs_pipeline,
        "folds": folds_info["V0"],
        "variants": {v.id: {"description": v.description, "features": list(v.features),
                            "elo": v.elo.__dict__} for v in VARIANTS},
        "metrics_pooled": {k: {m: r[m] for m in ("n", "brier", "log_loss", "accuracy", "ece_mean")}
                           for k, r in res.items()},
        "per_fold_brier": per_fold,
        "bootstrap_vs_V0": boots, "ci_level_bonferroni": LEVEL_BONF,
        "decision": verdict,
        "env": {"python": platform.python_version(), "run_url": args.run_url},
    }
    (args.out / "walkforward.json").write_text(json.dumps(out, indent=2))

    L = ["# Walk-forward experiment (pre-2023 only)", "",
         f"Rule: `docs/experimento-walkforward-regla.md` (sha256 `{out['rule_sha256'][:16]}…`). "
         f"Data: StatsBomb `{args.open_data_commit}`. Run: {args.run_url or 'local'}", "",
         f"Matches used: {raw.height} (< {HARD_BOUNDARY}); {n_all - raw.height} on/after it dropped before features. "
         f"Pooled walk-forward eval (folds {FOLDS[0]}–{FOLDS[-1]}): n={n} "
         f"(classes H/D/A {out['data']['pooled_class_counts']}, neutral {neutral_n}).",
         f"V0 ELO vs served pipeline: max |Δ| = {v0_vs_pipeline}.", "",
         "| Fold | n fit | n eval |", "|---|---|---|"]
    L += [f"| {f['fold']} | {f['n_fit']} | {f['n_eval']} |" for f in folds_info["V0"]]
    L += ["", f"| Variant | Brier | Log-loss | Accuracy | ΔBrier vs V0 | IC 95 % | IC {LEVEL_BONF*100:.2f} % (rule) |",
          "|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        r = res[v.id]
        if v.id == "V0":
            L.append(f"| V0 {v.description} | {r['brier']:.4f} | {r['log_loss']:.4f} | {r['accuracy']*100:.1f}% | — | — | — |")
            continue
        b = boots[v.id]
        L.append(f"| {v.id} {v.description} | {r['brier']:.4f} | {r['log_loss']:.4f} | {r['accuracy']*100:.1f}% | "
                 f"{b['delta']:+.4f} | [{b['ci95.00'][0]:+.4f}, {b['ci95.00'][1]:+.4f}] | "
                 f"[{b[CI_KEY][0]:+.4f}, {b[CI_KEY][1]:+.4f}] |")
    L += ["", "Per-fold Brier (descriptive):", "", "| Variant | " + " | ".join(str(f) for f in FOLDS) + " |",
          "|---|" + "---|" * len(FOLDS)]
    for k, rows in per_fold.items():
        L.append(f"| {k} | " + " | ".join("—" if r["brier"] is None else f"{r['brier']:.4f} (n={r['n']})" for r in rows) + " |")
    L += ["", f"**Decision: {verdict['verdict']}**; winners: {verdict['winners'] or 'none'}; "
          f"candidate: {verdict['candidate']}. The served model does not change (rule §5.5)."]
    (args.out / "walkforward.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
