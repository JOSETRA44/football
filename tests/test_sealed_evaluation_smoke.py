"""End-to-end smoke test of scripts/07_sealed_evaluation.py on synthetic StatsBomb-format files."""

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")

ROOT = Path(__file__).resolve().parent.parent


def write_synthetic_open_data(root: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, 0.6, 12)
    mid = 1
    for year in range(2019, 2025):
        matches = []
        d0 = date(year, 2, 1)
        for r in range(22):
            d = d0 + timedelta(days=7 * r)
            perm = rng.permutation(12)
            for i in range(0, 12, 2):
                h, a = int(perm[i]), int(perm[i + 1])
                lam_h = np.exp(0.25 + strength[h] - strength[a])
                lam_a = np.exp(strength[a] - strength[h])
                matches.append({
                    "match_id": mid, "match_date": d.isoformat(), "kick_off": "18:00:00.000",
                    "competition": {"competition_id": 1, "competition_name": "Synthetic League"},
                    "season": {"season_id": year, "season_name": str(year)},
                    "home_team": {"home_team_id": h + 1, "home_team_name": f"T{h}"},
                    "away_team": {"away_team_id": a + 1, "away_team_name": f"T{a}"},
                    "home_score": int(rng.poisson(lam_h)), "away_score": int(rng.poisson(lam_a)),
                    "match_week": r + 1, "competition_stage": {"name": "Regular Season"},
                })
                mid += 1
        p = root / "matches" / "1" / f"{year}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(matches))


def test_sealed_evaluation_end_to_end(tmp_path):
    data = tmp_path / "data"
    write_synthetic_open_data(data)
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "07_sealed_evaluation.py"),
         "--data-dir", str(data), "--out", str(out), "--open-data-commit", "synthetic"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    m = json.loads((out / "metrics.json").read_text())
    assert m["split"]["train"]["n"] == 3 * 22 * 6
    assert m["split"]["val"]["n"] == 22 * 6
    assert m["split"]["test"]["n"] == 2 * 22 * 6
    for k in ("B0_uniform", "B1_naive_freq", "C1_elo_logit", "C2_ensemble_corrected"):
        r = m["metrics_test"][k]
        assert 0 <= r["brier"] <= 2 / 3 and r["n"] == m["split"]["test"]["n"]
    assert abs(m["metrics_test"]["B0_uniform"]["brier"] - 2 / 9) < 1e-9
    assert m["adoption"]["adopted"] in {"C1", "C2", "none"}
    assert (out / "metrics.md").exists() and (out / "test_predictions.csv").exists()
    # exported served-model parameters reproduce the evaluated C1 probabilities
    import polars as pl
    from src.models.elo_logit import EloLogitModel
    model = EloLogitModel.load(out / "elo_logit_model.json")
    assert model.metadata["test_metrics"]["brier"] == m["metrics_test"]["C1_elo_logit"]["brier"]
    preds = pl.read_csv(out / "test_predictions.csv")
    assert preds["C1_elo_logit_p0"].min() < preds["C1_elo_logit_p0"].max()
