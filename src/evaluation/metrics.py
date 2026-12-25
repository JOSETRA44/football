"""
Probabilistic metrics for 1X2 predictions (see docs/evaluacion-regla-sellada.md §4).

Class order everywhere: 0 = home win, 1 = draw, 2 = away win.

Brier definition (primary metric) is the *mean over the 3 classes*:
    Brier = (1/N) Σ_i (1/3) Σ_k (p_ik − o_ik)²
which is the definition used by the original src/models/evaluate.py and the
only one under which the README's historical 0.1858 is comparable.
`brier_sum` = 3 · Brier (range 0–2) is also reported.
"""

from __future__ import annotations

import numpy as np

N_CLASSES = 3
CLASS_NAMES = ("home_win", "draw", "away_win")


def _check(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim != 2 or y_prob.shape[1] != N_CLASSES:
        raise ValueError(f"y_prob must have shape (N, 3), got {y_prob.shape}")
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob lengths differ")
    if len(y_true) == 0:
        raise ValueError("empty input")
    if not np.all(np.isin(y_true, [0, 1, 2])):
        raise ValueError("labels must be in {0, 1, 2}")
    return y_true, y_prob


def one_hot(y_true) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    out = np.zeros((len(y_true), N_CLASSES))
    out[np.arange(len(y_true)), y_true] = 1.0
    return out


def brier_per_match(y_true, y_prob) -> np.ndarray:
    """Per-match Brier, mean over the 3 classes."""
    y_true, y_prob = _check(y_true, y_prob)
    return ((y_prob - one_hot(y_true)) ** 2).mean(axis=1)


def brier(y_true, y_prob) -> float:
    return float(brier_per_match(y_true, y_prob).mean())


def brier_sum(y_true, y_prob) -> float:
    return 3.0 * brier(y_true, y_prob)


def log_loss(y_true, y_prob, eps: float = 1e-15) -> float:
    y_true, y_prob = _check(y_true, y_prob)
    p = np.clip(y_prob[np.arange(len(y_true)), y_true], eps, 1.0)
    return float(-np.log(p).mean())


def accuracy(y_true, y_prob) -> float:
    y_true, y_prob = _check(y_true, y_prob)
    # np.argmax returns the lowest index on ties, as declared in the sealed rule.
    return float((np.argmax(y_prob, axis=1) == y_true).mean())


def ece_per_class(y_true, y_prob, n_bins: int = 10) -> list[float]:
    """Class-wise expected calibration error with equal-width bins on [0, 1]."""
    y_true, y_prob = _check(y_true, y_prob)
    o = one_hot(y_true)
    n = len(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for k in range(N_CLASSES):
        p = y_prob[:, k]
        # bin index in 0..n_bins-1; p == 1.0 falls in the last bin
        idx = np.minimum(np.digitize(p, edges[1:-1], right=False), n_bins - 1)
        e = 0.0
        for b in range(n_bins):
            m = idx == b
            if m.any():
                e += m.sum() / n * abs(p[m].mean() - o[m, k].mean())
        out.append(float(e))
    return out


def reliability_table_home(y_true, y_prob, n_bins: int = 10) -> list[dict]:
    """Reliability of P(home win) by deciles (quantile bins) of the prediction."""
    y_true, y_prob = _check(y_true, y_prob)
    p = y_prob[:, 0]
    o = (y_true == 0).astype(float)
    order = np.argsort(p, kind="mergesort")
    rows = []
    for b, chunk in enumerate(np.array_split(order, n_bins)):
        if len(chunk) == 0:
            continue
        rows.append({
            "decile": b + 1,
            "n": int(len(chunk)),
            "p_min": float(p[chunk].min()),
            "p_max": float(p[chunk].max()),
            "mean_predicted": float(p[chunk].mean()),
            "observed_freq": float(o[chunk].mean()),
        })
    return rows


def summarize(y_true, y_prob) -> dict:
    ece = ece_per_class(y_true, y_prob)
    return {
        "n": int(len(y_true)),
        "brier": brier(y_true, y_prob),
        "brier_sum": brier_sum(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "accuracy": accuracy(y_true, y_prob),
        "ece_per_class": dict(zip(CLASS_NAMES, ece)),
        "ece_mean": float(np.mean(ece)),
        "reliability_home_deciles": reliability_table_home(y_true, y_prob),
    }


def paired_bootstrap_brier_diff(
    y_true, prob_a, prob_b, n_boot: int = 2000, seed: int = 42
) -> dict:
    """
    Paired bootstrap over matches of Δ = Brier(a) − Brier(b).
    Negative Δ means `a` is better. Returns point estimate and 95% percentile CI.
    """
    ba = brier_per_match(y_true, prob_a)
    bb = brier_per_match(y_true, prob_b)
    d = ba - bb
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "n_boot": n_boot, "seed": seed}
