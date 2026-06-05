"""
Model evaluation: Brier Score, Log-Loss, Accuracy, simulated ROI.
"""

import numpy as np
from sklearn.metrics import (
    log_loss, accuracy_score, brier_score_loss
)


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, label: str = "") -> dict:
    y_pred = np.argmax(y_prob, axis=1)
    acc = accuracy_score(y_true, y_pred)
    ll = log_loss(y_true, y_prob, labels=[0, 1, 2])

    # Multiclass Brier Score (mean over classes)
    n_classes = y_prob.shape[1]
    brier = 0.0
    for k in range(n_classes):
        y_k = (y_true == k).astype(float)
        brier += brier_score_loss(y_k, y_prob[:, k])
    brier /= n_classes

    print(f"\n{'='*40}")
    if label:
        print(f"  {label}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Log-Loss  : {ll:.4f}")
    print(f"  Brier     : {brier:.4f}  (target < 0.22)")
    print(f"  N samples : {len(y_true)}")

    return {"accuracy": acc, "log_loss": ll, "brier": brier}


def simulate_roi(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    implied_probs: np.ndarray | None = None,
    kelly_fraction: float = 0.25,
) -> float:
    """
    Simulate Kelly Criterion betting returns on validation set.
    implied_probs: market odds converted to probabilities (optional).
    Returns total ROI %.
    """
    if implied_probs is None:
        # Use uniform implied probability as baseline
        implied_probs = np.full_like(y_prob, 1.0 / y_prob.shape[1])

    bankroll = 1.0
    for i in range(len(y_true)):
        pred_class = np.argmax(y_prob[i])
        p_model = y_prob[i, pred_class]
        p_market = implied_probs[i, pred_class]

        if p_market <= 0:
            continue

        odds = 1.0 / p_market  # decimal odds
        # Kelly fraction
        edge = p_model * odds - 1.0
        if edge <= 0:
            continue

        kelly = kelly_fraction * (edge / (odds - 1.0))
        stake = min(bankroll * kelly, bankroll * 0.05)  # cap at 5% per bet

        if y_true[i] == pred_class:
            bankroll += stake * (odds - 1.0)
        else:
            bankroll -= stake

    roi = (bankroll - 1.0) * 100
    print(f"  Simulated ROI (Kelly {kelly_fraction*100:.0f}%): {roi:+.2f}%  (final bankroll: {bankroll:.4f})")
    return roi
