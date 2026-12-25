"""
Model evaluation printout. Metric definitions live in src/evaluation/metrics.py
(Brier = mean over the 3 classes; see docs/evaluacion-regla-sellada.md §4).

The former `simulate_roi` (Kelly betting against fictitious uniform 1/3 odds)
was removed: it did not measure anything real and betting returns are out of
scope for this project.
"""

import numpy as np

from src.evaluation.metrics import summarize


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, label: str = "") -> dict:
    m = summarize(y_true, y_prob)
    print(f"\n{'='*40}")
    if label:
        print(f"  {label}")
    print(f"  Accuracy  : {m['accuracy']:.4f}")
    print(f"  Log-Loss  : {m['log_loss']:.4f}")
    print(f"  Brier     : {m['brier']:.4f}  (mean over 3 classes; sum form {m['brier_sum']:.4f})")
    print(f"  ECE (mean): {m['ece_mean']:.4f}")
    print(f"  N samples : {m['n']}")
    return {"accuracy": m["accuracy"], "log_loss": m["log_loss"], "brier": m["brier"]}
