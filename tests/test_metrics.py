import numpy as np
import pytest

from src.evaluation import metrics as M


def test_brier_perfect_and_worst():
    y = np.array([0, 1, 2])
    assert M.brier(y, np.eye(3)) == 0.0
    worst = np.array([[0, 1, 0], [1, 0, 0], [1, 0, 0]], dtype=float)
    # each match: (1 + 1 + 0)/3 = 2/3
    assert M.brier(y, worst) == pytest.approx(2 / 3)
    assert M.brier_sum(y, worst) == pytest.approx(2.0)


def test_brier_uniform_is_two_ninths():
    y = np.array([0, 1, 2, 0])
    p = np.full((4, 3), 1 / 3)
    # (1-1/3)^2 + 2*(1/3)^2 = 6/9 -> /3 = 2/9
    assert M.brier(y, p) == pytest.approx(2 / 9)


def test_brier_matches_original_sklearn_definition():
    """Same definition as the original evaluate.py (mean of per-class brier_score_loss)."""
    from sklearn.metrics import brier_score_loss
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], size=200)
    y = rng.integers(0, 3, 200)
    orig = np.mean([brier_score_loss((y == k).astype(float), p[:, k]) for k in range(3)])
    assert M.brier(y, p) == pytest.approx(orig)


def test_log_loss_and_accuracy():
    y = np.array([0, 2])
    p = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    assert M.log_loss(y, p) == pytest.approx(-(np.log(0.5) + np.log(0.8)) / 2)
    assert M.accuracy(y, p) == 1.0
    # argmax tie -> lowest index (home)
    assert M.accuracy(np.array([1]), np.array([[0.4, 0.4, 0.2]])) == 0.0


def test_log_loss_clips_zero():
    assert np.isfinite(M.log_loss(np.array([1]), np.array([[1.0, 0.0, 0.0]])))


def test_ece_perfectly_calibrated_constant():
    # predicted 0.5 home for all, observed home rate exactly 0.5
    y = np.array([0, 1, 0, 2])
    p = np.tile([0.5, 0.25, 0.25], (4, 1))
    ece = M.ece_per_class(y, p)
    assert ece[0] == pytest.approx(0.0)
    assert ece[1] == pytest.approx(0.0)
    assert ece[2] == pytest.approx(0.0)


def test_ece_miscalibrated():
    y = np.zeros(10, dtype=int)
    p = np.tile([0.6, 0.2, 0.2], (10, 1))
    assert M.ece_per_class(y, p)[0] == pytest.approx(0.4)


def test_reliability_table_covers_all():
    rng = np.random.default_rng(1)
    p = rng.dirichlet([2, 1, 1], size=95)
    y = rng.integers(0, 3, 95)
    rows = M.reliability_table_home(y, p)
    assert sum(r["n"] for r in rows) == 95
    assert len(rows) == 10


def test_bootstrap_sign_and_determinism():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 300)
    good = M.one_hot(y) * 0.6 + 0.4 / 3
    bad = np.full((300, 3), 1 / 3)
    b1 = M.paired_bootstrap_brier_diff(y, good, bad, n_boot=500)
    b2 = M.paired_bootstrap_brier_diff(y, good, bad, n_boot=500)
    assert b1 == b2
    assert b1["delta"] < 0 and b1["ci95_high"] < 0


def test_input_validation():
    with pytest.raises(ValueError):
        M.brier(np.array([0]), np.array([[0.5, 0.5]]))
    with pytest.raises(ValueError):
        M.brier(np.array([3]), np.array([[0.2, 0.3, 0.5]]))
