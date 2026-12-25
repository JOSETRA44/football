"""
Pre-registered adoption rule (docs/evaluacion-regla-sellada.md §5, §6).
"""

from __future__ import annotations

MIN_BRIER_IMPROVEMENT = 0.002

README_CLAIM = {"brier": 0.1858, "accuracy": 0.556, "log_loss": 0.9446, "n": 1060}
CLAIM_TOL_BRIER = 0.005
CLAIM_TOL_ACC = 0.02


def beats(boot: dict, ll_candidate: float, ll_reference: float) -> bool:
    """True if candidate beats reference: ΔBrier ≤ −0.002, CI high < 0, log-loss not worse."""
    return (
        boot["delta"] <= -MIN_BRIER_IMPROVEMENT
        and boot["ci95_high"] < 0
        and ll_candidate <= ll_reference
    )


def adoption_verdict(c1_vs_base: bool, c2_vs_base: bool, c2_vs_c1: bool) -> str:
    """Return 'C2', 'C1' or 'none'."""
    if c1_vs_base and c2_vs_base:
        return "C2" if c2_vs_c1 else "C1"
    if c2_vs_base:
        return "C2"
    if c1_vs_base:
        return "C1"
    return "none"


def readme_claim_reproduced(brier: float, accuracy: float) -> bool:
    return (
        abs(brier - README_CLAIM["brier"]) <= CLAIM_TOL_BRIER
        and abs(accuracy - README_CLAIM["accuracy"]) <= CLAIM_TOL_ACC
    )
