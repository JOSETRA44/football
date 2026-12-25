from src.evaluation.decision import beats, adoption_verdict, readme_claim_reproduced


def _b(delta, hi):
    return {"delta": delta, "ci95_low": delta - 0.01, "ci95_high": hi}


def test_beats_requires_all_three_conditions():
    assert beats(_b(-0.003, -0.0005), 0.99, 1.0)
    assert not beats(_b(-0.001, -0.0001), 0.99, 1.0)   # improvement too small
    assert not beats(_b(-0.003, 0.0001), 0.99, 1.0)    # CI crosses 0
    assert not beats(_b(-0.003, -0.0005), 1.01, 1.0)   # log-loss worse


def test_adoption_prefers_simpler_unless_complex_wins():
    assert adoption_verdict(True, True, False) == "C1"
    assert adoption_verdict(True, True, True) == "C2"
    assert adoption_verdict(False, True, False) == "C2"
    assert adoption_verdict(True, False, False) == "C1"
    assert adoption_verdict(False, False, True) == "none"


def test_readme_claim_tolerance():
    assert readme_claim_reproduced(0.1858, 0.556)
    assert readme_claim_reproduced(0.1900, 0.540)
    assert not readme_claim_reproduced(0.1950, 0.556)
    assert not readme_claim_reproduced(0.1858, 0.50)
