"""
Dixon-Coles (1997) bivariate Poisson correction for low-scoring football outcomes.

Standard Poisson overestimates P(0,0), P(0,1), P(1,0), P(1,1).
Dixon-Coles applies a tau correction factor to these four cells only.

P(X=i, Y=j) = tau(i,j,lam,mu,rho) * Pois(lam,i) * Pois(mu,j)

tau(0,0) = 1 - lam*mu*rho
tau(0,1) = 1 + lam*rho
tau(1,0) = 1 + mu*rho
tau(1,1) = 1 - rho
tau(i,j) = 1    for i+j >= 3
"""

import numpy as np
from scipy.stats import poisson as scipy_poisson


def dixon_coles_matrix(
    lam: float,
    mu: float,
    rho: float,
    max_goals: int = 10,
) -> np.ndarray:
    """
    Compute the (max_goals+1) x (max_goals+1) joint probability matrix.

    Returns:
        matrix[i, j] = P(home_goals=i, away_goals=j)
        All entries sum to 1.0 (normalized).
    """
    n = max_goals + 1
    # Vectorised Poisson probabilities for 0..max_goals
    goals = np.arange(n)
    p_lam = scipy_poisson.pmf(goals, lam)   # shape (n,)
    p_mu  = scipy_poisson.pmf(goals, mu)    # shape (n,)

    # Outer product: independent bivariate Poisson
    matrix = np.outer(p_lam, p_mu)          # matrix[i,j] = Pois(lam,i)*Pois(mu,j)

    # Apply Dixon-Coles tau correction to the 2x2 low-score corner
    matrix[0, 0] *= (1.0 - lam * mu * rho)
    matrix[0, 1] *= (1.0 + lam * rho)
    matrix[1, 0] *= (1.0 + mu  * rho)
    matrix[1, 1] *= (1.0 - rho)

    # Normalise (correction shifts a small amount of probability mass)
    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix
