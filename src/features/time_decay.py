"""
Exponential time-decay sample weights.

w(t) = exp(-ln(2) / T_half * delta_t)

With T_half=730 days: a match from 2 years ago receives half the weight
of a match played today. Weights are passed to XGBoost/LightGBM's
sample_weight parameter so recent data shapes the learned coefficients more.
"""

import math
from datetime import date

import numpy as np
import polars as pl

from config import TIME_DECAY_HALF_LIFE_DAYS

_LAMBDA = math.log(2) / TIME_DECAY_HALF_LIFE_DAYS


def compute_sample_weights(
    match_dates: pl.Series,
    reference_date: date | None = None,
) -> pl.Series:
    """
    Returns a Float64 Series named 'sample_weight' with values in (0, 1].

    reference_date: the anchor point (default = today). Pass a fixed date
    (e.g., the training cutoff) for reproducible weight computation.
    """
    ref = reference_date or date.today()

    days_ago = np.array([
        max(0, (ref - d).days) if d is not None else 0
        for d in match_dates.to_list()
    ], dtype=np.float64)

    weights = np.exp(-_LAMBDA * days_ago)
    return pl.Series("sample_weight", weights, dtype=pl.Float64)
