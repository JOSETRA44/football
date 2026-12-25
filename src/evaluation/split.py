"""
Sealed temporal split (docs/evaluacion-regla-sellada.md §2). Do not edit
these dates after measuring.
"""

from __future__ import annotations

from datetime import date

import polars as pl

TRAIN_END = date(2021, 12, 31)
VAL_START = date(2022, 1, 1)
VAL_END = date(2022, 12, 31)
TEST_START = date(2023, 1, 1)
TEST_END = date(2025, 12, 31)


def canonical_sort(df: pl.DataFrame) -> pl.DataFrame:
    """Canonical temporal order: (match_date, kick_off nulls last, match_id)."""
    by = ["match_date"]
    if "kick_off" in df.columns:
        by.append("kick_off")
    by.append("match_id")
    return df.sort(by, nulls_last=True, maintain_order=True)


def temporal_split(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return (train, val, test). Matches after TEST_END are dropped."""
    d = pl.col("match_date")
    train = df.filter(d <= TRAIN_END)
    val = df.filter((d >= VAL_START) & (d <= VAL_END))
    test = df.filter((d >= TEST_START) & (d <= TEST_END))
    return train, val, test
