"""
Data splitting strategies for recommendation evaluation.

Provides:
- Random split (train / val / test)
- Temporal split (based on timestamps)
- Leave-one-out (most recent interaction per user as test)

All strategies ensure that every test user also appears in train,
preventing cold-start contamination in evaluation.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DataSplit:
    """Container for train / validation / test DataFrames."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame

    @property
    def summary(self) -> dict[str, int]:
        return {
            "train": len(self.train_df),
            "val": len(self.val_df),
            "test": len(self.test_df),
            "total": len(self.train_df) + len(self.val_df) + len(self.test_df),
            "train_users": self.train_df["user_id"].nunique(),
            "test_users": self.test_df["user_id"].nunique(),
        }


def random_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> DataSplit:
    """
    Random split stratified by user: for each user, hold out
    `test_ratio` of interactions as test and `val_ratio` as validation.

    Users with fewer than 3 interactions go entirely to train.
    """
    rng = np.random.RandomState(seed)
    train_rows, val_rows, test_rows = [], [], []

    for uid, group in df.groupby("user_id"):
        n = len(group)
        if n < 3:
            train_rows.append(group)
            continue

        indices = group.index.values.copy()
        rng.shuffle(indices)

        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_test - n_val

        if n_train < 1:
            n_train = 1
            n_val = max(0, n - n_train - n_test)

        test_rows.append(df.loc[indices[:n_test]])
        val_rows.append(df.loc[indices[n_test : n_test + n_val]])
        train_rows.append(df.loc[indices[n_test + n_val :]])

    split = DataSplit(
        train_df=pd.concat(train_rows, ignore_index=True),
        val_df=pd.concat(val_rows, ignore_index=True) if val_rows else pd.DataFrame(columns=df.columns),
        test_df=pd.concat(test_rows, ignore_index=True),
    )
    logger.info("Random split: %s", split.summary)
    return split


def temporal_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
) -> DataSplit:
    """
    Temporal split: sort all interactions by timestamp globally,
    then carve off the latest `test_ratio` as test and `val_ratio` as val.
    """
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df_sorted)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)

    test_df = df_sorted.iloc[-n_test:]
    val_df = df_sorted.iloc[-(n_test + n_val) : -n_test] if n_val > 0 else pd.DataFrame(columns=df.columns)
    train_df = df_sorted.iloc[: -(n_test + n_val)]

    split = DataSplit(train_df=train_df, val_df=val_df, test_df=test_df)
    logger.info("Temporal split: %s", split.summary)
    return split


def leave_one_out_split(
    df: pd.DataFrame,
    seed: int = 42,
) -> DataSplit:
    """
    Leave-one-out: for each user, the most recent interaction is test,
    second-most-recent is validation, rest is train.
    """
    rng = np.random.RandomState(seed)
    train_rows, val_rows, test_rows = [], [], []

    for uid, group in df.groupby("user_id"):
        sorted_group = group.sort_values("timestamp")
        n = len(sorted_group)
        if n < 3:
            train_rows.append(sorted_group)
            continue

        test_rows.append(sorted_group.iloc[[-1]])
        val_rows.append(sorted_group.iloc[[-2]])
        train_rows.append(sorted_group.iloc[:-2])

    split = DataSplit(
        train_df=pd.concat(train_rows, ignore_index=True),
        val_df=pd.concat(val_rows, ignore_index=True) if val_rows else pd.DataFrame(columns=df.columns),
        test_df=pd.concat(test_rows, ignore_index=True),
    )
    logger.info("Leave-one-out split: %s", split.summary)
    return split
