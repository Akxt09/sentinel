"""Per-transaction behavioral feature engineering.

Every feature is interpretable on purpose: each one later becomes an
explainable "reason" (with its z-score) inside the investigation
narrative — explainability is a hard constraint, not an afterthought.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

UNDER_THRESHOLD_LOW = 8_500.0
UNDER_THRESHOLD_HIGH = 10_000.0


def _circular_hour_deviation(hours: np.ndarray) -> np.ndarray:
    """Deviation (in hours, 0-12) of each event from the sender's
    circular-mean hour of activity."""
    radians = hours / 24.0 * 2 * np.pi
    mean_angle = np.arctan2(np.sin(radians).mean(), np.cos(radians).mean())
    diff = np.abs(radians - mean_angle)
    diff = np.minimum(diff, 2 * np.pi - diff)
    return diff / (2 * np.pi) * 24.0


def build_transaction_features(txns: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``txns`` enriched with behavioral features."""
    df = txns.sort_values(["sender", "ts_hours"]).copy()

    # --- Amount deviation vs the sender's own history ----------------------
    grp = df.groupby("sender")["amount"]
    sender_mean = grp.transform("mean")
    sender_std = grp.transform("std").fillna(0.0)
    sender_count = grp.transform("count")
    global_mean = df["amount"].mean()
    global_std = df["amount"].std()
    z = (df["amount"] - sender_mean) / sender_std.replace(0.0, np.nan)
    z_global = (df["amount"] - global_mean) / global_std
    # Thin history -> fall back to population statistics.
    df["amount_z"] = np.where(sender_count >= 3, z.fillna(0.0), z_global)
    df["sender_mean_amount"] = sender_mean
    df["sender_txn_count"] = sender_count

    # --- Temporal habit deviation -------------------------------------------
    df["hour_dev"] = (
        df.groupby("sender")["hour"].transform(
            lambda h: pd.Series(_circular_hour_deviation(h.to_numpy()), index=h.index)
        )
    )

    # --- Velocity in a trailing 24h window ----------------------------------
    velocity = np.zeros(len(df))
    sum_24h = np.zeros(len(df))
    under_24h = np.zeros(len(df))
    pos = 0
    for _, g in df.groupby("sender", sort=False):
        ts = g["ts_hours"].to_numpy()
        amt = g["amount"].to_numpy()
        under = (
            (amt >= UNDER_THRESHOLD_LOW) & (amt < UNDER_THRESHOLD_HIGH)
        ).astype(float)
        csum = np.concatenate([[0.0], np.cumsum(amt)])
        cunder = np.concatenate([[0.0], np.cumsum(under)])
        left = np.searchsorted(ts, ts - 24.0, side="left")
        idx = np.arange(len(ts))
        velocity[pos : pos + len(ts)] = idx - left + 1
        sum_24h[pos : pos + len(ts)] = csum[idx + 1] - csum[left]
        under_24h[pos : pos + len(ts)] = cunder[idx + 1] - cunder[left]
        pos += len(ts)
    df["velocity_24h"] = velocity
    df["amount_sum_24h"] = sum_24h
    df["under_threshold_24h"] = under_24h

    # --- Pattern flags ---------------------------------------------------------
    df["under_threshold"] = (
        (df["amount"] >= UNDER_THRESHOLD_LOW) & (df["amount"] < UNDER_THRESHOLD_HIGH)
    ).astype(int)
    df["new_pair"] = (df.groupby(["sender", "receiver"]).cumcount() == 0).astype(int)

    # Dormancy break: the sender's entire activity starts late in the
    # observation window AND arrives at high velocity.
    first_ts = df.groupby("sender")["ts_hours"].transform("min")
    window_end = df["ts_hours"].max()
    df["dormancy_break"] = (
        (first_ts > window_end * 0.45) & (df["velocity_24h"] >= 4)
    ).astype(int)

    df["log_amount"] = np.log1p(df["amount"])
    return df.sort_values("ts_hours").reset_index(drop=True)


FEATURE_COLUMNS = [
    "log_amount",
    "amount_z",
    "hour_dev",
    "velocity_24h",
    "amount_sum_24h",
    "under_threshold",
    "under_threshold_24h",
    "new_pair",
    "dormancy_break",
]
