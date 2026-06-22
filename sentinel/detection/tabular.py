"""Tabular anomaly detection (Isolation Forest) with z-score explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from sentinel.detection.features import FEATURE_COLUMNS


class TabularAnomalyDetector:
    """Isolation Forest over interpretable behavioral features.

    ``score`` returns anomaly scores normalized to [0, 1];
    ``explain`` returns per-feature standardized deviations so every
    flag can be traced back to *which* behavior was abnormal.
    """

    def __init__(self, seed: int = 42):
        self.model = IsolationForest(
            n_estimators=300,
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(self, feats: pd.DataFrame) -> TabularAnomalyDetector:
        x = self.scaler.fit_transform(feats[FEATURE_COLUMNS])
        self.model.fit(x)
        self._fitted = True
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Detector must be fitted before scoring.")
        x = self.scaler.transform(feats[FEATURE_COLUMNS])
        raw = -self.model.score_samples(x)  # higher = more anomalous
        lo, hi = raw.min(), raw.max()
        return (raw - lo) / (hi - lo + 1e-12)

    def explain(self, feats: pd.DataFrame, idx: int) -> list[dict]:
        """Standardized deviation of each feature for one transaction,
        sorted by absolute magnitude (descending)."""
        x = self.scaler.transform(feats[FEATURE_COLUMNS])
        row = x[idx]
        contributions = [
            {
                "feature": col,
                "z_score": round(float(row[j]), 2),
                "value": round(float(feats.iloc[idx][col]), 4),
            }
            for j, col in enumerate(FEATURE_COLUMNS)
        ]
        return sorted(contributions, key=lambda c: abs(c["z_score"]), reverse=True)
