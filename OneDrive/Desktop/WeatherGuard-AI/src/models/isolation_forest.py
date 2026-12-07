"""Isolation Forest baseline for window-level weather anomaly detection."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def build_isolation_forest(
    random_state: int = 42,
    n_estimators: int = 200,
) -> IsolationForest:
    """Build an Isolation Forest using flat window features."""
    return IsolationForest(
        n_estimators=n_estimators,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )


def flatten_windows(windows: np.ndarray) -> np.ndarray:
    """Convert (window, time, feature) input to (window, flat_features)."""
    if windows.ndim != 3:
        raise ValueError("windows must have shape (window, time, feature)")
    return windows.reshape(len(windows), -1).astype(np.float32)


def isolation_scores(model: IsolationForest, windows: np.ndarray) -> np.ndarray:
    """Return anomaly scores where larger means more anomalous."""
    flat = flatten_windows(windows)
    return -model.decision_function(flat)