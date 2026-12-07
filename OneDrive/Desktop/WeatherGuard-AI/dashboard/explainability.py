"""Small, model-output-based explanations for dashboard window scores."""
from __future__ import annotations

import numpy as np


def per_feature_mse(inputs: np.ndarray, reconstructions: np.ndarray) -> np.ndarray:
    """Return one time-averaged reconstruction MSE per feature and window."""
    if inputs.ndim != 3 or inputs.shape != reconstructions.shape:
        raise ValueError("inputs and reconstructions must have the same (windows, time, features) shape")
    if min(inputs.shape) == 0:
        raise ValueError("inputs and reconstructions must not have empty dimensions")
    if not np.isfinite(inputs).all() or not np.isfinite(reconstructions).all():
        raise ValueError("inputs and reconstructions must contain only finite values")
    return np.mean(np.square(inputs - reconstructions), axis=1)
