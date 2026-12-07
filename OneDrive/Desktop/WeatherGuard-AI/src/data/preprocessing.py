"""Leakage-safe chronological preparation and windowing for daily weather data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class PreparedSplits:
    """Chronological partitions and training-fitted preprocessing artifacts."""
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    features: tuple[str, ...]
    scaler: StandardScaler
    train_medians: pd.Series


@dataclass
class WindowedSplits:
    """Partition-local sequences and the timestamps they reconstruct."""
    train_x: np.ndarray
    validation_x: np.ndarray
    test_x: np.ndarray
    train_timestamps: pd.Series
    validation_timestamps: pd.Series
    test_timestamps: pd.Series
    feature_names: tuple[str, ...]


def prepare_splits(
    frame: pd.DataFrame,
    features: Sequence[str],
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> PreparedSplits:
    """Split chronologically, impute from train medians, then fit scaler on train.

    Missingness indicator columns are added for each requested feature. Missing
    source values are never backfilled from future observations; median
    imputation is strictly a modeling representation, not a claim of measurement.
    """
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("fractions must be positive and leave a non-empty test partition")
    missing = [c for c in features if c not in frame]
    if missing:
        raise ValueError(f"Missing requested feature columns: {missing}")
    if len(frame) < 3:
        raise ValueError("At least three rows are required for chronological splitting")
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True).copy()
    n = len(ordered)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    if train_end < 1 or validation_end <= train_end or validation_end >= n:
        raise ValueError("Fractions yield an empty chronological partition")
    values = ordered.loc[:, features].apply(pd.to_numeric, errors="coerce")
    train_medians = values.iloc[:train_end].median()
    all_missing = train_medians[train_medians.isna()].index.tolist()
    if all_missing:
        raise ValueError(f"Cannot impute features entirely missing in training data: {all_missing}")
    indicators = values.isna().astype("float32").add_suffix("__missing")
    imputed = values.fillna(train_medians)
    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(imputed.iloc[:train_end]), columns=features, index=ordered.index[:train_end])
    if train_end < n:
        scaled = pd.concat([scaled, pd.DataFrame(scaler.transform(imputed.iloc[train_end:]), columns=features, index=ordered.index[train_end:])])
    transformed = pd.concat([ordered[["timestamp"]], scaled, indicators], axis=1)
    return PreparedSplits(
        train=transformed.iloc[:train_end].reset_index(drop=True),
        validation=transformed.iloc[train_end:validation_end].reset_index(drop=True),
        test=transformed.iloc[validation_end:].reset_index(drop=True),
        features=tuple(features), scaler=scaler, train_medians=train_medians,
    )


def make_windows(
    frame: pd.DataFrame,
    features: Sequence[str],
    window_size: int,
    target_column: str | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Create windows and align each target with the timestamp after its input.

    With no target column, target values are the feature vector at that same
    next timestamp, useful for reconstruction/forecasting evaluation. Returns
    ``X`` with shape (samples, window_size, features), ``y`` and target dates.
    """
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    required = list(features) + ([target_column] if target_column else [])
    missing = [c for c in required if c not in frame]
    if missing:
        raise ValueError(f"Missing window columns: {missing}")
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if len(ordered) <= window_size:
        raise ValueError(f"Need more than window_size={window_size} rows, received {len(ordered)}")
    values = ordered.loc[:, features].to_numpy(dtype=np.float32)
    target_values = ordered[target_column].to_numpy() if target_column else values
    count = len(ordered) - window_size
    x = np.stack([values[i:i + window_size] for i in range(count)])
    y = np.asarray([target_values[i + window_size] for i in range(count)])
    return x, y, ordered["timestamp"].iloc[window_size:].reset_index(drop=True)


def make_reconstruction_windows(
    frame: pd.DataFrame,
    features: Sequence[str],
    window_size: int,
) -> tuple[np.ndarray, pd.Series]:
    """Create same-window LSTM-autoencoder inputs and end timestamps.

    Every sample is a contiguous slice from this supplied partition only. A
    cadence is inferred as the modal positive interval; samples never cross a
    gap larger than 1.5 times that interval. Timestamps identify the final
    observation in each window. No time or feature interpolation is performed.
    """
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    missing = [column for column in ["timestamp", *features] if column not in frame]
    if missing:
        raise ValueError(f"Missing reconstruction-window columns: {missing}")
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if len(ordered) < window_size:
        raise ValueError(f"Need at least window_size={window_size} rows, received {len(ordered)}")
    values = ordered.loc[:, features].to_numpy(dtype=np.float32)
    timestamps = pd.to_datetime(ordered["timestamp"], errors="coerce", utc=True)
    diffs = timestamps.diff().dropna().dt.total_seconds().div(60.0)
    positive_diffs = diffs[diffs > 0]
    cadence = float(positive_diffs.round(3).mode().iloc[0]) if not positive_diffs.empty else None
    boundaries = [0]
    if cadence is not None:
        boundaries.extend(int(position) for position in diffs[diffs > cadence * 1.5].index)
    boundaries.append(len(ordered))
    windows: list[np.ndarray] = []
    end_positions: list[int] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        for window_start in range(start, max(start, end - window_size + 1)):
            window_end = window_start + window_size
            windows.append(values[window_start:window_end])
            end_positions.append(window_end - 1)
    if not windows:
        return np.empty((0, window_size, len(features)), dtype=np.float32), ordered["timestamp"].iloc[0:0].reset_index(drop=True)
    return np.stack(windows), ordered["timestamp"].iloc[end_positions].reset_index(drop=True)


def make_reconstruction_split_windows(
    splits: PreparedSplits,
    window_size: int,
) -> WindowedSplits:
    """Window train, validation, and test independently to forbid boundary bleed.

    The training sequences are intended for model fitting. Validation sequences
    are for model/threshold selection. Test sequences are reserved for final
    evaluation; this helper performs no fitting or calibration.
    """
    indicators = [f"{feature}__missing" for feature in splits.features if f"{feature}__missing" in splits.train]
    window_features = tuple([*splits.features, *indicators])
    train_x, train_ts = make_reconstruction_windows(splits.train, window_features, window_size)
    validation_x, validation_ts = make_reconstruction_windows(splits.validation, window_features, window_size)
    test_x, test_ts = make_reconstruction_windows(splits.test, window_features, window_size)
    return WindowedSplits(train_x, validation_x, test_x, train_ts, validation_ts, test_ts, window_features)
