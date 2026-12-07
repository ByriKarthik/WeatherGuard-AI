"""Controlled synthetic corruption for evaluating detectors (never real faults)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

ANOMALY_TYPES = ("spike", "drift", "stuck", "missing", "multivariate_inconsistency")


def make_window_evaluation_data(
    clean_windows: np.ndarray,
    feature_names: Sequence[str],
    fraction: float = 0.5,
    seed: int = 42,
    train_medians: dict[str, float] | None = None,
    scaler_mean: dict[str, float] | None = None,
    scaler_scale: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create separate synthetic window labels for held-out evaluation only.

    The clean windows are copied.  Each selected window receives one synthetic
    benchmark corruption.  Labels are window-level: 0 for clean and 1 for
    anomalous.  ``anomaly_types`` identifies the controlled corruption type.
    This function never reads or modifies training windows.
    """
    if clean_windows.ndim != 3:
        raise ValueError("clean_windows must have shape (windows, observations, features)")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if clean_windows.shape[2] != len(feature_names):
        raise ValueError("feature_names length must match the window feature axis")

    rng = np.random.default_rng(seed)
    normal_count = len(clean_windows)
    normal_x = clean_windows.copy()
    normal_labels = np.zeros(normal_count, dtype=np.int32)
    normal_types = np.asarray(["normal"] * normal_count, dtype=str)

    anomaly_count = max(1, int(round(normal_count * fraction)))
    anomaly_count = min(anomaly_count, normal_count)
    selected = rng.choice(normal_count, size=anomaly_count, replace=False)
    corrupted = []
    anomaly_labels = []
    anomaly_types = []

    weather_feature_indices = [
        index for index, name in enumerate(feature_names)
        if "__missing" not in name
    ]
    if len(weather_feature_indices) < 2:
        raise ValueError("At least two weather features are required")

    for position, source_index in enumerate(selected):
        kind = ANOMALY_TYPES[position % len(ANOMALY_TYPES)]
        sequence = normal_x[source_index].copy()
        candidates = [
            index for index in weather_feature_indices
            if np.isfinite(sequence[:, index]).any()
        ]
        if not candidates:
            continue
        feature_index = int(rng.choice(candidates))

        if kind == "spike":
            spread = float(np.nanstd(normal_x[:, :, feature_index]))
            spread = spread if np.isfinite(spread) and spread > 0 else 1.0
            sequence[-1, feature_index] += float(rng.choice([-1.0, 1.0])) * 8.0 * spread
        elif kind == "drift":
            offsets = np.linspace(0.0, 5.0, len(sequence), dtype=np.float32)
            sequence[:, feature_index] += offsets
        elif kind == "stuck":
            sequence[:, feature_index] = sequence[0, feature_index]
        elif kind == "missing":
            missing_name = f"{feature_names[feature_index]}__missing"
            if train_medians is not None and scaler_mean is not None and scaler_scale is not None:
                feature_name = str(feature_names[feature_index])
                median = train_medians.get(feature_name)
                mean = scaler_mean.get(feature_name)
                scale = scaler_scale.get(feature_name)
                if median is None or mean is None or scale is None or not np.isfinite(scale) or scale == 0:
                    raise ValueError(f"Missing preprocessing parameters for {feature_name}")
                sequence[:, feature_index] = (float(median) - float(mean)) / float(scale)
            else:
                # For unit fixtures only, where no real scaler parameters exist.
                sequence[:, feature_index] = 0.0
            if missing_name in feature_names:
                missing_index = list(feature_names).index(missing_name)
                sequence[:, missing_index] = 1.0
        else:
            second_candidates = [index for index in candidates if index != feature_index]
            second_index = int(rng.choice(second_candidates)) if second_candidates else feature_index
            spread = float(np.nanstd(normal_x[:, :, feature_index]))
            spread = spread if np.isfinite(spread) and spread > 0 else 1.0
            sequence[-1, feature_index] += 8.0 * spread
            if second_index != feature_index:
                second_spread = float(np.nanstd(normal_x[:, :, second_index]))
                second_spread = second_spread if np.isfinite(second_spread) and second_spread > 0 else 1.0
                sequence[-1, second_index] -= 8.0 * second_spread

        sequence = np.nan_to_num(sequence, nan=0.0)
        corrupted.append(sequence)
        anomaly_labels.append(1)
        anomaly_types.append(kind)

    evaluation_x = np.concatenate([normal_x, np.asarray(corrupted, dtype=np.float32)], axis=0)
    labels = np.concatenate([normal_labels, np.asarray(anomaly_labels, dtype=np.int32)], axis=0)
    types = np.concatenate([normal_types, np.asarray(anomaly_types, dtype=str)], axis=0)
    return evaluation_x, labels, types


def inject_anomalies(
    clean: pd.DataFrame,
    features: Sequence[str],
    fraction: float = 0.01,
    seed: int = 42,
    anomaly_types: Sequence[str] = ANOMALY_TYPES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a corrupted copy and exact observation-level ground-truth labels.

    Only finite observations are eligible. A label is true only when a value was
    changed by the injector; clean data are not modified. Labels are synthetic
    benchmark truth, never assertions about faults in physical instruments.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if not anomaly_types or set(anomaly_types) - set(ANOMALY_TYPES):
        raise ValueError(f"anomaly_types must be selected from {ANOMALY_TYPES}")
    absent = [c for c in features if c not in clean]
    if absent:
        raise ValueError(f"Features absent from clean data: {absent}")
    corrupted = clean.copy(deep=True)
    labels = pd.DataFrame(False, index=clean.index, columns=features, dtype=bool)
    rng = np.random.default_rng(seed)
    eligible = np.array([i for i in clean.index if clean.loc[i, list(features)].notna().any()])
    count = max(1, int(round(len(eligible) * fraction))) if len(eligible) else 0
    selected = rng.choice(eligible, size=min(count, len(eligible)), replace=False) if count else []
    for j, row in enumerate(selected):
        kind = anomaly_types[j % len(anomaly_types)]
        candidates = [c for c in features if pd.notna(clean.at[row, c])]
        if not candidates:
            continue
        col = str(rng.choice(candidates))
        vals = pd.to_numeric(clean[col], errors="coerce")
        spread = float(vals.std(skipna=True))
        if not np.isfinite(spread) or spread == 0:
            spread = max(abs(float(clean.at[row, col])) * 0.1, 1.0)
        if kind == "spike":
            corrupted.at[row, col] = float(clean.at[row, col]) + float(rng.choice([-1, 1])) * 8 * spread
            labels.at[row, col] = corrupted.at[row, col] != clean.at[row, col]
        elif kind == "drift":
            end = min(int(row) + max(2, int(len(clean) * 0.02)), int(clean.index.max()) + 1)
            segment = [i for i in range(int(row), end) if i in clean.index and pd.notna(clean.at[i, col])]
            for offset, i in enumerate(segment, 1):
                corrupted.at[i, col] = float(clean.at[i, col]) + spread * offset / max(len(segment), 1)
                labels.at[i, col] = corrupted.at[i, col] != clean.at[i, col]
        elif kind == "stuck":
            end = min(int(row) + max(2, int(len(clean) * 0.02)), int(clean.index.max()) + 1)
            segment = [i for i in range(int(row), end) if i in clean.index and pd.notna(clean.at[i, col])]
            reference = float(clean.at[row, col])
            for i in segment:
                corrupted.at[i, col] = reference
                labels.at[i, col] = corrupted.at[i, col] != clean.at[i, col]
        elif kind == "missing":
            corrupted.at[row, col] = np.nan
            labels.at[row, col] = True
        else:  # Create an impossible relationship by altering one of two values.
            other = next((c for c in features if c != col and pd.notna(clean.at[row, c])), None)
            if other is None:
                corrupted.at[row, col] = float(clean.at[row, col]) + 8 * spread
            else:
                corrupted.at[row, col] = float(clean.at[row, col]) + 8 * spread
            labels.at[row, col] = corrupted.at[row, col] != clean.at[row, col]
    return corrupted, labels


def anomaly_events(clean: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Export cell-level synthetic labels with exact source-row timestamps.

    The input must be the untouched clean observations and the same row-indexed
    mask returned by :func:`inject_anomalies`. The event table is metadata only;
    it does not modify or annotate the clean observations.
    """
    if "timestamp" not in clean:
        raise ValueError("clean observations must include a timestamp column")
    if not clean.index.equals(labels.index):
        raise ValueError("labels and clean observations must have identical indexes")
    events: list[dict[str, object]] = []
    for feature in labels.columns:
        for index in labels.index[labels[feature].astype(bool)]:
            events.append({
                "row_index": index,
                "timestamp": clean.at[index, "timestamp"],
                "feature": feature,
                "synthetic_anomaly_label": True,
            })
    return pd.DataFrame(events, columns=["row_index", "timestamp", "feature", "synthetic_anomaly_label"])
