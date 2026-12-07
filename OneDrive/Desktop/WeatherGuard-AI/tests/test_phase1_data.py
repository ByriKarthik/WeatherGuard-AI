"""Tests for data engineering behavior using small, explicitly artificial fixtures."""
import numpy as np
import pandas as pd
import pytest

from src.data.anomaly_generator import (
    ANOMALY_TYPES,
    anomaly_events,
    inject_anomalies,
    make_window_evaluation_data,
)
from src.data.download_data import clean_gsod
from src.data.preprocessing import make_windows, prepare_splits


def test_clean_gsod_units_missing_timestamp_and_rh():
    source = pd.DataFrame({
        "DATE": ["2020-01-03", "2020-01-01", "2020-01-03", "not-a-date"],
        "TEMP": [68.0, 9999.9, 68.0, 68.0], "DEWP": [50.0, 50.0, 50.0, 50.0],
        "PRCP": [0.1, 99.99, 0.1, 0.0], "WDSP": [10.0, 5.0, 10.0, 5.0],
    })
    clean = clean_gsod(source)
    assert clean["timestamp"].is_monotonic_increasing
    assert len(clean) == 2
    assert clean.loc[1, "temperature_c"] == pytest.approx(20)
    assert clean.loc[1, "precipitation_mm"] == pytest.approx(2.54)
    assert clean.loc[1, "wind_speed_ms"] == pytest.approx(5.14444)
    assert clean.loc[1, "relative_humidity_pct"] == pytest.approx(52.5, abs=2)
    assert pd.isna(clean.loc[0, "temperature_c"])
    assert pd.isna(clean.loc[0, "precipitation_mm"])


def test_split_scaler_fitted_only_on_training_rows():
    frame = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=10), "x": [0., 1., 2., 3., 4., 5., 6., 7., 8., 10000.]})
    splits = prepare_splits(frame, ["x"], train_fraction=.6, validation_fraction=.2)
    assert len(splits.train) == 6 and len(splits.validation) == 2 and len(splits.test) == 2
    assert splits.scaler.mean_[0] == pytest.approx(2.5)
    assert splits.test["x"].iloc[-1] > 1000


def test_train_median_imputation_and_indicator():
    frame = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=8), "x": [1., np.nan, 3., 4., 5., 6., 7., 8.]})
    result = prepare_splits(frame, ["x"], .5, .25)
    assert result.train["x__missing"].iloc[1] == 1
    assert np.isfinite(result.train["x"]).all()


def test_gsod_precipitation_no_report_flag_is_missing_not_zero():
    source = pd.DataFrame({"DATE": ["2020-01-01", "2020-01-02"], "PRCP": [0.0, 0.0], "PRCP_ATTRIBUTES": ["I", "G"]})
    cleaned = clean_gsod(source)
    assert pd.isna(cleaned.loc[0, "precipitation_mm"])
    assert cleaned.loc[1, "precipitation_mm"] == 0.0


def test_physically_implausible_measurement_is_missing():
    source = pd.DataFrame({"DATE": ["2020-01-01"], "TEMP": [250.0]})
    cleaned = clean_gsod(source)
    assert pd.isna(cleaned.loc[0, "temperature_c"])


def test_windows_target_timestamp_alignment():
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=5), "x": range(5)})
    x, y, dates = make_windows(frame, ["x"], window_size=2)
    assert x.shape == (3, 2, 1)
    assert y.tolist() == [[2.], [3.], [4.]]
    assert dates.tolist() == frame.timestamp.iloc[2:].tolist()


def test_injected_labels_mark_only_modified_cells_and_preserve_clean():
    clean = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=50, freq="h"), "a": np.arange(50, dtype=float), "b": np.arange(50, dtype=float) * 2})
    before = clean.copy(deep=True)
    dirty, labels = inject_anomalies(clean, ["a", "b"], fraction=.2, seed=123)
    pd.testing.assert_frame_equal(clean, before)
    assert labels.to_numpy().any()
    for col in labels:
        changed = ~np.isclose(clean[col], dirty[col], equal_nan=True)
        assert np.array_equal(changed, labels[col].to_numpy())
    events = anomaly_events(clean, labels)
    assert set(events.columns) == {"row_index", "timestamp", "feature", "synthetic_anomaly_label"}
    assert events["timestamp"].isin(clean["timestamp"]).all()


def test_empty_or_bad_input_errors():
    with pytest.raises(ValueError):
        clean_gsod(pd.DataFrame())
    with pytest.raises(ValueError):
        make_windows(pd.DataFrame(), ["x"], 0)


def test_window_evaluation_data_is_separate_and_type_labelled():
    clean = np.arange(8 * 48 * 16, dtype=np.float32).reshape(8, 48, 16)
    feature_names = [
        "temperature_c", "dew_point_c", "relative_humidity_pct",
        "wind_direction_sin", "wind_direction_cos", "altimeter_hpa",
        "wind_speed_ms", "visibility_km",
    ] + [f"missing_{index}" for index in range(8)]
    before = clean.copy()
    evaluation, labels, types = make_window_evaluation_data(
        clean,
        feature_names,
        fraction=0.75,
        seed=42,
    )
    np.testing.assert_array_equal(clean, before)
    assert evaluation.shape[0] == 14
    assert labels[:8].tolist() == [0] * 8
    assert labels[8:].tolist() == [1] * 6
    assert set(types[8:].tolist()).issubset(set(ANOMALY_TYPES))


def test_missing_window_uses_training_median_scaled_representation():
    clean = np.zeros((5, 48, 6), dtype=np.float32)
    feature_names = ["temperature_c", "dew_point_c", "wind_speed_ms",
                     "temperature_c__missing", "dew_point_c__missing", "wind_speed_ms__missing"]
    train_medians = {"temperature_c": 26.0, "dew_point_c": 19.0, "wind_speed_ms": 3.1}
    scaler_mean = {"temperature_c": 20.0, "dew_point_c": 15.0, "wind_speed_ms": 2.0}
    scaler_scale = {"temperature_c": 2.0, "dew_point_c": 1.0, "wind_speed_ms": 1.0}

    evaluation, labels, types = make_window_evaluation_data(
        clean,
        feature_names,
        fraction=1.0,
        seed=42,
        train_medians=train_medians,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
    )

    missing_positions = np.flatnonzero(types == "missing")
    assert len(missing_positions) > 0
    for position in missing_positions:
        missing_indicator_positions = [
            index for index, name in enumerate(feature_names)
            if name.endswith("__missing")
        ]
        active_indicators = [
            index for index in missing_indicator_positions
            if np.max(evaluation[position, :, index]) == 1.0
        ]
        assert len(active_indicators) == 1
        weather_index = active_indicators[0] - 3
        weather_name = feature_names[weather_index]
        expected = (
            train_medians[weather_name] - scaler_mean[weather_name]
        ) / scaler_scale[weather_name]
        np.testing.assert_allclose(evaluation[position, :, weather_index], expected)
