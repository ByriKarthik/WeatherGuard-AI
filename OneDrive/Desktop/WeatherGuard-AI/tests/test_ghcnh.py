"""GHCNh schema and QC behavior covered using explicitly artificial fixtures."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.ghcnh import GHCNhInputError, clean_ghcnh, read_ghcnh_psv, timestamp_frequency_report
from src.data.preprocessing import make_reconstruction_split_windows, prepare_splits


def _sample_ghcnh() -> pd.DataFrame:
    return pd.DataFrame({
        "STATION": ["INI0000VOHS"] * 5,
        "Station_name": ["TEST AIRPORT"] * 5,
        "DATE": ["2024-01-01T00:00:00", "2024-01-01T01:00:00", "2024-01-01T02:00:00", "2024-01-01T02:00:00", "bad-time"],
        "temperature": ["20.0", "-9999", "22.0", "23.0", "24.0"],
        "temperature_Source_Code": ["335"] * 5,
        "temperature_Quality_Code": ["1", "1", "2", "1", "1"],
        "temperature_Measurement_Code": ["", "", "", "", ""],
        "dew_point_temperature": ["10.0", "", "12.0", "13.0", "14.0"],
        "dew_point_temperature_Source_Code": ["335"] * 5,
        "dew_point_temperature_Quality_Code": ["1"] * 5,
        "wind_direction": ["0", "90", "180", "270", "45"],
        "wind_direction_Source_Code": ["313"] * 5,
        "wind_direction_Quality_Code": ["", "", "a", "", ""],
        "wind_direction_Measurement_Code": ["N", "N", "N", "C", "N"],
        "wind_speed": ["5", "6", "7", "8", "9"],
        "wind_speed_Source_Code": ["313"] * 5,
        "wind_speed_Quality_Code": [""] * 5,
        "wind_speed_Measurement_Code": ["N"] * 5,
        "precipitation": ["0", "-9999", "0.2", "0.3", "0.0"],
        "precipitation_Source_Code": ["335"] * 5,
        "precipitation_Quality_Code": ["1"] * 5,
        "precipitation_Measurement_Code": ["", "", "T", "", ""],
    })


def test_read_psv_preserves_station_ids_metadata_and_string_types(tmp_path: Path):
    raw_path = tmp_path / "GHCNh_INI0000VOHS_2024.psv"
    _sample_ghcnh().to_csv(raw_path, sep="|", index=False)
    raw = read_ghcnh_psv([raw_path])
    assert len(raw) == 5
    assert raw.loc[0, "STATION"] == "INI0000VOHS"
    assert raw.loc[0, "temperature"] == "20.0"
    assert raw.loc[0, "temperature_Quality_Code"] == "1"
    assert "_source_file" in raw


def test_empty_raw_file_is_not_treated_as_data(tmp_path: Path):
    empty = tmp_path / "empty.psv"
    empty.write_bytes(b"")
    with pytest.raises(GHCNhInputError, match="empty"):
        read_ghcnh_psv([empty])


def test_qc_missing_values_timestamps_and_duplicate_resolution():
    raw = _sample_ghcnh()
    raw_copy = raw.copy(deep=True)
    data, features, report = clean_ghcnh(raw)
    pd.testing.assert_frame_equal(raw, raw_copy)
    assert data["timestamp"].is_monotonic_increasing
    assert len(data) == 3  # invalid timestamp removed; duplicate timestamp collapsed
    assert report["invalid_timestamps"] == 1
    assert report["duplicate_timestamps_removed"] == 1
    # At 02:00, row with valid temperature and direction wins the coverage tie.
    assert data.loc[data.timestamp.dt.hour == 2, "temperature_c"].iloc[0] == 23.0
    # Sentinel and source QC 2 are unavailable; valid observation remains.
    assert np.isnan(data.loc[data.timestamp.dt.hour == 1, "temperature_c"].iloc[0])
    assert pd.isna(data.loc[data.timestamp.dt.hour == 2, "wind_direction_sin"].iloc[0])  # calm code C has no directional vector
    assert report["features"]["temperature"]["missing_or_unparseable"] == 1
    assert report["features"]["temperature"]["qc_rejected"] == 1
    assert report["features"]["precipitation"]["measurement_code_rejected"] >= 1
    assert set(["wind_direction_sin", "wind_direction_cos"]).issubset(features.columns)


def test_wind_direction_encoding_and_units_are_noop_for_native_metric_values():
    raw = _sample_ghcnh().iloc[:2].copy()
    data, features, report = clean_ghcnh(raw)
    assert features.loc[0, "temperature_c"] == 20.0  # NOAA source is already °C
    assert features.loc[0, "wind_speed_ms"] == 5.0  # NOAA source is already m/s
    assert features.loc[0, "wind_direction_sin"] == pytest.approx(0.0, abs=1e-10)
    assert features.loc[0, "wind_direction_cos"] == pytest.approx(1.0)
    assert report["feature_units"]["temperature_c"] == "degC"


def test_wind_direction_999_is_missing_not_a_valid_angle():
    raw = _sample_ghcnh().iloc[[0]].copy()
    raw["wind_direction"] = "999"
    raw["wind_direction_Measurement_Code"] = ""
    data, _features, report = clean_ghcnh(raw)
    assert pd.isna(data.loc[0, "wind_direction_degrees"])
    assert report["features"]["wind_direction"]["missing_or_unparseable"] == 1


def test_derived_humidity_input_quality_flag_is_excluded():
    raw = _sample_ghcnh().iloc[[0]].copy()
    raw["relative_humidity"] = "55"
    raw["relative_humidity_Source_Code"] = "223"
    raw["relative_humidity_Quality_Code"] = "f"
    raw["relative_humidity_Measurement_Code"] = "D"
    data, _features, report = clean_ghcnh(raw)
    assert pd.isna(data.loc[0, "relative_humidity_pct"])
    assert report["features"]["relative_humidity"]["qc_rejected"] == 1
    assert report["features"]["relative_humidity"]["quality_reasons"] == {"derived_humidity_input_qc_flag": 1}


def test_timestamp_frequency_reports_gaps_without_interpolation():
    timestamps = pd.Series(pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T01:00Z", "2024-01-01T04:00Z"]))
    result = timestamp_frequency_report(timestamps)
    assert result["common_interval_minutes"] == 60
    assert result["gap_count"] == 1
    assert result["estimated_missing_slots"] == 2
    assert result["resampled_or_interpolated"] is False


def test_reconstruction_windows_stay_inside_each_chronological_split():
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=20, freq="h"), "x": np.arange(20, dtype=float)})
    splits = prepare_splits(frame, ["x"], train_fraction=.6, validation_fraction=.2)
    windows = make_reconstruction_split_windows(splits, window_size=3)
    assert windows.train_x.shape == (10, 3, 2)  # value plus missingness indicator
    assert windows.validation_x.shape == (2, 3, 2)
    assert windows.test_x.shape == (2, 3, 2)
    assert windows.train_timestamps.max() < windows.validation_timestamps.min()
    assert windows.validation_timestamps.max() < windows.test_timestamps.min()
    assert splits.scaler.mean_[0] == pytest.approx(5.5)  # training rows only
    assert windows.validation_x[0, 0, 0] > 1  # held-out values use train-fitted scaler


def test_reconstruction_windows_do_not_bridge_irregular_reporting_gap():
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T01:00Z", "2024-01-01T02:00Z", "2024-01-01T05:00Z", "2024-01-01T06:00Z", "2024-01-01T07:00Z"]),
        "x": np.arange(6, dtype=float),
    })
    from src.data.preprocessing import make_reconstruction_windows
    windows, end_times = make_reconstruction_windows(frame, ["x"], 3)
    assert windows.shape == (2, 3, 1)
    assert end_times.iloc[0] == frame.timestamp.iloc[2]
    assert end_times.iloc[1] == frame.timestamp.iloc[5]

