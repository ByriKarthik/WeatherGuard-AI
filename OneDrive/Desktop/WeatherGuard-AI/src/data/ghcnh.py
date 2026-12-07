"""Parser, quality control, feature engineering, and reports for NOAA GHCNh PSV.

GHCNh is a separate source from GSOD. This module follows NOAA's documented
329-column wide PSV format and preserves the source fields as strings while
creating a separate numeric model-feature view.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
MISSING_TOKENS = {"", "-9999", "-9999.0", "-9999.00", "-9999.000", "-none", "null", "nan"}
CORE_QC_VARIABLES = {"temperature", "dew_point_temperature", "station_level_pressure", "sea_level_pressure", "wind_direction", "wind_speed"}
LEGACY_SOURCE_CODES = {"313", "314", "315", "322", "335", "343", "344", "346"}
OLD_ISD_SOURCE_CODES = {"220", "221", "222", "223", "347", "348"}
FEATURE_SPECS: dict[str, tuple[str, str, tuple[float, float] | None]] = {
    "temperature": ("temperature_c", "degC", (-90.0, 65.0)),
    "dew_point_temperature": ("dew_point_c", "degC", (-100.0, 60.0)),
    "wet_bulb_temperature": ("wet_bulb_temperature_c", "degC", (-100.0, 65.0)),
    "relative_humidity": ("relative_humidity_pct", "%", (0.0, 100.0)),
    "wind_direction": ("wind_direction_degrees", "degree_true", (0.0, 360.0)),
    "station_level_pressure": ("station_level_pressure_hpa", "hPa", (500.0, 1100.0)),
    "sea_level_pressure": ("sea_level_pressure_hpa", "hPa", (800.0, 1100.0)),
    "altimeter": ("altimeter_hpa", "hPa", (800.0, 1100.0)),
    "wind_speed": ("wind_speed_ms", "m/s", (0.0, 100.0)),
    "wind_gust": ("wind_gust_ms", "m/s", (0.0, 150.0)),
    "precipitation": ("precipitation_mm", "mm", (0.0, 2000.0)),
    "snow_depth": ("snow_depth_mm", "mm", (0.0, 10000.0)),
    "pressure_3hr_change": ("pressure_3hr_change_hpa", "hPa", (-100.0, 100.0)),
    "visibility": ("visibility_km", "km", (0.0, 100.0)),
}


class GHCNhInputError(ValueError):
    """Raised when a GHCNh PSV input is empty, malformed, or wrong-station."""


def _column_lookup(frame: pd.DataFrame) -> dict[str, str]:
    return {str(column).strip().casefold(): str(column) for column in frame.columns}


def _find_col(frame: pd.DataFrame, name: str) -> str | None:
    return _column_lookup(frame).get(name.casefold())


def read_ghcnh_psv(paths: Iterable[Path], expected_station_id: str = "INI0000VOHS") -> pd.DataFrame:
    """Read one or more NOAA PSV files without coercing source metadata.

    Empty cells and NOAA sentinels are preserved in the raw-string columns;
    parsing numeric values and missingness happens only in ``clean_ghcnh``.
    """
    path_list = [Path(p) for p in paths]
    if not path_list:
        raise GHCNhInputError("No GHCNh PSV paths supplied")
    frames: list[pd.DataFrame] = []
    expected_headers: set[str] | None = None
    for path in path_list:
        if not path.is_file():
            raise FileNotFoundError(f"GHCNh input file does not exist: {path}")
        if path.stat().st_size == 0:
            raise GHCNhInputError(f"GHCNh input file is empty (0 bytes): {path}; no observations can be inspected")
        try:
            part = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False, na_filter=False, low_memory=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise GHCNhInputError(f"Could not parse GHCNh pipe-separated file {path}: {exc}") from exc
        part.columns = [str(c).strip() for c in part.columns]
        required = {"date"}
        available = {c.casefold() for c in part.columns}
        has_station_key = bool({"station_id", "station"} & available)
        if not required.issubset(available) or not has_station_key:
            raise GHCNhInputError(f"{path} is not a documented GHCNh PSV: missing STATION (or Station_ID) / DATE headers")
        normalized = set(c.casefold() for c in part.columns)
        if expected_headers is not None and normalized != expected_headers:
            raise GHCNhInputError(f"GHCNh PSV schemas differ between input files: {path}")
        expected_headers = normalized
        id_col = _find_col(part, "Station_ID") or _find_col(part, "STATION")
        station_values = part[id_col].astype(str).str.strip()
        mismatched = station_values.ne(expected_station_id)
        if expected_station_id and mismatched.any():
            found = sorted(set(station_values[mismatched].unique()))[:10]
            raise GHCNhInputError(f"Station mismatch or missing ID in {path}: expected {expected_station_id}, found {found}")
        part["_source_file"] = str(path)
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def _numeric_values(values: pd.Series, variable: str = "") -> tuple[pd.Series, pd.Series]:
    text = values.astype(str).str.strip()
    normalized_missing = {token.casefold() for token in MISSING_TOKENS}
    variable_missing = {"999"} if variable == "wind_direction" else set()
    numeric = pd.to_numeric(text, errors="coerce")
    missing = text.str.casefold().isin(normalized_missing | variable_missing) | numeric.le(-9999)
    numeric = numeric.mask(missing)
    invalid = numeric.isna() & ~missing
    return numeric.astype(float), missing | invalid


def _qc_is_accepted(source: str, code: str, variable: str) -> tuple[bool, str]:
    """Interpret documented source-specific GHCNh QC codes conservatively."""
    source = source.strip()
    code = code.strip()
    if not code:
        return True, ""
    if variable in {"relative_humidity", "wet_bulb_temperature"} and source in LEGACY_SOURCE_CODES | OLD_ISD_SOURCE_CODES and code.casefold() in {"o", "f"}:
        return False, "derived_humidity_input_qc_flag"
    # GHCNh harmonized letter checks are flags for a named failed check.
    if variable in CORE_QC_VARIABLES and source not in LEGACY_SOURCE_CODES | OLD_ISD_SOURCE_CODES | {"345"}:
        return False, "harmonized_qc_flag"
    if source in LEGACY_SOURCE_CODES:
        if code in {"0", "1", "4", "5", "9", "A", "U", "P", "I", "M", "R"}:
            return True, ""
        if code in {"2", "3", "6", "7"}:
            return False, "legacy_suspect_or_error"
        return False, "unknown_source_qc"
    if source in OLD_ISD_SOURCE_CODES:
        if code in {"0", "1", "4"}:
            return True, ""
        if code in {"2", "3", "5"}:
            return False, "legacy_suspect_error_or_removed"
        return False, "unknown_source_qc"
    if source == "345" and variable in {"relative_humidity", "wind_speed"}:
        if code == "0":
            return True, ""
        return False, "source_345_issue_or_error"
    if source == "382" and variable.startswith("precipitation"):
        if code.casefold() in {"x", "n", "y", "k", "g", "o", "z", "m", "d", "q", "r"}:
            return False, "source_382_quality_flag"
        if code.upper() == "Q":
            return False, "source_382_quality_flag"
        return False, "unknown_source_qc"
    # Unknown source QC values have no safe universal interpretation.
    return False, "unknown_source_qc"


def clean_ghcnh(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Create a timestamp-sorted, QC-screened feature view and audit tables.

    Raw string fields are retained unchanged (except trimmed header whitespace).
    Normalized values are added as separate columns. NOAA's standard units are
    already metric for the selected meteorological variables; their values are
    validated and renamed, not converted. Wind direction becomes sine/cosine.
    Exact duplicate records and same-time competing records are resolved by
    keeping the observation with the greatest count of valid modeled features;
    ties retain first-source order and are counted in the audit summary.
    """
    if raw.empty:
        raise GHCNhInputError("GHCNh input contains no observations")
    data = raw.copy(deep=True)
    date_col = _find_col(data, "DATE")
    id_col = _find_col(data, "Station_ID") or _find_col(data, "STATION")
    if date_col is None or id_col is None:
        raise GHCNhInputError("GHCNh data must include STATION/Station_ID and DATE")
    source_cols = {v: _find_col(data, f"{v}_Source_Code") for v in FEATURE_SPECS}
    qc_cols = {v: _find_col(data, f"{v}_Quality_Code") for v in FEATURE_SPECS}
    measurement_cols = {v: _find_col(data, f"{v}_Measurement_Code") for v in FEATURE_SPECS}
    report: dict[str, object] = {"input_rows": int(len(data)), "invalid_timestamps": 0, "duplicate_timestamps_removed": 0, "features": {}}
    parsed = pd.to_datetime(data[date_col].astype(str).str.strip(), errors="coerce", utc=True)
    report["invalid_timestamps"] = int(parsed.isna().sum())
    data["timestamp"] = parsed
    data = data.loc[data["timestamp"].notna()].copy()
    feature_cols: list[str] = []
    qc_rows: list[dict[str, object]] = []
    for variable, (feature, unit, limits) in FEATURE_SPECS.items():
        value_col = _find_col(data, variable)
        if value_col is None:
            continue
        numeric, missing_mask = _numeric_values(data[value_col], variable)
        source = data[source_cols[variable]].astype(str).str.strip() if source_cols[variable] else pd.Series("", index=data.index)
        qc = data[qc_cols[variable]].astype(str).str.strip() if qc_cols[variable] else pd.Series("", index=data.index)
        measurement = data[measurement_cols[variable]].astype(str).str.strip() if measurement_cols[variable] else pd.Series("", index=data.index)
        accepted = pd.Series(True, index=data.index)
        reasons = pd.Series("", index=data.index, dtype=object)
        for idx in data.index:
            okay, reason = _qc_is_accepted(source.loc[idx], qc.loc[idx], variable)
            if not okay:
                accepted.loc[idx] = False
                reasons.loc[idx] = reason
        # NOAA measurement codes: 1 means impossible/inaccurate; precipitation
        # code 2/T is trace (real but below quantified resolution); period flags
        # denote partial or accumulated observations, not standard hourly totals.
        invalid_measurement = pd.Series(False, index=data.index)
        if variable == "precipitation":
            invalid_measurement = measurement.str.upper().isin({"1", "2", "T", "3", "4", "5", "6", "7", "8", "A", "E", "I", "J"})
        elif variable == "snow_depth":
            invalid_measurement = measurement.str.upper().isin({"1", "2", "3", "4", "5", "6", "E"})
        elif variable == "wind_direction":
            invalid_measurement = measurement.str.upper().eq("C")
        measurement_rejected_mask = invalid_measurement & ~missing_mask & numeric.notna()
        numeric = numeric.mask(missing_mask)
        numeric = numeric.mask(~accepted | invalid_measurement)
        range_invalid = pd.Series(False, index=data.index)
        if limits is not None:
            range_invalid = numeric.notna() & ~numeric.between(*limits)
            numeric = numeric.mask(range_invalid)
        data[feature] = numeric
        if variable == "wind_direction":
            direction_valid = numeric.notna()
            radians = np.deg2rad(numeric.where(direction_valid) % 360.0)
            data["wind_direction_sin"] = np.sin(radians)
            data["wind_direction_cos"] = np.cos(radians)
            feature_cols.extend(["wind_direction_sin", "wind_direction_cos"])
        else:
            feature_cols.append(feature)
        qc_groups = pd.DataFrame({"source": source, "code": qc, "accepted": accepted, "measurement": measurement, "measurement_rejected": invalid_measurement}, index=data.index)
        for (src_code, flag_code), group in qc_groups.groupby(["source", "code"], dropna=False, sort=False):
            qc_rows.append({
                "variable": variable, "flag_type": "quality", "quality_code": flag_code or "<blank>",
                "source_code": src_code or "<blank>", "count": int(len(group)),
                "accepted_count": int(group["accepted"].sum()), "excluded_count": int((~group["accepted"]).sum()),
            })
        for (src_code, flag_code), group in qc_groups.groupby(["source", "measurement"], dropna=False, sort=False):
            qc_rows.append({
                "variable": variable, "flag_type": "measurement", "quality_code": flag_code or "<blank>",
                "source_code": src_code or "<blank>", "count": int(len(group)),
                "accepted_count": int((~group["measurement_rejected"]).sum()), "excluded_count": int(group["measurement_rejected"].sum()),
            })
        feature_report = {
            "source_column": value_col,
            "feature_column": feature,
            "unit": unit,
            "raw_nonmissing": int((~missing_mask).sum()),
            "missing_or_unparseable": int(missing_mask.sum()),
            "qc_rejected": int((~accepted & ~missing_mask).sum()),
            "measurement_code_rejected": int(measurement_rejected_mask.sum()),
            "out_of_range_rejected": int(range_invalid.sum()),
            "valid_after_qc": int(numeric.notna().sum()),
            "availability_pct": float(numeric.notna().mean() * 100.0),
            "quality_reasons": {str(k): int(v) for k, v in reasons[reasons.ne("")].value_counts().items()},
        }
        report["features"][variable] = feature_report
    if not feature_cols:
        raise GHCNhInputError("No supported meteorological variables found in the GHCNh PSV columns")
    # Select one record per instant by valid feature coverage. Keep source order
    # on ties and retain the complete source row/metadata from that winner.
    data["_valid_feature_count"] = data[feature_cols].notna().sum(axis=1)
    data["_input_order"] = np.arange(len(data))
    data = data.sort_values(["timestamp", "_valid_feature_count", "_input_order"], ascending=[True, False, True], kind="stable")
    duplicate_count = int(data.duplicated("timestamp", keep="first").sum())
    report["duplicate_timestamps_removed"] = duplicate_count
    data = data.drop_duplicates("timestamp", keep="first").sort_values("timestamp", kind="stable").reset_index(drop=True)
    report["cleaned_rows"] = int(len(data))
    for variable, (feature, _unit, _limits) in FEATURE_SPECS.items():
        if variable in report["features"]:
            count = int(data[feature].notna().sum())
            report["features"][variable]["valid_after_qc"] = count
            report["features"][variable]["availability_pct"] = float(count / len(data) * 100.0) if len(data) else 0.0
    available_features = []
    for variable, (feature, _unit, _limits) in FEATURE_SPECS.items():
        if feature not in data:
            continue
        group = ["wind_direction_sin", "wind_direction_cos"] if variable == "wind_direction" else [feature]
        if not any(column in feature_cols for column in group):
            continue
        availability = float(data[group[0]].notna().mean()) if len(data) else 0.0
        if availability > 0.0:
            available_features.extend(group)
    report["available_features"] = available_features
    # Final model feature selection is done after chronological split by the
    # pipeline, using training availability only to avoid test-set leakage.
    report["feature_units"] = {
        "wind_direction_sin": "dimensionless", "wind_direction_cos": "dimensionless",
        **{v[0]: v[1] for v in FEATURE_SPECS.values() if v[0] in available_features},
    }
    report["quality_flag_counts"] = qc_rows
    return data.drop(columns=["_valid_feature_count", "_input_order"], errors="ignore"), data[available_features], report


def timestamp_frequency_report(timestamps: pd.Series) -> dict[str, object]:
    """Summarize irregular timestamps and inferred missing intervals, no resampling."""
    ts = pd.to_datetime(timestamps, errors="coerce", utc=True).dropna().sort_values().drop_duplicates()
    if len(ts) < 2:
        return {"unique_timestamps": int(len(ts)), "common_interval_minutes": None, "interval_counts_minutes": {}, "gap_count": 0, "estimated_missing_slots": 0, "gaps": [], "resampled_or_interpolated": False}
    delta_minutes = ts.diff().dropna().dt.total_seconds().div(60.0)
    rounded = delta_minutes.round(3)
    interval_counts = rounded.value_counts().sort_values(ascending=False)
    common = float(interval_counts.index[0])
    gaps = []
    estimated = 0
    for pos in range(1, len(ts)):
        delta = (ts.iloc[pos] - ts.iloc[pos - 1]).total_seconds() / 60.0
        if delta > common * 1.5:
            slots = max(int(round(delta / common)) - 1, 0)
            estimated += slots
            if len(gaps) < 100:
                gaps.append({"from_utc": ts.iloc[pos - 1].isoformat(), "to_utc": ts.iloc[pos].isoformat(), "interval_minutes": round(delta, 3), "estimated_missing_slots_at_common_cadence": slots})
    return {
        "unique_timestamps": int(len(ts)),
        "common_interval_minutes": common,
        "gap_threshold_minutes": common * 1.5,
        "interval_counts_minutes": {str(k): int(v) for k, v in interval_counts.items()},
        "gap_count": int(sum(1 for d in rounded if d > common * 1.5)),
        "estimated_missing_slots": int(estimated),
        "gap_examples_truncated_to_100": gaps,
        "gap_interpretation": "Intervals above the inferred modal-cadence threshold; estimated missing slots are heuristic and do not prove an expected report was absent.",
        "resampled_or_interpolated": False,
    }


def write_ghcnh_reports(data: pd.DataFrame, model_features: pd.DataFrame, quality_report: dict[str, object], output_dir: Path) -> dict[str, Path]:
    """Write factual missingness, feature availability, QC and cadence reports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    missing_rows = []
    for col in model_features:
        missing_rows.append({"feature": col, "unit": quality_report.get("feature_units", {}).get(col, "dimensionless"), "rows": int(len(model_features)), "missing_count": int(model_features[col].isna().sum()), "missing_fraction": float(model_features[col].isna().mean()) if len(model_features) else 0.0})
    missing_path = output_dir / "ghcnh_missingness.csv"
    pd.DataFrame(missing_rows).to_csv(missing_path, index=False)
    availability_path = output_dir / "ghcnh_feature_availability.csv"
    pd.DataFrame([{"variable": k, **v} for k, v in quality_report.get("features", {}).items()]).to_csv(availability_path, index=False)
    # Availability across every NOAA element (including categorical/report
    # fields that are not selected as continuous model inputs).
    lookup = _column_lookup(data)
    element_rows: list[dict[str, object]] = []
    quality_suffix = "_quality_code"
    for quality_key, quality_col in lookup.items():
        if not quality_key.endswith(quality_suffix):
            continue
        variable_key = quality_key[:-len(quality_suffix)]
        value_col = lookup.get(variable_key)
        if value_col is None:
            continue
        source_col = lookup.get(f"{variable_key}_source_code")
        measurement_col = lookup.get(f"{variable_key}_measurement_code")
        values = data[value_col].astype(str).str.strip()
        missing_tokens = {token.casefold() for token in MISSING_TOKENS}
        if variable_key == "wind_direction":
            missing_tokens.add("999")
        nonmissing = ~values.str.casefold().isin(missing_tokens)
        qc = data[quality_col].astype(str).str.strip()
        source = data[source_col].astype(str).str.strip() if source_col else pd.Series("", index=data.index)
        qc_screened = variable_key in quality_report.get("features", {})
        accepted = pd.Series(True, index=data.index)
        if qc_screened:
            grouped = pd.DataFrame({"source": source, "qc": qc}, index=data.index)
            for (source_code, qc_code), rows in grouped.groupby(["source", "qc"], sort=False, dropna=False):
                is_accepted, _ = _qc_is_accepted(str(source_code), str(qc_code), variable_key)
                if not is_accepted:
                    accepted.loc[rows.index] = False
        element_rows.append({
            "variable": value_col,
            "nonmissing_count": int(nonmissing.sum()),
            "missing_or_sentinel_count": int((~nonmissing).sum()),
            "raw_availability_pct": float(nonmissing.mean() * 100.0) if len(data) else 0.0,
            "quality_code_nonblank_count": int(qc.str.casefold().ne("").sum()),
            "qc_status": "screened" if qc_screened else "source metadata preserved; no model QC policy applied",
            "qc_rejected_nonmissing_count": int((nonmissing & ~accepted).sum()) if qc_screened else None,
            "qc_accepted_nonmissing_count": int((nonmissing & accepted).sum()) if qc_screened else None,
            "measurement_code_nonblank_count": int(data[measurement_col].astype(str).str.strip().ne("").sum()) if measurement_col else 0,
        })
    element_availability_path = output_dir / "ghcnh_element_availability.csv"
    pd.DataFrame(element_rows).to_csv(element_availability_path, index=False)
    qc_path = output_dir / "ghcnh_quality_control.csv"
    pd.DataFrame(quality_report.get("quality_flag_counts", [])).to_csv(qc_path, index=False)
    frequency = timestamp_frequency_report(data["timestamp"])
    frequency_path = output_dir / "ghcnh_timestamp_frequency.json"
    frequency_path.write_text(json.dumps(frequency, indent=2) + "\n", encoding="utf-8")
    summary = {**quality_report, "timestamp_frequency": frequency, "missingness_report": str(missing_path), "feature_availability_report": str(availability_path), "element_availability_report": str(element_availability_path), "quality_control_report": str(qc_path)}
    summary_path = output_dir / "ghcnh_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"missingness": missing_path, "availability": availability_path, "element_availability": element_availability_path, "quality_control": qc_path, "frequency": frequency_path, "summary": summary_path}
