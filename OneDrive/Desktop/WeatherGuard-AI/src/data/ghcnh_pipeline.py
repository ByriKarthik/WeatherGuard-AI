"""Local-file GHCNh processing CLI; never falls back to GSOD or synthetic data."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
import numpy as np

from .config import GHCNhPipelineConfig
from .ghcnh import FEATURE_SPECS, clean_ghcnh, read_ghcnh_psv, write_ghcnh_reports
from .preprocessing import make_reconstruction_split_windows, prepare_splits

LOGGER = logging.getLogger("weatherguard.ghcnh")


def run(config: GHCNhPipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Process existing station-year PSV files without modifying source files."""
    if not config.years or len(set(config.years)) != len(config.years):
        raise ValueError("years must be a non-empty sequence with no duplicates")
    paths = [config.raw_dir / f"GHCNh_{config.station_id}_{year}.psv" for year in sorted(config.years)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required GHCNh input is missing: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Required GHCNh input is empty (0 bytes): {path}; restore the original NOAA data before processing")
    raw = read_ghcnh_psv(paths, expected_station_id=config.station_id)
    raw_rows_by_file = raw["_source_file"].value_counts().to_dict()
    data, candidate_features, quality = clean_ghcnh(raw)
    quality["raw_rows_by_file"] = {Path(k).name: int(v) for k, v in raw_rows_by_file.items()}
    quality["cleaned_rows_by_year"] = {str(int(year)): int(count) for year, count in data["timestamp"].dt.year.value_counts().sort_index().items()}
    quality["source_dataset"] = "NOAA Global Historical Climatology Network hourly (GHCNh)"
    quality["station_id"] = config.station_id
    quality["input_files"] = [str(p) for p in paths]
    quality["raw_column_count"] = int(raw.shape[1] - 1)  # exclude pipeline provenance column
    quality["raw_columns"] = [c for c in raw.columns if c != "_source_file"]
    quality["raw_file_metadata"] = []
    for path in paths:
        year = path.stem.rsplit("_", 1)[-1]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        quality["raw_file_metadata"].append({
            "file": path.name,
            "byte_length": path.stat().st_size,
            "sha256": digest,
            "source_url": f"https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/{year}/psv/{path.name}",
            "mutated_by_pipeline": False,
        })

    if not 0 <= config.minimum_train_feature_availability < 1:
        raise ValueError("minimum_train_feature_availability must be in [0, 1)")
    if not 0 < config.train_fraction < 1 or not 0 < config.validation_fraction < 1 or config.train_fraction + config.validation_fraction >= 1:
        raise ValueError("train/validation fractions must be positive and leave a non-empty test partition")
    ordered_candidates = pd.concat([data[["timestamp"]].reset_index(drop=True), candidate_features.reset_index(drop=True)], axis=1)
    n_rows = len(ordered_candidates)
    train_end = int(n_rows * config.train_fraction)
    validation_end = int(n_rows * (config.train_fraction + config.validation_fraction))
    if train_end < 1 or validation_end <= train_end or validation_end >= n_rows:
        raise ValueError("Configured split fractions yield an empty partition")
    selected_features: list[str] = []
    excluded_for_training_availability: dict[str, float] = {}
    for variable, (feature, _unit, _limits) in FEATURE_SPECS.items():
        if variable not in quality["features"]:
            continue
        group = ["wind_direction_sin", "wind_direction_cos"] if variable == "wind_direction" else [feature]
        if not all(column in candidate_features for column in group):
            continue
        train_availability = float(candidate_features.iloc[:train_end][group[0]].notna().mean())
        if train_availability >= config.minimum_train_feature_availability:
            selected_features.extend(group)
        else:
            excluded_for_training_availability[variable] = train_availability * 100.0
    if not selected_features:
        raise ValueError("No meteorological feature meets the training-only availability threshold")
    model_features = candidate_features[selected_features].copy()
    split_frame = pd.concat([data[["timestamp"]].reset_index(drop=True), model_features.reset_index(drop=True)], axis=1)
    splits = prepare_splits(split_frame, selected_features, config.train_fraction, config.validation_fraction)
    if config.window_size < 1:
        raise ValueError("window_size must be positive")
    windowed = make_reconstruction_split_windows(splits, config.window_size)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    years_label = "_".join(str(year) for year in sorted(config.years))
    processed_path = config.processed_dir / f"{config.station_id}_{years_label}_clean.csv"
    data.to_csv(processed_path, index=False, encoding="utf-8")
    features_path = config.processed_dir / f"{config.station_id}_{years_label}_model_features.csv"
    output_features = pd.concat([data[["timestamp"]].reset_index(drop=True), model_features.reset_index(drop=True)], axis=1)
    output_features.to_csv(features_path, index=False, encoding="utf-8")
    split_outputs: dict[str, Path] = {}
    for name, split in (("train", splits.train), ("validation", splits.validation), ("test", splits.test)):
        split_path = config.processed_dir / f"{config.station_id}_{years_label}_{name}.csv"
        split.to_csv(split_path, index=False, encoding="utf-8")
        split_outputs[name] = split_path
    windows_path = config.processed_dir / f"{config.station_id}_{years_label}_reconstruction_windows.npz"
    np.savez_compressed(
        windows_path,
        train_x=windowed.train_x,
        validation_x=windowed.validation_x,
        test_x=windowed.test_x,
        train_timestamps=windowed.train_timestamps.astype(str).to_numpy(dtype=str),
        validation_timestamps=windowed.validation_timestamps.astype(str).to_numpy(dtype=str),
        test_timestamps=windowed.test_timestamps.astype(str).to_numpy(dtype=str),
        feature_names=np.asarray(windowed.feature_names, dtype=str),
    )
    preprocessing_path = config.processed_dir / f"{config.station_id}_{years_label}_preprocessing.json"
    preprocessing = {
        "fit_partition": "train_only",
        "train_fraction": config.train_fraction,
        "validation_fraction": config.validation_fraction,
        "test_fraction": 1.0 - config.train_fraction - config.validation_fraction,
        "minimum_train_feature_availability_pct": config.minimum_train_feature_availability * 100.0,
        "selected_features": selected_features,
        "window_features": list(windowed.feature_names),
        "train_medians": {k: float(v) for k, v in splits.train_medians.items()},
        "scaler_mean": {k: float(v) for k, v in zip(splits.features, splits.scaler.mean_)},
        "scaler_scale": {k: float(v) for k, v in zip(splits.features, splits.scaler.scale_)},
        "window_size_observations": config.window_size,
        "windows_do_not_cross_gaps_or_partitions": True,
        "test_partition_used_for_fit_or_calibration": False,
    }
    preprocessing_path.write_text(json.dumps(preprocessing, indent=2) + "\n", encoding="utf-8")
    quality["available_features"] = candidate_features.columns.tolist()
    quality["selected_features"] = selected_features
    quality["selected_feature_units"] = {k: quality["feature_units"].get(k, "dimensionless") for k in selected_features}
    quality["minimum_train_feature_availability_pct"] = config.minimum_train_feature_availability * 100.0
    quality["excluded_below_train_availability_threshold_pct"] = excluded_for_training_availability
    quality["split_rows"] = {"train": int(len(splits.train)), "validation": int(len(splits.validation)), "test": int(len(splits.test))}
    quality["split_timestamp_bounds_utc"] = {
        name: {"first": str(part["timestamp"].min()), "last": str(part["timestamp"].max())}
        for name, part in (("train", splits.train), ("validation", splits.validation), ("test", splits.test))
    }
    quality["window_size_observations"] = config.window_size
    quality["window_counts"] = {"train": int(len(windowed.train_x)), "validation": int(len(windowed.validation_x)), "test": int(len(windowed.test_x))}
    quality["windows_path"] = str(windows_path)
    quality["preprocessing_artifact_path"] = str(preprocessing_path)
    quality["split_paths"] = {k: str(v) for k, v in split_outputs.items()}
    quality["cleaned_data_path"] = str(processed_path)
    quality["model_features_path"] = str(features_path)
    artifacts = write_ghcnh_reports(data, candidate_features, quality, config.reports_dir)
    LOGGER.info("Processed %d raw rows into %d timestamp-unique records for %s", len(raw), len(data), config.station_id)
    LOGGER.info("Saved processed rows to %s and audit reports to %s", processed_path, config.reports_dir)
    return data, model_features, {**quality, "reports": {k: str(v) for k, v in artifacts.items()}}


def main() -> None:
    defaults = GHCNhPipelineConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-id", default=defaults.station_id)
    parser.add_argument("--years", nargs="+", type=int, default=list(defaults.years))
    parser.add_argument("--raw-dir", type=Path, default=defaults.raw_dir)
    parser.add_argument("--processed-dir", type=Path, default=defaults.processed_dir)
    parser.add_argument("--reports-dir", type=Path, default=defaults.reports_dir)
    parser.add_argument("--min-train-availability", type=float, default=defaults.minimum_train_feature_availability)
    parser.add_argument("--train-fraction", type=float, default=defaults.train_fraction)
    parser.add_argument("--validation-fraction", type=float, default=defaults.validation_fraction)
    parser.add_argument("--window-size", type=int, default=defaults.window_size, help="number of observed records (not a fixed duration)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = GHCNhPipelineConfig(args.station_id, tuple(args.years), args.raw_dir, args.processed_dir, args.reports_dir, args.min_train_availability, args.train_fraction, args.validation_fraction, args.window_size)
    try:
        run(config)
    except Exception as exc:
        LOGGER.error("GHCNh pipeline failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
