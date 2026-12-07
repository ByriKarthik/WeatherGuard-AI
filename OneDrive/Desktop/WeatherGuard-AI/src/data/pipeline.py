"""Command-line Phase 1 NOAA acquisition and data preparation."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .config import PipelineConfig
from .download_data import acquire
from .exploration import create_eda_outputs

LOGGER = logging.getLogger("weatherguard.data")


def run(config: PipelineConfig) -> pd.DataFrame:
    """Acquire real NOAA records, save cleaned data and factual EDA artifacts."""
    data = acquire(config.station_id, config.start_year, config.end_year, config.raw_dir)
    if data.empty:
        raise RuntimeError("NOAA acquisition completed but returned no valid observations")
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    output = config.processed_dir / f"{config.station_id}_{config.start_year}_{config.end_year}_clean.csv"
    data.to_csv(output, index=False)
    LOGGER.info("Saved %d cleaned rows to %s", len(data), output)
    create_eda_outputs(data, config.reports_dir)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = PipelineConfig()
    parser.add_argument("--station-id", default=defaults.station_id, help="11-digit GSOD station identifier")
    parser.add_argument("--start-year", type=int, default=defaults.start_year)
    parser.add_argument("--end-year", type=int, default=defaults.end_year)
    parser.add_argument("--raw-dir", type=Path, default=defaults.raw_dir)
    parser.add_argument("--processed-dir", type=Path, default=defaults.processed_dir)
    parser.add_argument("--reports-dir", type=Path, default=defaults.reports_dir)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        run(PipelineConfig(args.station_id, args.start_year, args.end_year, args.raw_dir, args.processed_dir, args.reports_dir))
    except Exception as exc:
        LOGGER.error("Phase 1 data pipeline failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
