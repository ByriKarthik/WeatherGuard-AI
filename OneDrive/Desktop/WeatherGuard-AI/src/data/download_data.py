"""Acquire and normalize NOAA NCEI Global Summary of the Day (GSOD) data."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

LOGGER = logging.getLogger(__name__)
GSOD_BASE_URL = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access"
GSOD_MISSING = -9999.0


def download_station_year(station_id: str, year: int, raw_dir: Path) -> Path:
    """Download one official annual CSV, preserving bytes and source metadata.

    Raises a descriptive RuntimeError on HTTP, network, or CSV errors. Existing
    raw files are never silently replaced; remove one explicitly to refresh it.
    """
    if not station_id.isdigit() or len(station_id) != 11:
        raise ValueError("station_id must be an 11-digit GSOD identifier")
    if not 1929 <= year <= datetime.now(timezone.utc).year:
        raise ValueError(f"year must be between 1929 and {datetime.now(timezone.utc).year}")
    target_dir = Path(raw_dir) / station_id
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / f"{year}.csv"
    metadata_path = target_dir / f"{year}.metadata.json"
    if destination.exists():
        LOGGER.info("Using existing raw file %s", destination)
        return destination
    url = f"{GSOD_BASE_URL}/{year}/{station_id}.csv"
    request = Request(url, headers={"User-Agent": "WeatherGuard-AI/0.1 (university project)"})
    try:
        with urlopen(request, timeout=45) as response:
            payload = response.read()
            content_type = response.headers.get("Content-Type", "")
            if response.status != 200:
                raise RuntimeError(f"NOAA returned HTTP {response.status} for {url}")
        if not payload.strip():
            raise RuntimeError(f"NOAA returned an empty file for {url}")
        # Validate the payload before writing a file that looks like valid raw data.
        header = pd.read_csv(BytesIO(payload), nrows=0)
        if not {"STATION", "DATE"}.issubset({str(c).strip().upper() for c in header.columns}):
            raise RuntimeError(f"NOAA response at {url} does not have GSOD STATION/DATE columns")
    except (HTTPError, URLError, TimeoutError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Failed to download/validate NOAA GSOD {station_id} {year} from {url}: {exc}") from exc
    except RuntimeError:
        raise
    destination.write_bytes(payload)
    metadata = {
        "source": "NOAA NCEI Global Summary of the Day (GSOD)",
        "source_url": url,
        "station_id": station_id,
        "year": year,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "content_type": content_type,
        "byte_length": len(payload),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Saved %d raw bytes to %s", len(payload), destination)
    return destination


def load_raw_files(paths: list[Path]) -> pd.DataFrame:
    """Load raw annual GSOD CSVs, preserving original source columns."""
    if not paths:
        raise ValueError("No raw GSOD files supplied")
    frames = []
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Raw GSOD file does not exist: {path}")
        frames.append(pd.read_csv(path, low_memory=False))
    return pd.concat(frames, ignore_index=True)


def clean_gsod(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean GSOD observations, convert units, and derive RH when possible.

    NOAA convention: numeric ``9999.9`` (and ``999.9`` for precipitation) is
    missing. GSOD source units are Fahrenheit, inches, knots, miles and mb.
    Daily timestamps are interpreted as dates without inventing an observation
    time or timezone. Values outside physical bounds are marked missing.
    """
    if raw.empty:
        raise ValueError("GSOD input contains no rows")
    data = raw.copy()
    data.columns = [str(c).strip().upper() for c in data.columns]
    if "DATE" not in data:
        raise ValueError("GSOD data is missing the required DATE column")
    numeric = ["TEMP", "DEWP", "SLP", "STP", "VISIB", "WDSP", "MXSPD", "GUST", "MAX", "MIN", "PRCP", "SNDP"]
    present = [name for name in numeric if name in data]
    missing_sentinels = {"TEMP": 9999.9, "DEWP": 9999.9, "SLP": 9999.9, "STP": 9999.9,
                          "VISIB": 999.9, "WDSP": 999.9, "MXSPD": 999.9, "GUST": 999.9, "MAX": 9999.9,
                          "MIN": 9999.9, "PRCP": 99.99, "SNDP": 999.9}
    for col in present:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data.loc[data[col] == missing_sentinels[col], col] = float("nan")
    data["timestamp"] = pd.to_datetime(data["DATE"], errors="coerce", utc=False)
    invalid_dates = int(data["timestamp"].isna().sum())
    if invalid_dates:
        LOGGER.warning("Dropped %d rows with invalid dates", invalid_dates)
        data = data.dropna(subset=["timestamp"])
    # Fahrenheit to Celsius; source extrema columns are Fahrenheit too.
    for source, target in (("TEMP", "temperature_c"), ("DEWP", "dew_point_c"), ("MAX", "temperature_max_c"), ("MIN", "temperature_min_c")):
        if source in data:
            data[target] = (data[source] - 32.0) * (5.0 / 9.0)
    for source, target in (("SLP", "sea_level_pressure_hpa"), ("STP", "station_pressure_hpa")):
        if source in data:
            data[target] = data[source]
    if "VISIB" in data:
        data["visibility_km"] = data["VISIB"] * 1.609344
    for source, target in (("WDSP", "wind_speed_ms"), ("MXSPD", "wind_max_speed_ms"), ("GUST", "wind_gust_ms")):
        if source in data:
            data[target] = data[source] * 0.514444
    if "PRCP" in data:
        data["precipitation_mm"] = data["PRCP"] * 25.4
        if "PRCP_ATTRIBUTES" in data:
            # GSOD H means zero reported despite precipitation in hourly data
            # (possibly trace; incomplete daily total); I means no precip report.
            # Preserve measured zero for other flags and retain the source flag.
            incomplete = data["PRCP_ATTRIBUTES"].astype(str).str.strip().str.upper().isin(["H", "I"])
            data.loc[incomplete, "precipitation_mm"] = float("nan")
    if "SNDP" in data:
        data["snow_depth_mm"] = data["SNDP"] * 25.4
    for col, (lower, upper) in {
        "temperature_c": (-90, 65), "dew_point_c": (-100, 60), "temperature_max_c": (-90, 70),
        "temperature_min_c": (-100, 65), "relative_humidity_pct": (0, 100),
        "sea_level_pressure_hpa": (800, 1100), "station_pressure_hpa": (500, 1100),
        "visibility_km": (0, 100), "wind_speed_ms": (0, 100), "wind_max_speed_ms": (0, 120),
        "wind_gust_ms": (0, 150), "precipitation_mm": (0, 2000), "snow_depth_mm": (0, 10000),
    }.items():
        if col in data:
            bad = data[col].notna() & ~data[col].between(lower, upper)
            if bad.any():
                LOGGER.warning("Set %d physically implausible %s values to missing", int(bad.sum()), col)
                data.loc[bad, col] = float("nan")
    if {"temperature_c", "dew_point_c"}.issubset(data.columns):
        both = data["temperature_c"].notna() & data["dew_point_c"].notna()
        # Magnus over liquid water: 6.112 exp(17.62*T/(243.12+T)); RH=100*es(Td)/es(T).
        t = data.loc[both, "temperature_c"]
        td = data.loc[both, "dew_point_c"]
        rh = 100.0 * (17.62 * td / (243.12 + td)).apply(__import__("math").exp) / (17.62 * t / (243.12 + t)).apply(__import__("math").exp)
        data.loc[both, "relative_humidity_pct"] = rh.clip(0, 100)
    data = data.sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return data


def acquire(station_id: str, start_year: int, end_year: int, raw_dir: Path) -> pd.DataFrame:
    """Download all configured years, then return cleaned daily observations."""
    if start_year > end_year:
        raise ValueError("start_year must be less than or equal to end_year")
    paths = [download_station_year(station_id, year, raw_dir) for year in range(start_year, end_year + 1)]
    return clean_gsod(load_raw_files(paths))
