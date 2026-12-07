# WeatherGuard AI

Phase 1 builds a reproducible data foundation for a future Automatic Weather Station anomaly detector. It acquires actual NOAA NCEI Global Summary of the Day (GSOD) records, documents cleaning and units, and provides preprocessing, windowing, controlled corruption, and exploratory analysis. It does not train models or provide a dashboard.

## Environment

Use Python 3.10–3.12 on Windows. Install dependencies into an isolated environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Download and prepare NOAA data

Default configuration uses GSOD station `43128099999` (Hyderabad airport candidate) for 2015–2024. Confirm the downloaded station's `NAME`, `LATITUDE`, `LONGITUDE`, and `ELEVATION` columns before treating it as the intended site. Set another official 11-digit GSOD station ID and year interval as needed:

```powershell
python -m src.data.pipeline --station-id 43128099999 --start-year 2015 --end-year 2024
```

Annual NOAA source CSVs are saved byte-for-byte with JSON source URL, station/year, download timestamp, content type, and byte size. A network/HTTP/parse error stops the run with a clear error; the pipeline never substitutes generated data. Existing raw files are reused and never overwritten automatically. Cleaned data and EDA outputs are written separately. The pipeline logs progress to stderr; failures exit nonzero.

## GHCNh primary dataset (station-year PSV files)

GHCNh is processed by a separate local-file pipeline; it does not call or fall back to GSOD. NOAA documents station-year PSV files as pipe-separated records with 329 columns, ISO-8601 `DATE` timestamps in UTC, and variable-level Measurement, Quality, Report Type, Source, and Source Station ID metadata. The official files supplied here use `STATION` as the station identifier header, which the parser preserves and validates. The official [GHCNh format and QC documentation](https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh_DOCUMENTATION.pdf) defines the schemas, units, and source-specific flags.

Run with the supplied station/year file names:

```powershell
python -m src.data.ghcnh_pipeline --station-id INI0000VOHS --years 2024 2025
```

Inputs are read from `data/raw_ghcnh/GHCNh_<station>_<year>.psv`. The reader preserves source identifiers, values, timestamps, attributes, and source-file provenance as strings. It fails explicitly on empty files, wrong station identifiers, or mismatched annual headers and never downloads a substitute. Processed observations and model features go to `data/processed_ghcnh/`; audits go to `reports/ghcnh/`.

Numeric model fields use NOAA's native units: °C for temperature/dew point/wet bulb, hPa for pressures, m/s for wind, mm for precipitation/snow depth, km for visibility, percent for humidity, and true degrees for wind direction. No conversion is applied where the source is already in those units. Direction in degrees is retained for audit and encoded as sine/cosine model features; calm-code direction and the `999` direction sentinel are unavailable rather than north. Missing numeric values include `-9999` and blank fields; invalid values are never turned into zero. A strict, documented QC policy screens NOAA harmonized letter flags, source-specific legacy flags, invalid measurement codes, and physical bounds while retaining every original flag column. Unknown nonblank QC codes are excluded conservatively. Exact/same-time duplicate records resolve deterministically to the row with the most QC-valid modeled variables, with source order breaking ties. The pipeline reports this reduction and preserves the winning row's original metadata. It retains original irregular observation times and does not resample or interpolate. For this station, all 32,694 nonmissing relative-humidity values carry NOAA measurement code `D` (derived from temperature and dew point); RH is therefore a NOAA-derived, redundant feature rather than an independent humidity-sensor measurement.

`prepare_splits` splits chronologically and fits imputation/scaling on training rows only. GHCNh feature selection uses training-partition availability (80% by default), never validation/test availability. The current 30-minute cadence data therefore excludes wind gust from the model set because it is too sparse. `make_reconstruction_split_windows` builds 48-observation LSTM-autoencoder sequences independently within each partition and breaks sequences at gaps greater than 1.5 times the partition's modal interval; it does not interpolate. Validation is reserved for model and threshold choices, while test data are reserved for final evaluation. No models or thresholds are fitted in this phase.

The 2024 and 2025 NOAA files were copied from the user's Downloads originals into `data/raw_ghcnh/`; the copies were SHA-256 checked against the originals. The pipeline reads these raw files without writing to them. Processed summaries and input hashes are in `reports/ghcnh/ghcnh_pipeline_summary.json`.

Current observed facts for station `INI0000VOHS` (`HYDERABAD INTL AIRPORT`): the files contain 16,265 (2024) and 16,442 (2025) rows, 329 columns, with no invalid timestamps or duplicate instants. The predominant timestamp interval is 30 minutes, but observation spacing is irregular. After QC, continuous feature availability is in `reports/ghcnh/ghcnh_feature_availability.csv`, all-element availability is in `reports/ghcnh/ghcnh_element_availability.csv`, and missingness and per-code QC counts are separate audit files. The default 70/15/15 chronological split contains 22,894 training, 4,906 validation, and 4,907 test rows. Actual accepted windows are reported in the generated summary, not inferred from an idealized regular hourly grid.

## Data conventions and decisions

GSOD records are daily summaries, not high-frequency telemetry from a guaranteed automatic sensor. The original NOAA columns are retained in the cleaned output alongside normalized fields. Missing sentinels are mapped to missing values before conversion (`9999.9` for temperatures/pressures, `999.9` for visibility/wind/snow, `99.99` for precipitation). GSOD precipitation flags `H` (reported zero despite hourly evidence of precipitation; incomplete daily total) and `I` (no precipitation report) are treated as missing, while measured zero under other flags is retained. NOAA source attribute columns remain present. The cleaning step parses the daily date without inventing time-of-day, removes invalid dates, stable-sorts chronologically, and keeps the last row for duplicate dates. Physically implausible values are reported and marked missing, not clipped into plausible measurements.

Conversions: Fahrenheit → Celsius; precipitation and snow depth inches → mm; wind knots → m/s; visibility miles → km; pressure mb → hPa. Relative humidity is derived only when both measured mean temperature and dew point are present, with Magnus over liquid water: `e(T) = 6.112 × exp(17.62T / (243.12 + T))` and `RH = 100 × e(Td) / e(T)`. It is clipped to the physical range [0, 100] after the inputs pass plausibility checks. No missing sensor value is derived from unrelated fields.

`prepare_splits` partitions chronologically before fitting transformations. Training medians and `StandardScaler` statistics use training rows only; missingness indicators are retained. Median-filled values are model inputs, not observations. `make_windows` creates input windows and targets at the immediately following timestamp and returns that target timestamp explicitly. Split first, then call windowing within each split to prevent windows from crossing boundaries.

`inject_anomalies` creates explicitly synthetic benchmark corruptions (spike, drift, stuck, missing, and multivariate inconsistency) in a copy of a clean table, returning cell-level exact labels for changed values. `anomaly_events` exports those labels with exact observation timestamps. Never interpret these labels as faults found in real instruments. The injected output belongs under `data/synthetic_data/`, separate from NOAA raw records.

## Exploratory analysis

The pipeline produces a factual JSON dataset summary, column missingness CSV, feature distribution plots, time-series plots, and a correlation heatmap when enough numeric features exist. Outputs describe only the records actually downloaded and cleaned; no fixed dataset statistics are claimed.

## Repository layout

```text
src/data/          acquisition, cleaning, preprocessing, injection, EDA, CLI
tests/             unit tests using small artificial fixtures only
data/raw_ghcnh/    immutable NOAA station-year PSV files
data/processed_ghcnh/ QC-screened rows, selected features, splits, windows
reports/ghcnh/     availability, missingness, QC and timestamp reports
data/raw_gsod/     verbatim NOAA annual files and source metadata (created on first run)
data/processed_data/ cleaned tables (created on first run)
data/synthetic_data/ reserved for generated benchmark corruption
reports/eda/       factual summaries and plots
```

The supplied workspace contains zero-byte files named `data/raw`, `data/processed`, and `data/synthetic`; these have been preserved and cannot serve as directories. The runnable configuration therefore uses the clearly named sibling directories above. Move or rename those placeholder files manually if you specifically require the conventional directory names.

## Tests

```powershell
python -m pytest -q
```

Tests validate GSOD cleaning plus GHCNh PSV parsing, native units, source-aware QC, sentinel handling, timestamp ordering, duplicate selection, cadence gaps, wind encoding, training-only scaler fit, partition-isolated windows, and exact synthetic anomaly timestamps. They do not require a network connection.
