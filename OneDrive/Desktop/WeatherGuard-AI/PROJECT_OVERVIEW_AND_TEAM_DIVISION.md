# WeatherGuard AI — Complete Project Knowledge Base

## Status classification

- **Implemented and tested:** code and behavior have automated or executable evidence.
- **Runtime verified:** the item was started, loaded or served successfully in this environment.
- **Implemented but not verified:** code exists, but no successful runtime check is available.
- **Planned:** not yet implemented.
- **Limitation:** a deliberate scientific or scope constraint that must remain visible.

This audit uses those labels in place of a single unqualified "complete" claim.

## Quick start

WeatherGuard AI is a SIH26073 project for anomaly detection in multivariate weather time series. The GHCNh pipeline, LSTM Autoencoder, Isolation Forest, synthetic evaluation, test suite and offline Streamlit dashboard are implemented and verified to the extent stated in this document. Docker remains outside the core scope and has not been runtime-verified.

```powershell
Set-Location C:\Users\byrik\OneDrive\Desktop\WeatherGuard-AI
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m src.data.ghcnh_pipeline --station-id INI0000VOHS --years 2024 2025
```

The complete core pipeline can now be run with the commands below. Docker is configured but container execution could not be verified because the Docker Desktop Linux engine was unavailable.

## 1. Project objective

The project aims to use multivariate NOAA weather observations to learn normal weather behavior and detect abnormal patterns in 48-observation sequences. It is an implemented offline prototype with a trained LSTM, a trained Isolation Forest baseline and synthetic held-out evaluation. It is not a verified real-sensor-fault detector or live monitoring system.

## Requirement-to-implementation mapping

| Official requirement | Status | Evidence |
|---|---|---|
| Suitable weather-station dataset | **Implemented and tested** | Primary NOAA GHCNh station `INI0000VOHS` (Hyderabad International Airport), 2024–2025 PSV files; raw files and pipeline reports are in `data/raw_ghcnh/` and `reports/ghcnh/`. |
| Temperature readings | **Implemented and tested** | `temperature_c` and `dew_point_c` are selected model features. Native GHCNh values are in °C and are verified in `src/data/ghcnh.py` and `data/processed_ghcnh/INI0000VOHS_2024_2025_model_features.csv`. |
| Pressure readings | **Implemented with limitations** | GHCNh provides `altimeter_hpa`; 32,705 of 32,707 observations pass QC. It is altimeter setting, not direct station pressure or sea-level pressure. Station-level, sea-level and 3-hour pressure fields have no usable GHCNh values. |
| Humidity readings | **Implemented with limitations** | `relative_humidity_pct` is 99.9022% available after QC, but NOAA metadata marks 32,694 raw values as derived from temperature and dew point; it is not a fully independent humidity-sensor reading. |
| Related weather parameters | **Implemented and tested** | Wind speed, wind direction sine/cosine, visibility and missingness indicators are used; wind gust is excluded because only 6.2617% of observations are available. |
| Time-series preprocessing | **Implemented and tested** | PSV parsing, UTC timestamps, QC, missing sentinels, physical bounds, duplicate handling, median imputation, missingness indicators and `StandardScaler` are implemented in `src/data/ghcnh.py` and `src/data/preprocessing.py`. |
| Deep-learning anomaly detection | **Implemented and tested** | The saved LSTM Autoencoder reconstructs `(48, 16)` windows and scores mean squared reconstruction error in `src/models/lstm_autoencoder.py`. |
| Detection of abnormal observations | **Implemented with limitations** | Window-level reconstruction scores identify unusual held-out windows. Synthetic anomalies are detected as controlled benchmark patterns, not verified real AWS faults. |
| Evaluation using appropriate metrics | **Implemented and tested** | Precision, recall, F1, false-positive rate, PR-AUC, ROC-AUC and confusion matrices are in `reports/model_evaluation.json` and `reports/model_comparison.csv`. |
| Dashboard demonstration | **Runtime verified** | All six Streamlit sections are accessible; HTTP 200 was verified on port `8505`, and the browser pass rendered Overview, Weather trends, Anomaly monitoring, Alert details, Model performance and Offline demonstration. |

### Pressure compliance decision

The pressure requirement is therefore **partially satisfied, with a documented limitation**. The project does not contain direct station pressure or sea-level pressure in the model dataset. The GHCNh `altimeter_hpa` field is a valid pressure-related aviation measurement, but the official problem statement's pressure requirement must not be described as direct station-pressure fault monitoring.

The secondary GSOD file is not a scientifically valid substitute without major preparation. It is station `43128099999`, named `BEGUMPET AIRPORT, IN`, has 354 daily observations and remains separate from the GHCNh model. In this file, both `SLP` and `STP` contain the NOAA `9999.9`/`999.9` sentinel in 244 rows and valid values in only 110 rows. It is daily and sparse for pressure; it uses a different station identity/cadence and cannot be combined with GHCNh without explicit timestamp alignment, station equivalence, units/QC, a revised chronological evaluation design and retraining. No such combination or retraining was performed.

## 2. Verified architecture

```mermaid
flowchart LR
    RAW[GHCNh PSV files] --> READ[PSV reader]
    READ --> QC[Timestamp and NOAA QC cleaning]
    QC --> SPLIT[Chronological 70/15/15 split]
    SPLIT --> SCALE[Training-fitted median and StandardScaler]
    SCALE --> WIN[48-observation gap-safe windows]
    WIN --> TRAIN[Normal LSTM training - implemented]
    WIN --> IF[Isolation Forest baseline - implemented]
    TRAIN --> TH[Validation threshold - implemented]
    IF --> EV[Held-out synthetic evaluation - implemented]
    TH --> EV
    EV --> DASH[Streamlit dashboard - implemented]
```

## 3. Dataset status

Primary dataset:

- NOAA GHCNh
- Station ID: `INI0000VOHS`
- Hyderabad International Airport
- 2024 and 2025 PSV files
- 16,265 and 16,442 raw rows
- 32,707 cleaned timestamp-unique rows
- 30-minute predominant cadence
- 1,903 gaps above the 45-minute gap threshold
- 2,422 heuristic estimated missing slots
- No resampling or interpolation

Secondary/legacy dataset:

- NOAA GSOD
- Station ID: `43128099999`
- 354 2024 observations
- Daily data
- Not the GHCNh model dataset

Selected GHCNh features:

- `temperature_c`, °C
- `dew_point_c`, °C
- `relative_humidity_pct`, percent
- `wind_direction_sin` and `wind_direction_cos`, dimensionless
- `altimeter_hpa`, hPa
- `wind_speed_ms`, m/s
- `visibility_km`, km

Wind gust is excluded because only 6.261656% of values are available. Relative humidity is derived for many observations and is not a fully independent sensor measurement. Station-level pressure, sea-level pressure and pressure three-hour change have no usable values in these files. Altimeter setting is the only available pressure-related feature and is not interchangeable with station or sea-level pressure.

## 4. Preprocessing

- PSV values are read as strings to preserve metadata.
- UTC timestamps are parsed.
- Missing sentinels and invalid values are converted to missing values.
- NOAA Quality and Measurement Code metadata is retained.
- Known suspect and unknown QC codes are rejected conservatively.
- Physical bounds are applied.
- Duplicate timestamps are resolved deterministically.
- Splits are chronological: 70% training, 15% validation, 15% test.
- Medians and `StandardScaler` are fitted on training rows only.
- Missingness indicator columns are retained.
- 48-observation windows are created independently per partition.
- Windows do not cross gaps wider than 1.5 times the modal interval or partition boundaries.

## 5. Repository files

- `src/data/ghcnh_pipeline.py`: GHCNh CLI and pipeline orchestration.
- `src/data/ghcnh.py`: PSV parsing, QC, feature extraction and reports.
- `src/data/preprocessing.py`: imputation, scaling, chronological splits and windows.
- `src/data/anomaly_generator.py`: synthetic point and segment corruption.
- `src/data/pipeline.py`: GSOD pipeline.
- `src/data/download_data.py`: GSOD acquisition and cleaning.
- `tests/test_phase1_data.py`: GSOD and synthetic unit tests.
- `tests/test_ghcnh.py`: GHCNh and leakage unit tests.
- `dashboard/app.py`: implemented offline Streamlit dashboard; displays standardized historical features, saved synthetic-evaluation scores and model comparison, plus one-window LSTM inference.
- `src/models/lstm_autoencoder.py`: implemented LSTM architecture and reconstruction scoring.
- `src/models/isolation_forest.py`: implemented flat-window Isolation Forest baseline.
- `src/training/train_autoencoder.py`: implemented training and validation-threshold calibration.
- `src/training/evaluate.py`: implemented synthetic held-out evaluation and per-type reports.
- `Dockerfile` and `docker-compose.yml`: configuration exists, but runtime execution is deferred and Docker is not part of the verified core.

## 6. Current status

Verified and implemented:

- GHCNh raw and cleaned datasets
- Training-only preprocessing
- Chronological split artifacts
- 48-observation reconstruction windows
- A separate synthetic evaluation artifact with normal and controlled anomalous windows
- A trained LSTM Autoencoder
- A validation-derived LSTM reconstruction-error threshold
- An Isolation Forest baseline
- Held-out synthetic model evaluation
- Streamlit dashboard loading the saved model, processed test observations and saved synthetic-evaluation artifacts

Known remaining limitations:

- No real live sensor integration
- No genuine historical sensor-fault labels
- No detection-delay metric
- Docker execution must be verified in the target environment

## 7. Team division

The planned 40/30/30 technical ownership split is:

- Member 1 — 40%: LSTM architecture, training, threshold calibration and inference.
- Member 2 — 30%: GHCNh understanding, preprocessing, synthetic evaluation data and experiment analysis.
- Member 3 — 30%: Isolation Forest, evaluation, dashboard and integration testing.

All members must understand the complete pipeline and should not claim ownership until implementation evidence exists.

## 8. Verification history

- 2026-12-04: Repository audit and GHCNh/GSOD count verification.
- 2026-12-04: `python -m pytest -q` returned 15 passed and 2 setup errors caused by Windows access denial to the pytest temp directory.
- 2026-12-04: Synthetic evaluation data created with 704 normal and 352 anomalous windows.
- 2026-12-04: LSTM trained for 20 epochs on 2,483 normal training windows.
- 2026-12-04: Final test suite passed: 23 tests.
- 2026-12-04: Streamlit returned HTTP 200 at `http://127.0.0.1:8501`.
- 2026-12-05: Dashboard presentation update verified with the project virtual environment; all three tabs were opened in a browser on port 8502 because port 8501 was already occupied. The full suite passed: 23 tests.

## 9. Synthetic evaluation dataset

The artifact is `data/synthetic_data/INI0000VOHS_2024_2025_evaluation.npz`.

It contains:

- 704 clean held-out test windows
- 352 controlled anomalous windows
- Window labels `0` for normal and `1` for anomalous
- Anomaly type strings
- 352 synthetic timestamps that distinguish generated records from real observations

Type counts:

- Drift: 71
- Missing: 70
- Multivariate inconsistency: 70
- Spike: 71
- Stuck: 70

The generator copies and corrupts test windows only. It does not modify the clean test artifact or use training windows.

## 10. LSTM Autoencoder

The implementation is in `src/models/lstm_autoencoder.py`.

Actual architecture:

- Input: `(48, 16)`
- Encoder: `LSTM(32, return_sequences=False)`
- Repeat vector: `(48, 32)`
- Decoder: `LSTM(32, return_sequences=True)`
- Output: `TimeDistributed(Dense(16))`
- Loss: mean squared error
- Optimizer: Adam
- Learning rate: `0.001`
- Batch size: `64`
- Shuffle: disabled
- Seed: `42`
- Training samples: 2,483
- Validation samples: 626

The model is trained with normal training sequences only. Early stopping monitors validation loss with patience 5 and restores the best weights. ModelCheckpoint and TensorBoard are implemented in `src/training/train_autoencoder.py`.

Actual 20-epoch result:

- Final training loss: `0.24990834295749664`
- Final validation loss: `0.24170079827308655`
- Best validation loss: `0.22927327454090118`
- Validation-derived 95th-percentile threshold: `0.34237197041511536`
- Saved model: `models/lstm_autoencoder.keras`
- Training history: `reports/lstm_training_history.csv`
- Training summary: `reports/lstm_training_summary.json`

The test partition was not used to choose this threshold.

## 11. Isolation Forest baseline

The implementation is in `src/models/isolation_forest.py`.

- 200 estimators
- `contamination="auto"`
- Seed `42`
- Input: each window flattened to 768 values
- Training: normal training windows only
- Threshold: 95th percentile of normal validation scores
- Validation threshold: `0.018165581505585282`
- Larger score means more anomalous

## 12. Actual held-out results

Evaluation used 704 normal and 352 synthetic anomalous held-out windows.

LSTM:

- Precision: `0.4808510638297872`
- Recall: `0.6420454545454546`
- F1: `0.5498783454987834`
- False-positive rate: `0.3465909090909091`
- PR-AUC: `0.6416058395907767`
- ROC-AUC: `0.7167080965909092`
- Confusion matrix: TN 460, FP 244, FN 126, TP 226

Isolation Forest:

- Precision: `0.37890625`
- Recall: `0.2755681818181818`
- F1: `0.3190789473684211`
- False-positive rate: `0.22585227272727273`
- PR-AUC: `0.4154143194543775`
- ROC-AUC: `0.5503656056301653`
- Confusion matrix: TN 545, FP 159, FN 255, TP 97

All values are from `reports/model_evaluation.json` and `reports/model_comparison.csv`.

These metrics describe controlled synthetic anomalies. They are not evidence of real sensor-fault detection.

## 13. Dashboard

`dashboard/app.py` loads the saved `.keras` model, processed GHCNh test observations/windows, and the saved synthetic-evaluation outputs. Its six sections are:

- **Overview:** displays the station, archive period, latest available observation and available feature quality.
- **Weather trends:** plots physical units from the unscaled processed model-feature artifact; it identifies derived humidity and altimeter-setting limitations.
- **Anomaly monitoring:** reads the exact saved LSTM reconstruction scores, predictions, labels and anomaly types from `reports/evaluation_scores.npz`. It verifies prediction/threshold consistency and checks counts against `reports/model_evaluation.json`.
- **Alert details and explanations:** selects a flagged held-out window and computes per-feature reconstruction MSE in model-input space.
- **Model performance:** displays saved model comparison, confusion matrices, per-type metrics and chronological score shift.
- **Offline incoming-window demonstration:** runs the loaded LSTM on a selected clean held-out weather window and compares its reconstruction error with the saved validation-derived threshold. It is not a live feed.

The synthetic held-out evaluation has 1,056 windows. The LSTM flags 470: 244 false positives on normal evaluation windows and 226 true positives on synthetic anomalies. These are counts against synthetic labels, not verified real sensor faults. The model comparison and chart read saved metrics; evaluation is not recalculated by the dashboard.

Missing model, processed-data, evaluation-report/score, or validation-threshold artifacts produce visible errors and stop scoring; the application does not derive a substitute threshold from test scores.

## 14. Installation and commands

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data.ghcnh_pipeline --station-id INI0000VOHS --years 2024 2025
python -m src.data.build_evaluation_data
python -m src.training.train_autoencoder --epochs 20 --batch-size 64 --latent-size 32 --threshold-quantile 95
python -m src.training.evaluate
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
python -m pytest -q
```

Docker commands:

```powershell
docker compose build
docker compose up
```

Dockerfiles exist, but container build/runtime success has not been verified.

## 15. Remaining work

- Strengthen synthetic anomaly realism and missing-value behavior.
- Add per-observation label conversion if Windows represent multiple observations.
- Add detection-delay evaluation if a timestamped event protocol is defined.
- Browser-test all dashboard controls.
- Build and run Docker in an environment with Docker available.
- Add end-to-end pipeline test.
- Add screenshots only after visual verification.

## 16. Known technical decisions

- GHCNh is primary; GSOD is legacy/daily context.
- Altimeter setting is pressure data but station and sea-level pressure are unavailable.
- Relative humidity is largely derived and is documented as such.
- Missing values are median-imputed only for modeling and indicators are retained.
- Chronological partitioning prevents future leakage.
- Windows stop at gaps or partition boundaries.
- Normal validation data calibrates thresholds only.
- Synthetic labels are experimental and are not real fault evidence.

This handbook must be updated after every implementation phase with exact commands, created files and runtime evidence.

## 17. Detailed pressure-data explanation

The GHCNh pressure candidates are:

- `station_level_pressure`: source column `station_level_pressure`; normalized as `station_level_pressure_hpa`; 0 usable values.
- `sea_level_pressure`: source column `sea_level_pressure`; normalized as `sea_level_pressure_hpa`; 0 usable values.
- `altimeter`: source column `altimeter`; normalized as `altimeter_hpa`; 32,706 raw nonmissing values and 32,705 QC-valid values.
- `pressure_3hr_change`: no usable values.

The only suitable pressure feature is altimeter setting. It is in hPa and is selected in the model. The altimeter is not raw station pressure and is not interchangeable with sea-level pressure. The project must describe it as an aviation pressure proxy, not as station pressure.

Altimeter QC in the generated report is:

- Quality code `1`, source `223`: 32,219 accepted.
- Quality code `4`, source `223`: 260 accepted.
- Quality code `2`, source `223`: 1 rejected.
- Blank quality code, source `999`: 226 accepted.
- Blank quality code, source blank: 1 accepted.

This is enough pressure information for a multivariate anomaly prototype, but it cannot support claims of direct station-pressure or sea-level-pressure fault monitoring.

## 18. Synthetic anomaly design

`make_window_evaluation_data()` creates 704 unchanged held-out test windows and 352 corrupt copies. It does not read training windows. The five anomaly types are:

- `spike`: adds/subtracts 8 standard deviations at the final observation.
- `drift`: progressively offsets one selected feature across the entire window.
- `stuck`: sets every selected-feature value in the window to the first value.
- `missing`: sets one weather feature to the training-median value transformed by the training-fitted scaler and sets its corresponding missingness indicator to 1.
- `multivariate_inconsistency`: moves two selected features in opposite directions at the final observation.

The corruption is experimental. It is not evidence of genuine sensor failures.

The synthetic summary is [data/synthetic_data/INI0000VOHS_2024_2025_evaluation.json](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/data/synthetic_data/INI0000VOHS_2024_2025_evaluation.json). Exact counts are 71 drift, 70 missing, 70 multivariate inconsistency, 71 spike and 70 stuck.

## 19. Model implementation details

### LSTM Autoencoder

The actual implementation is [lstm_autoencoder.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/models/lstm_autoencoder.py).

- Input shape: `(48, 16)`.
- Encoder: one LSTM with 32 units.
- RepeatVector: repeats the latent vector 48 times.
- Decoder: one LSTM with 32 units.
- Output: one dense value for each of 16 features at each of 48 time steps.
- Loss: mean squared error.
- Optimizer: Adam at learning rate `0.001`.
- Batch size: 64.
- Shuffle: disabled.
- Seed: 42.
- Training windows: 2,483 normal windows.
- Validation windows: 626 normal windows.
- Early stopping: patience 5; restore best validation weights.
- Model checkpoint: save only the best validation-loss model.
- TensorBoard: records under `reports/tensorboard`.

The model learns to reconstruct normal sequences. Its window anomaly score is the mean squared difference across all time steps and features. A 95th-percentile threshold is calculated from normal validation reconstruction errors. Test labels and test scores do not select the threshold.

### Isolation Forest

The actual implementation is [isolation_forest.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/models/isolation_forest.py).

- Fit windows: 2,483 normal training windows.
- Representation: flatten `(48, 16)` into 768 values.
- Estimators: 200.
- Contamination: `auto`.
- Seed: 42.
- Higher decision score means more anomalous.
- Threshold: 95th percentile of validation anomaly scores.

Both models are evaluated on 704 normal plus 352 synthetic anomalous held-out windows.

## 20. Actual evaluation and interpretation

These values were recalculated by `python -m src.training.evaluate` on 2026-12-04:

LSTM:

- Precision `0.4808510638297872`
- Recall `0.6420454545454546`
- F1 `0.5498783454987834`
- False-positive rate `0.3465909090909091`
- PR-AUC `0.6416058395907767`
- ROC-AUC `0.7167080965909092`
- Confusion matrix: TN 460, FP 244, FN 126, TP 226.

Isolation Forest:

- Precision `0.37890625`
- Recall `0.2755681818181818`
- F1 `0.3190789473684211`
- False-positive rate `0.22585227272727273`
- PR-AUC `0.4154143194543775`
- ROC-AUC `0.5503656056301653`
- Confusion matrix: TN 545, FP 159, FN 255, TP 97.

Interpretation:

- The LSTM detected a larger fraction of the synthetic anomalies but also produced more false positives.
- Isolation Forest produced fewer false positives but detected fewer synthetic anomalies.
- These values are weak to moderate synthetic benchmark results, not real AWS fault performance.
- Detection delay is not implemented.
- Accuracy is not reported because precision and recall are more informative for this class-imbalanced-style synthetic setup.

Per-anomaly LSTM and Isolation Forest precision/recall/F1 are stored in `reports/model_evaluation.json`. For each type, normal held-out windows are negatives and only that type is positive. In one-type evaluation:

- True positive: the anomalous type window is predicted anomalous.
- False negative: the anomalous type window is predicted normal.
- False positive: a normal window is predicted anomalous.
- True negative: a normal window is predicted normal.

Corrected LSTM per-type F1 values:

- Drift: precision `0.220447`, recall `0.971831`, F1 `0.359375`
- Missing: precision `0.134752`, recall `0.542857`, F1 `0.215909`
- Multivariate inconsistency: precision `0.181208`, recall `0.771429`, F1 `0.293478`
- Spike: precision `0.146853`, recall `0.591549`, F1 `0.235294`
- Stuck: precision `0.086142`, recall `0.328571`, F1 `0.136499`

The normal false-positive set is identical within each LSTM per-type subset, so low precision is strongly influenced by the chronological test false-positive rate.

Normal reconstruction-score distribution shift:

- Validation normal mean `0.229273`, median `0.216058`, p95 `0.342372`, threshold `0.342372`.
- Chronological test normal mean `0.311763`, median `0.288562`, p95 `0.554103`.
- Test labels and test reconstruction scores were not used to choose the threshold.

The validation threshold therefore produces a higher false-positive rate on later chronological test data because normal test behavior is shifted toward larger reconstruction errors.

## 21. Dashboard verification

[dashboard/app.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/dashboard/app.py) presents six sections: Overview, Weather trends, Anomaly monitoring, Alert details and explanations, Model performance, and Offline demonstration. It loads the saved Keras model, processed observations and held-out windows, saved evaluation scores, and reports.

Current implementation and verification:

- Weather trends use the unscaled model-feature artifact and label physical units; relative humidity is identified as mostly derived, and altimeter setting is not presented as station pressure. A UTC date-range control filters observations.
- Anomaly monitoring displays the saved reconstruction scores and validation-derived threshold, alongside unmodified held-out-window counts. Synthetic benchmark metrics are separately labeled and explicitly not described as verified sensor faults.
- Alert details calculate per-feature reconstruction MSE from the selected window and the saved model's reconstruction. These mismatches are not root-cause attribution, confidence, or severity.
- Model performance presents the saved model comparison, readable confusion matrices, synthetic anomaly-type metrics, and chronological score-shift context.
- Offline demonstration runs the loaded LSTM on a selected unmodified held-out window; it is not a live sensor feed.
- The threshold is loaded from `reports/lstm_training_summary.json` and checked for normal-validation provenance. The dashboard stops on inconsistent/missing evaluation inputs rather than substituting a test-score threshold.
- Artifact consistency checks confirm the saved LSTM predictions match the threshold and that the confusion counts agree with the saved evaluation report.

Verified for this dashboard update:

- `.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider`: 26 passed.
- AST syntax checks passed for `dashboard/app.py`, `dashboard/explainability.py`, and `tests/test_dashboard.py`.
- Streamlit started on `http://127.0.0.1:8503`; an HTTP request returned status 200.
- Browser inspection navigated through and rendered all six sections. The Anomaly monitoring page showed threshold `0.342372`, 704 unmodified held-out windows, 244 above-threshold windows, and synthetic benchmark counts of 470 total flagged (244 false positives and 226 true positives). The Alert details page showed a selected-window score and its largest feature reconstruction mismatches.
- The Offline demonstration browser view ran model inference on held-out window 0 (end time `2025-09-19 09:30:00+00:00`), producing score `0.213399`, below the saved threshold.
- SHA-256 hashes for the trained LSTM, evaluation report, model comparison, training summary/history, saved evaluation scores, and synthetic evaluation data match their pre-dashboard-change values.

This remains an offline historical-data prototype. No live feed, real-time sensor protocol, independently verified fault labels, or real-world sensor-fault detection has been established. Earlier three-tab dashboard verification above is superseded by this six-section implementation and verification.

## 22. Docker and packaging verification

[Dockerfile](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/Dockerfile) uses Python 3.12 slim and starts Streamlit.

[docker-compose.yml](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/docker-compose.yml) exposes port 8501 and mounts models, reports and processed GHCNh data read-only.

Verified:

- Docker CLI exists.
- `docker compose config` produces valid configuration.

Not verified:

- Docker image build.
- Container startup.
- Container HTTP response.

`docker compose build` failed because the Docker Desktop Linux engine API returned HTTP 500/ping failure. This is an environment limitation, not a successful container build.

## 23. Resolved and known issues

Resolved:

- GHCNh and GSOD pipelines are separate; GHCNh is the primary model dataset.
- Test windows do not cross split boundaries or large time gaps.
- Validation-only threshold calibration is implemented.
- Synthetic data is separate from training and generated from held-out test windows.
- Saved model, training history and evaluation reports exist.
- The pytest temp-directory setup issue was resolved in the later run: all 23 tests pass.

Known issues:

- Synthetic labels are not real AWS fault labels.
- Missing anomaly windows use the training-median standardized value plus an explicit missingness indicator. Raw NaNs are not retained in the model tensor.
- Normal test reconstruction scores are shifted above validation scores, producing a 34.6591% LSTM false-positive rate.
- Timestamp charts use index representations to avoid timezone/extent warnings while preserving underlying observations.
- Relative humidity is mostly derived and redundant with temperature and dew point.
- Pressure is altimeter setting, not station pressure or sea-level pressure.
- Detection delay is not implemented.
- The dashboard does not accept arbitrary live CSV input or connect to a sensor feed.
- Docker runtime remains unverified.
- The notebook is empty.
- Forecasting, explainability and advanced visualisation are intentionally out of scope.

## 24. Phase checkpoint history

Checkpoint 1 — Data:

- Synthetic evaluation builder executed.
- 704 clean held-out windows plus 352 anomalous windows generated.
- Training windows were not used.

Checkpoint 2 — Deep learning:

- LSTM trained for 20 epochs.
- Final train loss `0.24990834295749664`.
- Final validation loss `0.24170079827308655`.
- Best validation loss `0.22927327454090118`.
- Validation threshold `0.34237197041511536`.
- Model saved to `models/lstm_autoencoder.keras`.

Checkpoint 3 — Evaluation:

- Isolation Forest trained on normal training windows.
- Held-out synthetic evaluation rerun after correcting missing-value representation.
- Precision, recall, F1, confusion matrix, PR-AUC and ROC-AUC reports saved.
- Per-anomaly precision, recall, F1 and confusion counts are available.
- Normal validation and chronological test reconstruction-score distributions are recorded.

Checkpoint 4 — Dashboard and packaging:

- Streamlit served status 200.
- The dashboard threshold fallback was removed.
- The incoming-window selector was clearly relabeled as an offline demonstration.
- All three dashboard tabs were manually reviewed.
- The dashboard timezone chart crash was fixed.
- Docker Compose configuration validated.
- Docker image build blocked by unavailable Docker Desktop engine.
- Full test suite passed 23 tests after the correctness fixes.

## 25. Project status and last-verified section

Last-verified: 2026-12-07.

Commands:

```powershell
Set-Location C:\Users\byrik\OneDrive\Desktop\WeatherGuard-AI
.\.venv\Scripts\Activate.ps1
python -m src.data.ghcnh_pipeline --station-id INI0000VOHS --years 2024 2025
python -m src.data.build_evaluation_data
python -m src.training.train_autoencoder --epochs 20 --batch-size 64 --latent-size 32 --threshold-quantile 95
python -m src.training.evaluate
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
python -m pytest -q
```

Verified status:

- GHCNh pipeline and reports: implemented and executed.
- Synthetic evaluation data: implemented and rerun.
- LSTM training: implemented and rerun.
- LSTM model loading: implemented and evaluation rerun.
- Isolation Forest: implemented and evaluated.
- Streamlit: served HTTP 200.
- Docker configuration exists but runtime build and execution are deferred.
- Tests: 26 passed.
- Real sensor faults: not verified.
- Live monitoring: not implemented.

## 26. Three-member contribution and viva division

Confirmed team members:

- Karthik Byri — Registration `12319604`, Roll `27`.
- Yadu Vamsi Meegada — Registration `12301540`, Roll `39`.
- Vivek Vegireddy — Registration `12307790`, Roll `44`.

The following responsibilities are a technical responsibility plan. Actual per-member source changes and presentation ownership should be confirmed in the team before claiming percentages.

### Member 1 — 40%, LSTM and deep learning

Primary files:

- [lstm_autoencoder.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/models/lstm_autoencoder.py)
- [train_autoencoder.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/training/train_autoencoder.py)
- `reports/lstm_training_history.csv`
- `reports/lstm_training_summary.json`
- `models/lstm_autoencoder.keras`

Responsibilities:

- Explain the LSTM encoder, latent vector, decoder and reconstruction output.
- Explain MSE, Adam, epochs, batch size, early stopping and checkpointing.
- Explain why only normal training windows are used.
- Explain validation-derived reconstruction thresholding.
- Demonstrate model loading and one-window reconstruction.
- Understand the relationship between reconstruction error and anomaly score.

Likely viva questions:

1. Why does an autoencoder detect anomalies?
2. Why does the encoder use `return_sequences=False`?
3. Why does the decoder use `RepeatVector`?
4. Why is MSE appropriate here?
5. Why use Adam?
6. What is an epoch?
7. What is early stopping?
8. Why restore best weights?
9. How is reconstruction error calculated?
10. Why do we not fit the threshold on test data?
11. What is the meaning of the 95th percentile?
12. Why does a high reconstruction error indicate an anomaly?
13. How does the model handle missing values?
14. What is the input tensor shape?
15. What are the model limitations?

### Member 2 — 30%, weather data and synthetic experiments

Primary files:

- [ghcnh.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/data/ghcnh.py)
- [ghcnh_pipeline.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/data/ghcnh_pipeline.py)
- [preprocessing.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/data/preprocessing.py)
- [anomaly_generator.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/data/anomaly_generator.py)
- [build_evaluation_data.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/data/build_evaluation_data.py)

Responsibilities:

- Explain GHCNh, station selection, PSV structure and the 30-minute cadence.
- Explain QC codes, sentinels, physical bounds and duplicate handling.
- Explain why station/sea-level pressure is unavailable.
- Explain altimeter setting and the derived relative-humidity limitation.
- Explain chronological splitting and training-only scaling.
- Explain gap-safe 48-observation windows.
- Explain all five synthetic anomaly types.
- Explain that synthetic labels are experimental, not real sensor faults.

Likely viva questions:

1. What does GHCNh mean?
2. Why is the GHCNh dataset suitable for this project?
3. Why are 2024 and 2025 used?
4. What is a timestamp in this data?
5. How is a missing value distinguished from a valid zero?
6. Why are unknown QC codes rejected?
7. Why is station pressure unavailable?
8. Is altimeter pressure the same as station pressure?
9. Why is relative humidity derived?
10. Why cannot time-series data be randomly split?
11. Why fit scaling on training data only?
12. How do missingness indicators work?
13. Why do windows stop at large gaps?
14. What is the difference between a spike and drift?
15. Why are synthetic anomalies not real faults?

### Member 3 — 30%, baseline, evaluation and application

Primary files:

- [isolation_forest.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/models/isolation_forest.py)
- [evaluate.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/src/training/evaluate.py)
- [app.py](/C:/Users/byrik/OneDrive/Desktop/WeatherGuard-AI/dashboard/app.py)
- `reports/model_evaluation.json`
- `reports/model_comparison.csv`

Responsibilities:

- Explain Isolation Forest and its flat-window representation.
- Explain fair comparison between sequence and flat-feature methods.
- Explain confusion matrix, precision, recall, F1, PR-AUC and ROC-AUC.
- Explain why false positives and false negatives are important.
- Explain weak and strong synthetic per-anomaly results honestly.
- Demonstrate the dashboard and distinguish offline scoring from live monitoring.
- Understand Docker and test commands.

Likely viva questions:

1. How does Isolation Forest isolate anomalies?
2. Why is Isolation Forest a baseline?
3. Why flatten the 48-by-16 window?
4. Why compare the models on the same held-out windows?
5. What is precision?
6. What is recall?
7. Why is F1 useful?
8. What is a false-positive rate?
9. Why can ROC-AUC be misleading?
10. Why is PR-AUC relevant for imbalanced anomalies?
11. Why can accuracy be insufficient?
12. How are window predictions counted?
13. What does the dashboard actually score?
14. Is this a live system?
15. What improvements would increase reliability?

All three members should understand the complete architecture. A new team member should read the quick start, architecture, pressure limitation, model sections and current status before individual sections.

## 27. Presentation guidance

Suggested flow:

1. Problem statement and SIH26073 objective.
2. AWS sensor motivation and why anomalies matter.
3. GHCNh station and 2024–2025 dataset.
4. Altimeter versus unavailable station/sea-level pressure.
5. Chronological preprocessing and 48-observation windows.
6. Synthetic anomaly examples.
7. LSTM Autoencoder architecture and training.
8. Validation threshold methodology.
9. Isolation Forest baseline.
10. Actual synthetic held-out results and limitations.
11. Streamlit offline demonstration.
12. Known limitations and next work.

Live demonstration sequence:

1. Open the project terminal.
2. Start Streamlit.
3. Show historical held-out observations and feature chart.
4. Show validation threshold and anomaly-score chart.
5. Select a window index and show Normal/Anomaly decision.
6. Show the model-comparison table.
7. State that this is offline evaluation, not a live sensor feed.
8. Show the exact saved model and report artifacts.

Do not claim real sensor-fault detection, live monitoring or Docker runtime success.

## 28. Master viva concepts

### Beginner answers

- **Anomaly:** an observation or sequence that differs sufficiently from learned normal weather behavior.
- **AWS:** an automatic weather station that measures weather variables without continuous manual observation.
- **LSTM:** a recurrent neural network that retains temporal state and is suitable for sequences.
- **Autoencoder:** a neural network trained to reconstruct its input.
- **Isolation Forest:** a tree ensemble that isolates unusual points quickly.
- **Chronological split:** orders observations by time and puts future observations into later partitions.
- **Altimeter setting:** pressure-related aviation setting, not raw station pressure or sea-level pressure.

### Intermediate answers

- Why do sequences need normal-only training? The LSTM learns a reconstruction baseline from benign observations, so unusual sequences should receive larger errors.
- Why is median imputation separate from scaling? Missing values need a finite model representation; medians and indicators preserve the difference between observed and missing values.
- Why use window-local gap handling? Long gaps indicate missing time and should not be bridged with invented weather observations.
- Why is 95th percentile a threshold? It defines a high-error boundary based on normal validation data, but the chosen percentile is an experimental operating-point policy.

### Advanced answers

- Data leakage can occur through random splitting, test-fitted scaling, test-fitted thresholding or windows that cross partition boundaries.
- Reconstruction error combines temporal and feature errors into one number and can hide which feature or time step caused the anomaly.
- ROC-AUC evaluates ranking across thresholds; PR-AUC is often more informative when anomalous examples are limited.
- Synthetic anomaly evaluation has distribution and realism limits and must not be generalized to genuine weather-station faults.
- The current missing anomaly implementation uses a missingness indicator instead of a raw missing value, avoiding silent removal.

## 29. Final completion checklist

Verified complete:

- GHCNh raw dataset and report artifacts.
- Chronological preprocessing and 48-observation windows.
- Separate synthetic evaluation dataset.
- LSTM training and saved model.
- Validation-derived LSTM threshold.
- Isolation Forest training and evaluation.
- Actual model metrics and comparison files.
- Streamlit dashboard served over HTTP.
- 26 passing tests.
- Docker Compose and Dockerfile configuration.

Not verified:

- Docker container build and runtime.
- Real fault labels.
- Detection delay.
- Live incoming weather feed.
- Real sensor monitoring deployment.

The project has a working offline deep-learning prototype, but it is not a verified real-world fault detector.

## 30. Final 2026-12-07 re-audit

### Final official audit

The existing implementation was re-audited without retraining or changing artifacts.

- The complete pytest suite returned **26 passed in 37.96 seconds**.
- Python compilation passed for `src`, `dashboard`, and `tests`.
- The saved LSTM loaded successfully with input shape `(48, 16)`.
- Protected model/evaluation artifacts had unchanged SHA-256 hashes after the audit.
- Streamlit started successfully on port `8505`; `/_stcore/health` returned HTTP 200.
- Browser verification rendered the Overview and Weather trends sections directly.
- Anomaly monitoring, Alert details, Model performance and Offline demonstration were selected and rendered in a fresh Playwright pass.
- Offline window 0 called the saved model and returned reconstruction score `0.213399`, below the saved threshold `0.342372`. It was explicitly reported as “Below threshold,” not as a real fault.
- Alert details showed the same window-level explanation behavior and identified reconstruction mismatches, not physical root causes.

### Scientific closing decision

No critical code or metric-calculation defect was found. The remaining issues are scientific limitations or presentation work, not reasons to retrain or redesign:

- pressure is altimeter setting rather than direct station pressure;
- relative humidity is largely derived;
- synthetic anomalies are benchmark labels, not real AWS faults;
- the LSTM false-positive rate is 34.66% on the chronological synthetic benchmark;
- the dashboard is offline and single-station;
- Docker runtime is not verified;
- the notebook is empty.

The implementation should be frozen and the team should move to presentation and viva preparation. The smallest scientifically valid future improvement, if a real pressure requirement is required, is to obtain direct station-pressure or sea-level-pressure GHCNh fields from a matching station and time period and then rerun preprocessing and a properly frozen validation/test evaluation. It should not be addressed by combining the sparse legacy GSOD pressure fields.

### Protected-artifact verification

The following protected artifacts were hashed before and after the re-audit and were not modified:

- `models/lstm_autoencoder.keras`
- `reports/lstm_training_history.csv`
- `reports/lstm_training_summary.json`
- `reports/model_evaluation.json`
- `reports/model_comparison.csv`
- `reports/evaluation_scores.npz`
- `data/synthetic_data/INI0000VOHS_2024_2025_evaluation.npz`
- `data/synthetic_data/INI0000VOHS_2024_2025_evaluation.json`

The Keras model was loaded successfully with input shape `(None, 48, 16)` and output shape `(None, 48, 16)`. The saved window artifact contains 2,483 training, 626 validation and 704 test windows. The saved evaluation artifact contains 704 normal and 352 synthetic anomalous windows.

### Fresh verification results

- `python -m pytest -q -p no:cacheprovider`: **26 passed in 45.18 seconds**.
- Python compilation: `src`, `dashboard`, and `tests` compiled successfully.
- Streamlit health endpoint on port `8504`: HTTP 200 with body `ok`.
- Browser navigation: Overview, Weather trends, Anomaly monitoring, Alert details and explanations, Model performance, and Offline demonstration were selected and their headings/content rendered.
- The browser pass observed the offline reconstruction score and validation threshold from the running dashboard.
- Docker build/runtime: **not verified**.
- Real sensor-fault labels: **limitation**.
- Live monitoring: **planned/not implemented**.

The project was not retrained and no protected model or evaluation score was changed.

## 31. Status matrix

- GHCNh acquisition, parsing, QC and report artifacts: **Implemented and tested**.
- NOAA 2024/2025 station metadata and raw files: **Implemented and tested**.
- Chronological split and training-fitted scaling: **Implemented and tested**.
- 48-observation gap-safe windowing: **Implemented and tested**.
- LSTM architecture and loading: **Implemented and runtime verified**.
- Validation-derived threshold: **Implemented and tested**.
- Synthetic anomaly benchmark: **Implemented and tested**.
- Isolation Forest baseline: **Implemented and tested**.
- Evaluation metrics and confusion matrices: **Implemented and tested**.
- Streamlit dashboard: **Runtime verified**.
- Interactive dashboard: **Runtime and browser-verified for all six sections**.
- Docker configuration: **Implemented but not verified**.
- Docker container build/start: **Not verified**.
- Real AWS fault-ground-truth labels: **Limitation**.
- Live monitoring: **Planned**.
- Detection delay: **Planned**.

## 32. Presentation preparation

Suggested 10–12 minute presentation:

1. SIH26073 problem and project objective.
2. Why Hyderabad International Airport GHCNh observations are used.
3. Dataset limits: altimeter setting, derived humidity and no real-fault labels.
4. QC, chronological split, training-only scaling and missingness indicators.
5. Gap-safe 48-observation sequences.
6. LSTM Autoencoder encoder, latent state, RepeatVector decoder and MSE score.
7. Validation-only 95th-percentile threshold.
8. Controlled spike, drift, stuck, missing and multivariate-inconsistency examples.
9. Isolation Forest baseline.
10. Actual synthetic metrics and the 34.66% LSTM false-positive rate.
11. Six-section offline dashboard.
12. Limitations and future scope.

Display the dashboard without calling it live. Use “model indication” and “synthetic benchmark” phrases consistently.

## 33. Individual viva preparation

### Karthik Byri

Primary preparation: LSTM architecture, training, threshold, reconstruction score and model loading.

- Know the exact input/output shape `(48, 16)`.
- Explain EarlyStopping, restore-best-weights and TensorBoard.
- Explain that validation threshold calibration does not use test labels or test scores.
- Be ready to explain the difference between training loss and reconstruction-error scores.

### Yadu Vamsi Meegada

Primary preparation: GHCNh schema, station metadata, QC, preprocessing, gap handling and synthetic data.

- Know 2024 and 2025 raw-row counts and cleaned-row count.
- Explain relative-humidity provenance and altimeter-setting limitations.
- Explain 70/15/15 chronological partitions and training-fitted medians/scaler.
- Explain that injected anomalies are controlled benchmark labels, not sensor faults.

### Vivek Vegireddy

Primary preparation: Isolation Forest, metrics, dashboard and integration.

- Explain why each 48×16 window becomes 768 flat values for Isolation Forest.
- Explain precision, recall, F1, FPR, PR-AUC, ROC-AUC and confusion matrices.
- Explain each dashboard section and saved-artifact consistency checks.
- Be ready to state honestly that Docker and live monitoring are not verified/implemented.

All three members should know the complete architecture and project status.

## 34. Common viva questions and direct answers

- **Is the project a live monitoring system?** No. It is an offline, single-station historical prototype.
- **Which pressure is available?** Altimeter setting at 32,705 QC-valid observations. It is not direct station pressure or sea-level pressure.
- **Is relative humidity independent sensor data?** Most records are NOAA-derived from temperature and dew point, not an independent humidity-sensor record.
- **How were missing values handled?** Training medians imputed model values and missingness indicators preserved the missing-location information.
- **Was the threshold tuned on test data?** No. It is the 95th percentile of normal validation reconstruction errors.
- **How did the LSTM train?** It reconstructed 2,483 normal training windows and used 626 normal validation windows for validation and threshold context.
- **What did the synthetic labels represent?** Controlled benchmark corruptions, not verified real AWS faults.
- **What is the LSTM false-positive rate?** Approximately 34.66% on the chronological held-out synthetic benchmark.
- **Why might false positives increase?** Later chronological test normal observations have higher reconstruction-error distributions than validation normal observations.
- **Why use an Isolation Forest?** It provides a conventional flat-feature baseline for comparison.
- **What are PR-AUC and ROC-AUC?** Ranking metrics over possible thresholds; PR-AUC emphasizes positive precision/recall tradeoffs, while ROC-AUC summarizes true-positive versus false-positive ranking.
- **What is a 48-observation window?** A contiguous sequence of 48 processed observations within one partition, with windows stopped at gaps or partition boundaries.
- **How is feature-level explanation produced?** The dashboard averages the square of input-minus-reconstruction by feature over the window. It indicates reconstruction mismatch, not root cause or confidence.
- **Is Docker verified?** Docker Compose configuration exists, but container build/start was not verified in this re-audit.

## 35. Debugging and handover

### Handover order

1. Read this handbook and run `python -m pytest -q`.
2. Inspect `reports/ghcnh/ghcnh_pipeline_summary.json`.
3. Inspect `reports/lstm_training_summary.json` and `reports/model_evaluation.json`.
4. Start Streamlit and navigate all six sections.
5. Confirm the saved model and evaluation artifacts still match their expected hashes.

### Common failures

- Missing model: restore `models/lstm_autoencoder.keras`; do not retrain as a workaround.
- Missing threshold: restore `reports/lstm_training_summary.json`; do not calculate it from test scores in the dashboard.
- Artifact mismatch: run the consistency tests before changing code.
- TensorFlow load error: use the project `.venv` and Python 3.12 environment.
- Streamlit port occupied: choose another port, for example `8504`.
- Docker engine unavailable: record the environment limitation and do not claim container success.
- pytest temp-directory permission error: rerun outside the broad parent Git/worktree if Windows permissions remain, and verify the exact temp configuration.

### Handover boundary

Do not retrain, regenerate synthetic data or recalculate evaluation scores merely to demonstrate success. Those actions can invalidate protected-artifact hashes and weaken reproducibility evidence.
