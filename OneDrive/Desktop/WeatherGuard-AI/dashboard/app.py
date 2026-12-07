"""Offline WeatherGuard AI monitoring dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from dashboard.explainability import per_feature_mse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_FEATURES_PATH = PROJECT_ROOT / "data/processed_ghcnh/INI0000VOHS_2024_2025_model_features.csv"
WINDOWS_PATH = PROJECT_ROOT / "data/processed_ghcnh/INI0000VOHS_2024_2025_reconstruction_windows.npz"
MODEL_PATH = PROJECT_ROOT / "models/lstm_autoencoder.keras"
SUMMARY_PATH = PROJECT_ROOT / "reports/lstm_training_summary.json"
PIPELINE_SUMMARY_PATH = PROJECT_ROOT / "reports/ghcnh/ghcnh_pipeline_summary.json"
FEATURE_AVAILABILITY_PATH = PROJECT_ROOT / "reports/ghcnh/ghcnh_feature_availability.csv"
EVALUATION_PATH = PROJECT_ROOT / "reports/evaluation_scores.npz"
EVALUATION_DATA_PATH = PROJECT_ROOT / "data/synthetic_data/INI0000VOHS_2024_2025_evaluation.npz"
EVALUATION_REPORT_PATH = PROJECT_ROOT / "reports/model_evaluation.json"
COMPARISON_PATH = PROJECT_ROOT / "reports/model_comparison.csv"
TRAINING_HISTORY_PATH = PROJECT_ROOT / "reports/lstm_training_history.csv"

WEATHER_FEATURES = {
    "Air temperature": ("temperature_c", "°C"),
    "Dew point": ("dew_point_c", "°C"),
    "Relative humidity (mostly derived)": ("relative_humidity_pct", "%"),
    "Altimeter setting (not station pressure)": ("altimeter_hpa", "hPa"),
    "Wind speed": ("wind_speed_ms", "m/s"),
    "Visibility": ("visibility_km", "km"),
    "Wind direction sine component": ("wind_direction_sin", "dimensionless"),
    "Wind direction cosine component": ("wind_direction_cos", "dimensionless"),
}


@st.cache_data(show_spinner=False)
def read_csv_cached(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def read_json_cached(path: str) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_evaluation_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(EVALUATION_PATH, allow_pickle=False) as scores:
        return (
            scores["labels"].astype(np.int32),
            scores["anomaly_types"].astype(str),
            scores["lstm_scores"].astype(np.float64),
            scores["lstm_predictions"].astype(np.int32),
            scores["isolation_predictions"].astype(np.int32),
        )


@st.cache_data(show_spinner=False)
def load_evaluation_metadata() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(EVALUATION_DATA_PATH, allow_pickle=False) as evaluation:
        return (
            evaluation["labels"].astype(np.int32),
            evaluation["anomaly_types"].astype(str),
            evaluation["timestamps"].astype(str),
        )


@st.cache_data(show_spinner=False)
def load_test_windows() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(WINDOWS_PATH, allow_pickle=False) as windows:
        return (
            windows["test_x"].astype(np.float32),
            windows["test_timestamps"].astype(str),
            windows["feature_names"].astype(str),
        )


@st.cache_resource(show_spinner="Loading the trained LSTM...")
def load_model() -> tf.keras.Model:
    return tf.keras.models.load_model(MODEL_PATH)


def load_csv_or_stop(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        st.error(f"{label} is unavailable: {path.name}. Run the documented data pipeline first.")
        st.stop()
    try:
        return read_csv_cached(str(path))
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        st.error(f"Could not read {label}: {exc}")
        st.stop()


def load_json_or_stop(path: Path, label: str) -> dict[str, object]:
    if not path.is_file():
        st.error(f"{label} is unavailable: {path.name}.")
        st.stop()
    try:
        return read_json_cached(str(path))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read {label}: {exc}")
        st.stop()


def load_evaluation_context() -> dict[str, object]:
    required = (
        SUMMARY_PATH,
        EVALUATION_PATH,
        EVALUATION_DATA_PATH,
        EVALUATION_REPORT_PATH,
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required evaluation artifact(s) are missing: {', '.join(missing)}")

    training_summary = read_json_cached(str(SUMMARY_PATH))
    threshold_error = None
    saved_threshold = training_summary.get("threshold")
    if saved_threshold is None:
        threshold_error = "The training summary has no saved anomaly threshold."
    elif training_summary.get("threshold_source") != "normal_validation_reconstruction_errors":
        threshold_error = "The saved threshold is not identified as normal-validation-derived."
    elif training_summary.get("test_used_for_threshold") is not False:
        threshold_error = "The saved threshold may have used test data."
    if threshold_error:
        raise ValueError(f"{threshold_error} Scoring is disabled; test scores cannot replace it.")

    threshold = float(saved_threshold)
    if not np.isfinite(threshold):
        raise ValueError("The saved validation threshold is not finite.")

    labels, anomaly_types, scores, lstm_predictions, isolation_predictions = load_evaluation_arrays()
    evaluation_labels, evaluation_types, timestamps = load_evaluation_metadata()
    report = read_json_cached(str(EVALUATION_REPORT_PATH))
    if not (len(labels) == len(anomaly_types) == len(scores) == len(lstm_predictions) == len(timestamps)):
        raise ValueError("Saved evaluation scores, labels, types, and timestamps are misaligned.")
    if not np.array_equal(labels, evaluation_labels) or not np.array_equal(anomaly_types, evaluation_types):
        raise ValueError("Saved evaluation labels or synthetic types disagree across artifacts.")
    if not np.isfinite(scores).all():
        raise ValueError("Saved LSTM evaluation scores contain non-finite values.")
    if not np.array_equal(lstm_predictions, (scores >= threshold).astype(np.int32)):
        raise ValueError("Saved LSTM predictions do not match the validation-derived threshold.")

    true_negative = int(np.count_nonzero((labels == 0) & (lstm_predictions == 0)))
    false_positive = int(np.count_nonzero((labels == 0) & (lstm_predictions == 1)))
    false_negative = int(np.count_nonzero((labels == 1) & (lstm_predictions == 0)))
    true_positive = int(np.count_nonzero((labels == 1) & (lstm_predictions == 1)))
    actual_confusion = {
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }
    if actual_confusion != report["lstm_autoencoder"]["confusion_matrix"]:
        raise ValueError("Saved LSTM predictions disagree with the evaluation-report confusion matrix.")

    return {
        "threshold": threshold,
        "labels": labels,
        "anomaly_types": anomaly_types,
        "scores": scores,
        "lstm_predictions": lstm_predictions,
        "isolation_predictions": isolation_predictions,
        "timestamps": timestamps,
        "report": report,
        "training_summary": training_summary,
        "confusion": actual_confusion,
    }


def load_windows_or_stop() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not WINDOWS_PATH.is_file():
        st.error(f"The held-out window artifact is missing: {WINDOWS_PATH.name}.")
        st.stop()
    try:
        windows, timestamps, feature_names = load_test_windows()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not read held-out windows: {exc}")
        st.stop()
    return windows, timestamps, feature_names


def load_model_or_stop() -> tf.keras.Model:
    if not MODEL_PATH.is_file():
        st.error(f"The trained LSTM is unavailable: {MODEL_PATH.name}.")
        st.stop()
    try:
        return load_model()
    except (OSError, ValueError) as exc:
        st.error(f"Could not load the trained LSTM: {exc}")
        st.stop()


def evaluation_or_stop() -> dict[str, object]:
    try:
        return load_evaluation_context()
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        st.error(f"Saved evaluation is unavailable or inconsistent: {exc}")
        st.info("The dashboard will not substitute test-derived scores or thresholds.")
        st.stop()


def read_observation_frame(path: Path, label: str) -> pd.DataFrame:
    frame = load_csv_or_stop(path, label).copy()
    if "timestamp" not in frame.columns:
        st.error(f"{label} does not contain a timestamp column.")
        st.stop()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        st.error(f"{label} contains no usable timestamped observations.")
        st.stop()
    return frame


def format_value(value: object, unit: str, decimals: int = 1) -> str:
    if pd.isna(value):
        return "Unavailable"
    return f"{float(value):.{decimals}f} {unit}"


def style_plot(figure: plt.Figure, axis: plt.Axes) -> None:
    figure.patch.set_facecolor("#0e1117")
    axis.set_facecolor("#0e1117")
    axis.tick_params(colors="#e6e6e6")
    axis.xaxis.label.set_color("#e6e6e6")
    axis.yaxis.label.set_color("#e6e6e6")
    axis.title.set_color("#e6e6e6")
    for spine in axis.spines.values():
        spine.set_color("#737780")
    axis.grid(color="#737780", alpha=0.25)


def overview_page() -> None:
    st.header("Overview")
    st.write("WeatherGuard AI learns patterns in historical weather-station observations and highlights unusual windows for review.")
    st.caption("Offline historical-data demonstration. Operational station health and live conditions are not verified.")

    summary = load_json_or_stop(PIPELINE_SUMMARY_PATH, "GHCNh dataset summary")
    observations = read_observation_frame(MODEL_FEATURES_PATH, "Unscaled processed weather observations")
    latest = observations.iloc[-1]
    split_bounds = summary["split_timestamp_bounds_utc"]
    start = split_bounds["train"]["first"]
    end = split_bounds["test"]["last"]
    station_id = summary.get("station_id", "INI0000VOHS")

    top = st.columns(4)
    top[0].metric("Station", str(station_id))
    top[1].metric("Location", "Hyderabad International Airport")
    top[2].metric("Archive period", f"{str(start)[:10]} to {str(end)[:10]}")
    top[3].metric("Latest available observation", latest["timestamp"].strftime("%Y-%m-%d %H:%M UTC"))

    st.info("Historical archive loaded. Current station operation and sensor health cannot be determined from this offline dataset.")
    st.subheader("Latest available observation")
    latest_columns = st.columns(4)
    latest_columns[0].metric("Air temperature", format_value(latest.get("temperature_c"), "°C"))
    latest_columns[1].metric("Relative humidity*", format_value(latest.get("relative_humidity_pct"), "%"))
    latest_columns[2].metric("Altimeter setting", format_value(latest.get("altimeter_hpa"), "hPa"))
    latest_columns[3].metric("Wind speed", format_value(latest.get("wind_speed_ms"), "m/s"))
    st.caption("*Relative humidity is derived from temperature/dew point for most records; it is not an independent sensor measurement. Altimeter setting is not station pressure.")

    frequency = summary["timestamp_frequency"]
    quality = st.columns(4)
    quality[0].metric("Cleaned observations", f"{int(summary['cleaned_rows']):,}")
    quality[1].metric("Predominant interval", f"{frequency['common_interval_minutes']:g} minutes")
    quality[2].metric("Observed gaps", f"{int(frequency['gap_count']):,}")
    quality[3].metric("Estimated missing slots", f"{int(frequency['estimated_missing_slots']):,}")
    st.caption("Missing-slot totals are cadence-based estimates, not confirmed missed station reports. The source data were not interpolated.")

    if FEATURE_AVAILABILITY_PATH.is_file():
        st.subheader("Available weather parameters and data quality")
        availability = load_csv_or_stop(FEATURE_AVAILABILITY_PATH, "Feature availability report")
        columns = ["variable", "unit", "valid_after_qc", "availability_pct"]
        availability = availability.loc[:, [column for column in columns if column in availability.columns]]
        if "availability_pct" in availability:
            availability["availability_pct"] = availability["availability_pct"].round(2)
        st.dataframe(availability, use_container_width=True, hide_index=True)
    else:
        st.warning("The feature-availability report is missing; the station quality summary is incomplete.")


def weather_trends_page() -> None:
    st.header("Weather trends")
    st.caption("These are cleaned observation values in physical units from the unscaled model-feature artifact—not standardized z-scores or forecasts.")
    frame = read_observation_frame(MODEL_FEATURES_PATH, "Unscaled processed weather observations")
    first_date = frame["timestamp"].min().date()
    last_date = frame["timestamp"].max().date()
    selected_dates = st.date_input(
        "Observation date range (UTC)",
        value=(first_date, last_date),
        min_value=first_date,
        max_value=last_date,
    )
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date = end_date = selected_dates

    feature_label = st.selectbox("Weather parameter", list(WEATHER_FEATURES))
    feature_name, unit = WEATHER_FEATURES[feature_label]
    if feature_name not in frame.columns:
        st.error(f"{feature_label} is not available in the processed dataset.")
        return
    start_time = pd.Timestamp(start_date, tz="UTC")
    end_time = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)
    selected = frame.loc[
        (frame["timestamp"] >= start_time) & (frame["timestamp"] < end_time),
        ["timestamp", feature_name],
    ].copy()
    selected[feature_name] = pd.to_numeric(selected[feature_name], errors="coerce")
    selected = selected.dropna(subset=[feature_name])
    if selected.empty:
        st.warning("No valid observations are available for this parameter and date range.")
        return

    selected = selected.sort_values("timestamp")
    st.metric("Available observations in range", f"{len(selected):,}")
    figure, axis = plt.subplots(figsize=(11, 4))
    style_plot(figure, axis)
    axis.plot(selected["timestamp"], selected[feature_name], color="#4c9be8", linewidth=1.1)
    axis.set_title(f"{feature_label} observations")
    axis.set_xlabel("Observation time (UTC)")
    axis.set_ylabel(unit)
    figure.autofmt_xdate()
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)
    st.dataframe(selected.tail(200), use_container_width=True, hide_index=True)
    if feature_name == "relative_humidity_pct":
        st.info("NOAA metadata marks most relative-humidity records as derived from temperature/dew point.")
    elif feature_name == "altimeter_hpa":
        st.info("This pressure-related measurement is altimeter setting, not station pressure or sea-level pressure.")


def validate_window_alignment(
    context: dict[str, object],
    windows: np.ndarray,
    window_timestamps: np.ndarray,
) -> None:
    labels = context["labels"]
    evaluation_timestamps = context["timestamps"]
    count = len(windows)
    if count != int(np.count_nonzero(labels == 0)):
        raise ValueError("Held-out windows do not match the unmodified evaluation-window count.")
    if not np.all(labels[:count] == 0):
        raise ValueError("Unmodified held-out windows are not aligned with the beginning of the evaluation artifact.")
    if not np.array_equal(window_timestamps, evaluation_timestamps[:count]):
        raise ValueError("Held-out timestamps do not align with saved evaluation scores.")


def anomaly_monitoring_page() -> None:
    st.header("Anomaly monitoring")
    st.caption("Historical score review only. A threshold exceedance is a model indication, not a confirmed sensor fault.")
    context = evaluation_or_stop()
    labels = context["labels"]
    timestamps = context["timestamps"]
    scores = context["scores"]
    predictions = context["lstm_predictions"]
    threshold = context["threshold"]
    normal_mask = labels == 0
    normal_times = pd.to_datetime(timestamps[normal_mask], utc=True, errors="coerce")
    if normal_times.isna().any():
        st.error("Unmodified evaluation windows include unusable timestamps; the time chart is disabled.")
        return
    normal_frame = pd.DataFrame({
        "timestamp": normal_times,
        "score": scores[normal_mask],
        "flagged": predictions[normal_mask] == 1,
    }).sort_values("timestamp")
    flagged_count = int(normal_frame["flagged"].sum())
    flag_rate = flagged_count / len(normal_frame) if len(normal_frame) else 0.0
    metrics = st.columns(4)
    metrics[0].metric("Validation threshold", f"{threshold:.6f}")
    metrics[1].metric("Unmodified held-out windows", f"{len(normal_frame):,}")
    metrics[2].metric("Windows above threshold", f"{flagged_count:,}")
    metrics[3].metric("Above-threshold share", f"{flag_rate:.1%}")
    st.warning(
        "The benchmark treats these unmodified held-out windows as negatives, but they are not independently verified fault-free. "
        "The 34.66% above-threshold share is a serious chronological false-alarm warning, not a station-health score."
    )

    figure, axis = plt.subplots(figsize=(11, 4))
    style_plot(figure, axis)
    flagged = normal_frame["flagged"].to_numpy()
    axis.scatter(normal_frame.loc[~flagged, "timestamp"], normal_frame.loc[~flagged, "score"], s=14, color="#4c9be8", label="Below threshold")
    axis.scatter(normal_frame.loc[flagged, "timestamp"], normal_frame.loc[flagged, "score"], s=20, color="#ff6b6b", label="Above threshold")
    axis.axhline(threshold, color="#f0c75e", linestyle="--", linewidth=1.5, label="Validation-derived threshold")
    axis.set_title("LSTM scores on unmodified held-out observations")
    axis.set_xlabel("Window end time (UTC)")
    axis.set_ylabel("Mean squared reconstruction error")
    axis.legend(facecolor="#0e1117", edgecolor="#737780", labelcolor="#e6e6e6")
    figure.autofmt_xdate()
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

    st.subheader("Synthetic benchmark context")
    st.caption("The following counts and metrics use controlled injected anomalies; they are not verified real AWS faults.")
    report = context["report"]
    lstm_metrics = report["lstm_autoencoder"]
    confusion = lstm_metrics["confusion_matrix"]
    metric_columns = st.columns(4)
    metric_columns[0].metric("Total flagged (synthetic benchmark)", f"{confusion['false_positive'] + confusion['true_positive']:,}")
    metric_columns[1].metric("False positives", f"{confusion['false_positive']:,}")
    metric_columns[2].metric("True positives", f"{confusion['true_positive']:,}")
    metric_columns[3].metric("False negatives", f"{confusion['false_negative']:,}")
    st.dataframe(pd.DataFrame(
        [[confusion["true_negative"], confusion["false_positive"]],
         [confusion["false_negative"], confusion["true_positive"]]],
        index=["Actual unmodified", "Actual synthetic anomaly"],
        columns=["Predicted normal", "Predicted flagged"],
    ), use_container_width=True)
    st.write(
        f"Precision {lstm_metrics['precision']:.4f} · Recall {lstm_metrics['recall']:.4f} · "
        f"F1 {lstm_metrics['f1']:.4f} · FPR {lstm_metrics['false_positive_rate']:.4f}"
    )


def render_feature_explanation(
    window: np.ndarray,
    reconstruction: np.ndarray,
    feature_names: np.ndarray,
) -> None:
    feature_errors = per_feature_mse(window, reconstruction)[0]
    if len(feature_errors) != len(feature_names):
        st.error("The model feature names do not match the reconstruction output.")
        return
    error_frame = pd.DataFrame({
        "Model input feature": feature_names,
        "Mean squared reconstruction error": feature_errors,
    }).sort_values("Mean squared reconstruction error", ascending=False)
    top_features = ", ".join(error_frame["Model input feature"].head(3).tolist())
    st.write(f"Largest reconstruction mismatches: **{top_features}**.")
    figure, axis = plt.subplots(figsize=(10, 5))
    style_plot(figure, axis)
    plot_data = error_frame.sort_values("Mean squared reconstruction error")
    axis.barh(
        plot_data["Model input feature"],
        plot_data["Mean squared reconstruction error"],
        color="#4c9be8",
    )
    axis.set_title("Per-feature reconstruction error in model-input space")
    axis.set_xlabel("Mean squared error across the 48 observations")
    axis.set_ylabel("Model input feature")
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)
    st.caption(
        "These residuals show where the reconstruction differs most in model-input space. "
        "Weather inputs are standardized and missingness indicators are binary; residual size is not a physical cause, confidence, or severity."
    )


def alert_details_page() -> None:
    st.header("Alert details and explanations")
    st.caption("Review a flagged unmodified held-out window. The model does not classify root cause.")
    context = evaluation_or_stop()
    windows, window_timestamps, feature_names = load_windows_or_stop()
    try:
        validate_window_alignment(context, windows, window_timestamps)
    except ValueError as exc:
        st.error(str(exc))
        return

    labels = context["labels"]
    predictions = context["lstm_predictions"]
    scores = context["scores"]
    threshold = context["threshold"]
    flagged_indices = np.flatnonzero((labels[:len(windows)] == 0) & (predictions[:len(windows)] == 1))
    if len(flagged_indices) == 0:
        st.info("No unmodified held-out windows are above the saved threshold.")
        return
    selected_index = st.selectbox(
        "Flagged held-out window",
        flagged_indices.tolist(),
        format_func=lambda index: f"{window_timestamps[index]} · score {scores[index]:.4f}",
    )

    st.metric("Saved reconstruction score", f"{scores[selected_index]:.6f}")
    st.metric("Validation-derived threshold", f"{threshold:.6f}")
    st.write(f"Window end time: **{window_timestamps[selected_index]}**")
    st.warning(
        "This is a model indication on an unmodified historical window, not a confirmed sensor fault. "
        "Review the source observation, NOAA quality metadata, nearby records, and available maintenance/calibration records."
    )
    model = load_model_or_stop()
    selected_window = windows[selected_index:selected_index + 1]
    reconstruction = model.predict(selected_window, verbose=0)
    render_feature_explanation(selected_window, reconstruction, feature_names)


def model_performance_page() -> None:
    st.header("Model performance")
    st.caption("All evaluation metrics below are from a controlled synthetic benchmark, not real fault labels.")
    context = evaluation_or_stop()
    report = context["report"]
    training_summary = context["training_summary"]
    if not COMPARISON_PATH.is_file():
        st.error(f"The saved model comparison is unavailable: {COMPARISON_PATH.name}.")
        return
    comparison = load_csv_or_stop(COMPARISON_PATH, "Saved model comparison")
    required_metrics = ["precision", "recall", "f1", "false_positive_rate", "pr_auc", "roc_auc"]
    if not set(["model", *required_metrics]).issubset(comparison.columns):
        st.error("The saved comparison report is missing required metric columns.")
        return

    models = comparison["model"].tolist()
    figure, axis = plt.subplots(figsize=(9, 4))
    style_plot(figure, axis)
    positions = np.arange(len(models))
    bar_width = 0.23
    for offset, (column, label, color) in enumerate((
        ("precision", "Precision", "#4c9be8"),
        ("recall", "Recall", "#53b987"),
        ("f1", "F1-score", "#f0c75e"),
    )):
        axis.bar(positions + (offset - 1) * bar_width, comparison[column], bar_width, label=label, color=color)
    axis.set_xticks(positions, models)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Metric value (0–1)")
    axis.set_title("LSTM Autoencoder and Isolation Forest")
    axis.legend(facecolor="#0e1117", edgecolor="#737780", labelcolor="#e6e6e6")
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

    display_comparison = comparison[["model", *required_metrics]].rename(columns={
        "model": "Model",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "false_positive_rate": "FPR",
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
    })
    st.dataframe(display_comparison.round(4), use_container_width=True, hide_index=True)

    st.subheader("Confusion matrices")
    for model_key, model_name in (("lstm_autoencoder", "LSTM Autoencoder"), ("isolation_forest", "Isolation Forest")):
        matrix = report[model_key]["confusion_matrix"]
        st.markdown(f"**{model_name}**")
        st.dataframe(pd.DataFrame(
            [[matrix["true_negative"], matrix["false_positive"]],
             [matrix["false_negative"], matrix["true_positive"]]],
            index=["Actual unmodified", "Actual synthetic anomaly"],
            columns=["Predicted normal", "Predicted flagged"],
        ), use_container_width=True)

    st.subheader("LSTM results by synthetic anomaly type")
    per_type_rows = []
    for kind, details in report["lstm_per_type"].items():
        metrics = details["metrics"]
        per_type_rows.append({
            "Injected pattern (benchmark label)": kind.replace("_", " ").title(),
            "Samples": details["samples"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1-score": metrics["f1"],
            "Detected": details["lstm_detected"],
        })
    st.dataframe(pd.DataFrame(per_type_rows).round(4), use_container_width=True, hide_index=True)
    st.caption("The injected-pattern name is the benchmark ground truth, not a cause predicted by the LSTM.")

    shift = report["distribution_shift"]["lstm_reconstruction_error"]
    validation = shift["validation_normal"]
    test_normal = shift["chronological_test_normal"]
    st.subheader("Chronological score shift")
    shift_columns = st.columns(3)
    shift_columns[0].metric("Validation normal median", f"{validation['median']:.4f}")
    shift_columns[1].metric("Later test normal median", f"{test_normal['median']:.4f}")
    shift_columns[2].metric("Validation threshold", f"{context['threshold']:.4f}")
    st.write(
        f"Validation normal p95: {validation['p95']:.4f} · "
        f"Later test normal p95: {test_normal['p95']:.4f} · "
        f"Later test normal FPR: {report['lstm_autoencoder']['false_positive_rate']:.2%}"
    )
    st.warning("Do not tune the threshold on these test scores or labels. A separate, reviewed calibration period is needed to study another operating point.")

    with st.expander("Academic model and training details"):
        st.write(
            "Input: 48 observations × 16 model features. Encoder: LSTM(32). "
            "Decoder: RepeatVector(48) → LSTM(32) → TimeDistributed Dense(16). "
            "Loss: MSE. Optimizer: Adam, learning rate 0.001."
        )
        st.write(
            f"Seed {training_summary['seed']} · batch {training_summary['batch_size']} · "
            f"epochs completed {training_summary['epochs_completed']} · "
            f"train windows {training_summary['training_samples']} · "
            f"validation windows {training_summary['validation_samples']}."
        )
        st.write(
            f"Best validation loss {training_summary['best_validation_loss']:.6f}; "
            f"validation-only 95th-percentile threshold {context['threshold']:.6f}."
        )
        st.write("The Isolation Forest baseline uses 200 estimators and flattened 48 × 16 windows.")
        st.write("Training duration is not recorded. No confidence probability, severity, detection delay, or real fault classification is implemented.")

        if TRAINING_HISTORY_PATH.is_file():
            history = load_csv_or_stop(TRAINING_HISTORY_PATH, "LSTM training history")
            figure, axis = plt.subplots(figsize=(9, 3.5))
            style_plot(figure, axis)
            axis.plot(np.arange(1, len(history) + 1), history["loss"], label="Training loss", color="#4c9be8")
            axis.plot(np.arange(1, len(history) + 1), history["val_loss"], label="Validation loss", color="#f0c75e")
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Mean squared error")
            axis.set_title("Saved training history")
            axis.legend(facecolor="#0e1117", edgecolor="#737780", labelcolor="#e6e6e6")
            figure.tight_layout()
            st.pyplot(figure, use_container_width=True)
            plt.close(figure)


def offline_demo_page() -> None:
    st.header("Offline demonstration")
    st.caption("This runs the saved LSTM on selected unmodified held-out observations. It is not a live sensor feed.")
    context = evaluation_or_stop()
    windows, timestamps, feature_names = load_windows_or_stop()
    try:
        validate_window_alignment(context, windows, timestamps)
    except ValueError as exc:
        st.error(str(exc))
        return

    model = load_model_or_stop()
    selected_index = st.slider(
        "Held-out weather window",
        min_value=0,
        max_value=len(windows) - 1,
        value=0,
        help="Selects one historical 48-observation window; no data are generated or modified.",
    )
    selected_window = windows[selected_index:selected_index + 1]
    reconstruction = model.predict(selected_window, verbose=0)
    feature_errors = per_feature_mse(selected_window, reconstruction)
    score = float(np.mean(feature_errors))
    threshold = context["threshold"]
    decision = "Above threshold — review candidate" if score >= threshold else "Below threshold"
    results = st.columns(3)
    results[0].metric("Window end time (UTC)", timestamps[selected_index])
    results[1].metric("Reconstruction score", f"{score:.6f}")
    results[2].metric("Model indication", decision)
    st.caption(f"Saved validation-derived threshold: {threshold:.6f}. A threshold exceedance is not confirmation of a sensor fault.")
    render_feature_explanation(selected_window, reconstruction, feature_names)
    st.info("Synthetic anomaly examples and their injected labels are reported separately under Model performance; they are not mixed into this held-out observation replay.")


def main() -> None:
    st.set_page_config(page_title="WeatherGuard AI | AWS Monitoring", layout="wide")
    st.title("WeatherGuard AI")
    st.caption("Automatic Weather Station anomaly-monitoring prototype · Offline historical data · No live feed")
    section = st.sidebar.radio(
        "Monitoring sections",
        [
            "Overview",
            "Weather trends",
            "Anomaly monitoring",
            "Alert details and explanations",
            "Model performance",
            "Offline demonstration",
        ],
    )
    if section == "Overview":
        overview_page()
    elif section == "Weather trends":
        weather_trends_page()
    elif section == "Anomaly monitoring":
        anomaly_monitoring_page()
    elif section == "Alert details and explanations":
        alert_details_page()
    elif section == "Model performance":
        model_performance_page()
    else:
        offline_demo_page()


if __name__ == "__main__":
    main()
