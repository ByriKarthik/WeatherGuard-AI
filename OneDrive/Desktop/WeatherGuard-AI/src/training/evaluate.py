"""Evaluate the LSTM Autoencoder and Isolation Forest on held-out windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.isolation_forest import build_isolation_forest, flatten_windows, isolation_scores
from src.models.lstm_autoencoder import reconstruction_errors


def metric_summary(labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result: dict[str, object] = {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "pr_auc": float(average_precision_score(labels, scores)),
    }
    result["roc_auc"] = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else None
    return result


def evaluate(
    windows_path: Path,
    evaluation_path: Path,
    lstm_path: Path,
    lstm_summary_path: Path,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, object]:
    for required in (evaluation_path, lstm_path, lstm_summary_path, windows_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required artifact missing: {required}")

    lstm_summary = json.loads(lstm_summary_path.read_text(encoding="utf-8"))
    with np.load(windows_path, allow_pickle=False) as windows:
        train_x = windows["train_x"].astype(np.float32)
        validation_x = windows["validation_x"].astype(np.float32)
    with np.load(evaluation_path, allow_pickle=False) as evaluation:
        evaluation_x = evaluation["x"].astype(np.float32)
        labels = evaluation["labels"].astype(np.int32)
        anomaly_types = evaluation["anomaly_types"].astype(str)

    lstm = tf.keras.models.load_model(lstm_path)
    lstm_scores = reconstruction_errors(lstm, evaluation_x)
    lstm_threshold = float(lstm_summary["threshold"])
    lstm_predictions = (lstm_scores >= lstm_threshold).astype(np.int32)

    isolation_forest = build_isolation_forest(random_state=seed)
    isolation_forest.fit(flatten_windows(train_x))
    isolation_validation_scores = isolation_scores(isolation_forest, validation_x)
    isolation_threshold = float(np.percentile(isolation_validation_scores, 95.0))
    isolation_scores_test = isolation_scores(isolation_forest, evaluation_x)
    isolation_predictions = (isolation_scores_test >= isolation_threshold).astype(np.int32)

    lstm_metrics = metric_summary(labels, lstm_predictions, lstm_scores)
    isolation_metrics = metric_summary(labels, isolation_predictions, isolation_scores_test)

    lstm_per_type = {}
    isolation_per_type = {}
    for kind in sorted(set(anomaly_types.tolist()) - {"normal"}):
        positions = anomaly_types == kind
        comparison_positions = (labels == 0) | positions
        lstm_per_type[kind] = {
            "samples": int(positions.sum()),
            "lstm_detected": int(np.count_nonzero(lstm_predictions[positions] == 1)),
            "metrics": metric_summary(
                labels[comparison_positions],
                lstm_predictions[comparison_positions],
                lstm_scores[comparison_positions],
            ),
            "counting_method": "For this type, normal windows are negatives and only this anomaly type is used as positive. False positives are normal windows predicted anomalous.",
        }
        isolation_per_type[kind] = {
            "samples": int(positions.sum()),
            "isolation_forest_detected": int(np.count_nonzero(isolation_predictions[positions] == 1)),
            "metrics": metric_summary(
                labels[comparison_positions],
                isolation_predictions[comparison_positions],
                isolation_scores_test[comparison_positions],
            ),
            "counting_method": "For this type, normal windows are negatives and only this anomaly type is used as positive. False positives are normal windows predicted anomalous.",
        }

    lstm_validation_scores = reconstruction_errors(lstm, validation_x)
    normal_test_positions = labels == 0
    normal_test_lstm_scores = lstm_scores[normal_test_positions]
    distribution_shift = {
        "lstm_reconstruction_error": {
            "validation_normal": {
                "mean": float(np.mean(lstm_validation_scores)),
                "median": float(np.median(lstm_validation_scores)),
                "p95": float(np.percentile(lstm_validation_scores, 95.0)),
                "threshold_selected": lstm_threshold,
                "samples": int(len(lstm_validation_scores)),
            },
            "chronological_test_normal": {
                "mean": float(np.mean(normal_test_lstm_scores)),
                "median": float(np.median(normal_test_lstm_scores)),
                "p95": float(np.percentile(normal_test_lstm_scores, 95.0)),
                "samples": int(len(normal_test_lstm_scores)),
            },
            "test_labels_or_scores_not_used_for_threshold": True,
        }
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = [
        {"model": "LSTM Autoencoder", **lstm_metrics},
        {"model": "Isolation Forest", **isolation_metrics},
    ]
    comparison_path = output_dir / "model_comparison.csv"
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)

    score_path = output_dir / "evaluation_scores.npz"
    np.savez_compressed(
        score_path,
        labels=labels,
        anomaly_types=anomaly_types,
        lstm_scores=lstm_scores,
        lstm_predictions=lstm_predictions,
        isolation_scores=isolation_scores_test,
        isolation_predictions=isolation_predictions,
    )

    summary = {
        "evaluation_data": str(evaluation_path),
        "held_out_windows": int(len(evaluation_x)),
        "normal_windows": int(np.count_nonzero(labels == 0)),
        "synthetic_anomalous_windows": int(np.count_nonzero(labels == 1)),
        "seed": seed,
        "window_shape": [int(evaluation_x.shape[1]), int(evaluation_x.shape[2])],
        "threshold_calibration": {
            "lstm": {
                "source": "normal validation reconstruction errors",
                "quantile": lstm_summary["threshold_quantile"],
                "threshold": lstm_threshold,
                "test_used": False,
            },
            "isolation_forest": {
                "source": "normal validation anomaly scores",
                "quantile": 95.0,
                "threshold": isolation_threshold,
                "test_used": False,
            },
        },
        "lstm_autoencoder": lstm_metrics,
        "isolation_forest": isolation_metrics,
        "lstm_per_type": lstm_per_type,
        "isolation_forest_per_type": isolation_per_type,
        "distribution_shift": distribution_shift,
        "synthetic_labels_note": "Synthetic benchmark labels, not verified real AWS faults",
        "detection_delay_implemented": False,
        "comparison_report": str(comparison_path),
        "score_artifact": str(score_path),
    }
    (output_dir / "model_evaluation.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=Path("data/processed_ghcnh/INI0000VOHS_2024_2025_reconstruction_windows.npz"))
    parser.add_argument("--evaluation", type=Path, default=Path("data/synthetic_data/INI0000VOHS_2024_2025_evaluation.npz"))
    parser.add_argument("--lstm", type=Path, default=Path("models/lstm_autoencoder.keras"))
    parser.add_argument("--lstm-summary", type=Path, default=Path("reports/lstm_training_summary.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = evaluate(
        args.windows,
        args.evaluation,
        args.lstm,
        args.lstm_summary,
        args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()