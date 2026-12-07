"""Focused tests for dashboard explanations and saved evaluation artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard.explainability import per_feature_mse


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_per_feature_mse_averages_to_window_reconstruction_error():
    inputs = np.asarray(
        [
            [[1.0, 0.0], [3.0, 2.0]],
            [[2.0, 1.0], [4.0, 3.0]],
        ],
        dtype=np.float32,
    )
    reconstructions = np.zeros_like(inputs)

    feature_errors = per_feature_mse(inputs, reconstructions)

    np.testing.assert_allclose(feature_errors, np.mean(np.square(inputs), axis=1))
    np.testing.assert_allclose(
        np.mean(feature_errors, axis=1),
        np.mean(np.square(inputs - reconstructions), axis=(1, 2)),
    )


def test_per_feature_mse_rejects_mismatched_and_nonfinite_inputs():
    with pytest.raises(ValueError, match="same"):
        per_feature_mse(np.zeros((1, 2, 3)), np.zeros((1, 2, 2)))
    with pytest.raises(ValueError, match="finite"):
        per_feature_mse(np.full((1, 2, 3), np.nan), np.zeros((1, 2, 3)))


def test_saved_lstm_predictions_use_validation_threshold_and_match_report():
    summary = json.loads(
        (PROJECT_ROOT / "reports/lstm_training_summary.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (PROJECT_ROOT / "reports/model_evaluation.json").read_text(encoding="utf-8")
    )
    with np.load(PROJECT_ROOT / "reports/evaluation_scores.npz", allow_pickle=False) as scores:
        labels = scores["labels"].astype(np.int32)
        values = scores["lstm_scores"]
        predictions = scores["lstm_predictions"].astype(np.int32)

    assert summary["threshold_source"] == "normal_validation_reconstruction_errors"
    assert summary["test_used_for_threshold"] is False
    assert np.array_equal(predictions, (values >= summary["threshold"]).astype(np.int32))

    actual = {
        "true_negative": int(np.count_nonzero((labels == 0) & (predictions == 0))),
        "false_positive": int(np.count_nonzero((labels == 0) & (predictions == 1))),
        "false_negative": int(np.count_nonzero((labels == 1) & (predictions == 0))),
        "true_positive": int(np.count_nonzero((labels == 1) & (predictions == 1))),
    }
    assert actual == report["lstm_autoencoder"]["confusion_matrix"]

    comparison = pd.read_csv(PROJECT_ROOT / "reports/model_comparison.csv")
    lstm_row = comparison.loc[comparison["model"] == "LSTM Autoencoder"].iloc[0]
    for metric in ("precision", "recall", "f1", "false_positive_rate", "pr_auc", "roc_auc"):
        assert lstm_row[metric] == pytest.approx(report["lstm_autoencoder"][metric])
