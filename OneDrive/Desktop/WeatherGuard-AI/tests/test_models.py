"""Small tests for model construction and held-out metric utilities."""
import numpy as np

from src.models.isolation_forest import build_isolation_forest, flatten_windows
from src.models.lstm_autoencoder import build_lstm_autoencoder
from src.training.evaluate import metric_summary


def test_lstm_output_shape_is_input_shape():
    model = build_lstm_autoencoder(window_size=48, feature_count=16, latent_size=8)
    sample = np.zeros((2, 48, 16), dtype=np.float32)
    output = model.predict(sample, verbose=0)
    assert output.shape == sample.shape


def test_isolation_forest_accepts_flattened_windows():
    windows = np.zeros((10, 48, 16), dtype=np.float32)
    flat = flatten_windows(windows)
    assert flat.shape == (10, 768)
    model = build_isolation_forest(random_state=42)
    model.fit(flat)
    assert model.decision_function(flat).shape == (10,)


def test_metric_summary_calculates_confusion_and_rates():
    labels = np.asarray([0, 0, 1, 1])
    predictions = np.asarray([0, 1, 0, 1])
    scores = np.asarray([0.1, 0.8, 0.2, 0.9])
    metrics = metric_summary(labels, predictions, scores)
    assert metrics["confusion_matrix"]["true_negative"] == 1
    assert metrics["confusion_matrix"]["false_positive"] == 1
    assert metrics["confusion_matrix"]["false_negative"] == 1
    assert metrics["confusion_matrix"]["true_positive"] == 1
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_dashboard_requires_saved_validation_threshold():
    from pathlib import Path
    dashboard = Path("dashboard/app.py").read_text(encoding="utf-8")
    assert "threshold_error" in dashboard
    assert "float(np.percentile(scores, 95.0))" not in dashboard
    assert "normal_validation_reconstruction_errors" in dashboard
