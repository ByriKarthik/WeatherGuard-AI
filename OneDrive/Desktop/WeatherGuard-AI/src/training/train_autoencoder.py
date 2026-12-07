"""Train and calibrate the WeatherGuard LSTM Autoencoder."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.models.lstm_autoencoder import build_lstm_autoencoder, reconstruction_errors


def set_random_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def train(
    windows_path: Path,
    model_dir: Path,
    reports_dir: Path,
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 64,
    latent_size: int = 32,
    threshold_quantile: float = 95.0,
) -> dict[str, object]:
    set_random_seeds(seed)
    if not windows_path.is_file():
        raise FileNotFoundError(f"Window artifact missing: {windows_path}")

    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = reports_dir / "tensorboard"

    with np.load(windows_path, allow_pickle=False) as windows:
        train_x = windows["train_x"].astype(np.float32)
        validation_x = windows["validation_x"].astype(np.float32)
        feature_names = windows["feature_names"].astype(str)

    model = build_lstm_autoencoder(
        window_size=int(train_x.shape[1]),
        feature_count=int(train_x.shape[2]),
        latent_size=latent_size,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_dir / "lstm_autoencoder.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tensorboard_dir),
            histogram_freq=0,
        ),
    ]
    history = model.fit(
        train_x,
        train_x,
        validation_data=(validation_x, validation_x),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(model_dir / "lstm_autoencoder.keras")
    pd.DataFrame(history.history).to_csv(reports_dir / "lstm_training_history.csv", index=False)

    train_errors = reconstruction_errors(model, train_x)
    validation_errors = reconstruction_errors(model, validation_x)
    threshold = float(np.percentile(validation_errors, threshold_quantile))

    summary = {
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": batch_size,
        "shuffle": False,
        "window_shape": [int(train_x.shape[1]), int(train_x.shape[2])],
        "feature_names": feature_names.tolist(),
        "latent_size": latent_size,
        "loss": "mse",
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "training_samples": int(len(train_x)),
        "validation_samples": int(len(validation_x)),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_validation_loss": float(history.history["val_loss"][-1]),
        "best_validation_loss": float(np.min(history.history["val_loss"])),
        "threshold_quantile": threshold_quantile,
        "threshold": threshold,
        "threshold_source": "normal_validation_reconstruction_errors",
        "test_used_for_threshold": False,
        "train_error_summary": {
            "mean": float(np.mean(train_errors)),
            "median": float(np.median(train_errors)),
            "maximum": float(np.max(train_errors)),
        },
        "validation_error_summary": {
            "mean": float(np.mean(validation_errors)),
            "median": float(np.median(validation_errors)),
            "maximum": float(np.max(validation_errors)),
        },
        "model_path": str(model_dir / "lstm_autoencoder.keras"),
        "tensorboard_log_dir": str(tensorboard_dir),
    }
    (reports_dir / "lstm_training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--windows",
        type=Path,
        default=Path("data/processed_ghcnh/INI0000VOHS_2024_2025_reconstruction_windows.npz"),
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-size", type=int, default=32)
    parser.add_argument("--threshold-quantile", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = train(
        args.windows,
        args.model_dir,
        args.reports_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_size=args.latent_size,
        threshold_quantile=args.threshold_quantile,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()