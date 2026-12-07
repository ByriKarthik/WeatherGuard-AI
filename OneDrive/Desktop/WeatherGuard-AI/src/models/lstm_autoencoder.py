"""LSTM Autoencoder for multivariate weather sequences."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


def build_lstm_autoencoder(
    window_size: int,
    feature_count: int,
    latent_size: int = 32,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a simple sequence-to-sequence reconstruction model."""
    inputs = tf.keras.Input(shape=(window_size, feature_count), name="weather_sequence")
    encoded = tf.keras.layers.LSTM(latent_size, return_sequences=False, name="encoder")(inputs)
    repeated = tf.keras.layers.RepeatVector(window_size, name="latent_repeat")(encoded)
    decoded = tf.keras.layers.LSTM(
        latent_size,
        return_sequences=True,
        name="decoder",
    )(repeated)
    outputs = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(feature_count),
        name="reconstruction",
    )(decoded)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="weather_lstm_autoencoder")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return model


def reconstruction_errors(model: tf.keras.Model, windows: np.ndarray) -> np.ndarray:
    """Return one mean feature/time reconstruction error per window."""
    reconstructed = model.predict(windows, verbose=0)
    squared_error = np.square(windows - reconstructed)
    return np.mean(squared_error, axis=(1, 2))