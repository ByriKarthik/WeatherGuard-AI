"""Create a separate synthetic held-out dataset for WeatherGuard AI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .anomaly_generator import make_window_evaluation_data


def build_evaluation_data(
    windows_path: Path,
    output_path: Path,
    fraction: float = 0.5,
    seed: int = 42,
) -> dict[str, object]:
    if not windows_path.is_file():
        raise FileNotFoundError(f"Window artifact missing: {windows_path}")
    preprocessing_path = windows_path.parent / "INI0000VOHS_2024_2025_preprocessing.json"
    preprocessing = {}
    if preprocessing_path.is_file():
        preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    with np.load(windows_path, allow_pickle=False) as windows:
        test_x = windows["test_x"].copy()
        test_timestamps = windows["test_timestamps"].copy()
        feature_names = windows["feature_names"].copy()

    evaluation_x, labels, anomaly_types = make_window_evaluation_data(
        test_x,
        feature_names.tolist(),
        fraction=fraction,
        seed=seed,
        train_medians=preprocessing.get("train_medians"),
        scaler_mean=preprocessing.get("scaler_mean"),
        scaler_scale=preprocessing.get("scaler_scale"),
    )
    clean_timestamps = test_timestamps.copy()
    synthetic_timestamps = np.asarray(
        [f"SYNTHETIC-{index:05d}" for index in range(len(evaluation_x) - len(clean_timestamps))],
        dtype=str,
    )
    timestamps = np.concatenate([clean_timestamps, synthetic_timestamps])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        x=evaluation_x,
        labels=labels,
        anomaly_types=anomaly_types,
        timestamps=timestamps,
        feature_names=np.asarray(feature_names, dtype=str),
    )

    counts = {}
    for kind in sorted(set(anomaly_types.tolist())):
        counts[kind] = int(np.count_nonzero(anomaly_types == kind))

    summary = {
        "source": str(windows_path),
        "output": str(output_path),
        "seed": seed,
        "synthetic_fraction_of_clean_test_windows": fraction,
        "clean_test_windows": int(len(test_x)),
        "evaluation_windows": int(len(evaluation_x)),
        "normal_windows": int(np.count_nonzero(labels == 0)),
        "anomalous_windows": int(np.count_nonzero(labels == 1)),
        "counts_by_type": counts,
        "test_partition_used_for_calibration": False,
        "training_windows_used": False,
    }
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--windows",
        type=Path,
        default=Path("data/processed_ghcnh/INI0000VOHS_2024_2025_reconstruction_windows.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic_data/INI0000VOHS_2024_2025_evaluation.npz"),
    )
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = build_evaluation_data(args.windows, args.output, args.fraction, args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
