"""Save factual exploratory summaries and plots for a cleaned GSOD table."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

LOGGER = logging.getLogger(__name__)


def create_eda_outputs(frame: pd.DataFrame, output_dir: Path, features: Sequence[str] | None = None) -> dict[str, Path]:
    """Write dataset/missingness summaries, distributions, time series, correlation."""
    if frame.empty:
        raise ValueError("Cannot explore an empty dataset")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    numeric = list(features) if features else frame.select_dtypes(include="number").columns.tolist()
    numeric = [c for c in numeric if c in frame]
    timestamp = pd.to_datetime(frame["timestamp"], errors="coerce").dropna() if "timestamp" in frame else pd.Series(dtype="datetime64[ns]")
    expected_dates = pd.date_range(timestamp.min().normalize(), timestamp.max().normalize(), freq="D") if not timestamp.empty else pd.DatetimeIndex([])
    observed_dates = pd.DatetimeIndex(timestamp.dt.normalize().unique())
    missing_dates = expected_dates.difference(observed_dates)
    summary = {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "date_min": str(frame["timestamp"].min()) if "timestamp" in frame else None,
        "date_max": str(frame["timestamp"].max()) if "timestamp" in frame else None,
        "expected_daily_observations": int(len(expected_dates)),
        "absent_calendar_dates": int(len(missing_dates)),
        "absent_calendar_date_examples": [str(d.date()) for d in missing_dates[:20]],
        "columns": {str(c): {"dtype": str(frame[c].dtype), "missing_count": int(frame[c].isna().sum()), "missing_fraction": float(frame[c].isna().mean())} for c in frame.columns},
        "numeric_describe": frame[numeric].describe().to_dict() if numeric else {},
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    missing_path = output_dir / "missingness.csv"
    pd.DataFrame({"column": frame.columns, "missing_count": [int(frame[c].isna().sum()) for c in frame], "missing_fraction": [float(frame[c].isna().mean()) for c in frame]}).to_csv(missing_path, index=False)
    outputs = {"summary": summary_path, "missingness": missing_path}
    if numeric:
        ncols = min(3, len(numeric)); nrows = (len(numeric) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 3.5*nrows), squeeze=False)
        for ax, col in zip(axes.flat, numeric):
            frame[col].dropna().hist(ax=ax, bins=30); ax.set_title(col); ax.set_xlabel(col)
        for ax in axes.flat[len(numeric):]: ax.remove()
        fig.tight_layout(); path = output_dir / "feature_distributions.png"; fig.savefig(path, dpi=140); plt.close(fig); outputs["distributions"] = path
        if "timestamp" in frame:
            fig, axes = plt.subplots(min(len(numeric), 4), 1, figsize=(12, 2.8*min(len(numeric), 4)), squeeze=False)
            for ax, col in zip(axes[:, 0], numeric[:4]):
                ax.plot(frame["timestamp"], frame[col], linewidth=0.7); ax.set_ylabel(col)
            fig.tight_layout(); path = output_dir / "time_series.png"; fig.savefig(path, dpi=140); plt.close(fig); outputs["time_series"] = path
        if len(numeric) >= 2:
            fig, ax = plt.subplots(figsize=(max(7, len(numeric)*0.7), max(6, len(numeric)*0.6)))
            sns.heatmap(frame[numeric].corr(), cmap="coolwarm", center=0, ax=ax); fig.tight_layout()
            path = output_dir / "correlation.png"; fig.savefig(path, dpi=140); plt.close(fig); outputs["correlation"] = path
    LOGGER.info("Wrote EDA artifacts to %s", output_dir)
    return outputs
