"""Configuration defaults for the CPU-friendly Phase 1 data pipeline."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """Acquisition and output settings; override with CLI flags."""
    station_id: str = "43128099999"  # Hyderabad airport candidate; verify source station metadata.
    start_year: int = 2015
    end_year: int = 2024
    raw_dir: Path = Path("data/raw_gsod")
    processed_dir: Path = Path("data/processed_data")
    reports_dir: Path = Path("reports/eda")


@dataclass(frozen=True)
class GHCNhPipelineConfig:
    """Input/output locations for the distinct GHCNh station-year pipeline."""
    station_id: str = "INI0000VOHS"
    years: tuple[int, ...] = (2024, 2025)
    raw_dir: Path = Path("data/raw_ghcnh")
    processed_dir: Path = Path("data/processed_ghcnh")
    reports_dir: Path = Path("reports/ghcnh")
    minimum_train_feature_availability: float = 0.80
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    window_size: int = 48
