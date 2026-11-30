"""Generate clearly labeled synthetic sensor data for demonstrations only."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["temperature", "vibration", "pressure", "runtime"]
STATUS_LABELS = ["Normal", "Warning", "Critical"]


def _label_readings(data: pd.DataFrame) -> np.ndarray:
    """Apply transparent demonstration rules to create training labels."""
    temperature = data["temperature"].to_numpy()
    vibration = data["vibration"].to_numpy()
    pressure = data["pressure"].to_numpy()
    runtime = data["runtime"].to_numpy()

    critical = (
        (temperature >= 100)
        | (vibration >= 13)
        | (pressure >= 17)
        | ((runtime >= 16000) & (temperature >= 78))
    )
    warning = (
        (temperature >= 78)
        | (vibration >= 6)
        | (pressure >= 14)
        | (runtime >= 11000)
    )
    labels = np.full(len(data), "Normal", dtype=object)
    labels[warning] = "Warning"
    labels[critical] = "Critical"
    return labels


def generate_training_data(
    sample_count: int = 5000, random_state: Optional[int] = 42
) -> pd.DataFrame:
    """Create synthetic readings and rule-derived labels; not real sensor data."""
    if sample_count < 30:
        raise ValueError("sample_count must be at least 30.")

    rng = np.random.default_rng(random_state)
    data = pd.DataFrame(
        {
            "temperature": rng.uniform(35, 125, sample_count),
            "vibration": rng.uniform(0.2, 18, sample_count),
            "pressure": rng.uniform(8, 19, sample_count),
            "runtime": rng.uniform(0, 20000, sample_count),
        }
    )
    data["status"] = _label_readings(data)
    return data


def generate_sample_readings(
    sample_count: int = 12, random_state: Optional[int] = None
) -> pd.DataFrame:
    """Generate a mixed synthetic fleet for the dashboard demonstration."""
    if sample_count < 1:
        raise ValueError("sample_count must be at least 1.")

    rng = np.random.default_rng(random_state)
    readings = []
    for index in range(sample_count):
        group = index % 10
        if group < 7:
            row = {
                "temperature": rng.uniform(48, 76),
                "vibration": rng.uniform(0.5, 5.2),
                "pressure": rng.uniform(9, 13.5),
                "runtime": rng.uniform(500, 10500),
            }
        elif group < 9:
            row = {
                "temperature": rng.uniform(78, 98),
                "vibration": rng.uniform(5.5, 12.5),
                "pressure": rng.uniform(13.5, 16.5),
                "runtime": rng.uniform(8000, 15500),
            }
        else:
            row = {
                "temperature": rng.uniform(100, 120),
                "vibration": rng.uniform(13, 17),
                "pressure": rng.uniform(17, 19),
                "runtime": rng.uniform(12000, 19500),
            }
        readings.append(row)

    data = pd.DataFrame(readings, columns=FEATURE_COLUMNS)
    data.insert(0, "machine_id", [f"M-{index + 1:03d}" for index in range(sample_count)])
    return data


def generate_sensor_history(
    reading: dict[str, float], periods: int = 24, random_state: Optional[int] = None
) -> pd.DataFrame:
    """Create a small synthetic trend around one reading for chart display."""
    if periods < 2:
        raise ValueError("periods must be at least 2.")
    rng = np.random.default_rng(random_state)
    rows = {}
    for column, spread in (
        ("temperature", 5.0),
        ("vibration", 1.0),
        ("pressure", 0.8),
    ):
        center = float(reading[column])
        rows[column] = np.clip(
            center + rng.normal(0, spread, periods), 0, None
        )
    rows["time"] = pd.date_range(end=pd.Timestamp.now(), periods=periods, freq="h")
    return pd.DataFrame(rows)
