"""Load the trained model and convert sensor readings into risk estimates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_generator import FEATURE_COLUMNS
from train_model import MODEL_PATH, train_and_save_model

RECOMMENDATIONS = {
    "Normal": "Continue regular monitoring and follow the planned maintenance schedule.",
    "Warning": "Schedule a maintenance inspection soon and review the recent sensor trend.",
    "Critical": (
        "Stop the machine safely and inspect it according to the manufacturer's procedures."
    ),
}


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the model, training it once if the model file does not exist."""
    if not model_path.exists():
        train_and_save_model(model_path)
    try:
        bundle = joblib.load(model_path)
    except (OSError, EOFError, ValueError, AttributeError) as error:
        raise RuntimeError(
            f"Could not load the model at {model_path}. Run train_model.py again."
        ) from error

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise RuntimeError(
            f"The model file at {model_path} has an unexpected format. Retrain it."
        )
    return bundle["model"]


def predict_machine(reading: dict[str, float], model: Any) -> dict[str, object]:
    """Predict status and estimated model risk from one set of sensor readings."""
    missing = [column for column in FEATURE_COLUMNS if column not in reading]
    if missing:
        raise ValueError(f"Missing sensor value(s): {', '.join(missing)}.")

    values = {column: float(reading[column]) for column in FEATURE_COLUMNS}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Sensor readings must be finite numbers.")

    frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    status = str(model.predict(frame)[0])
    probabilities = model.predict_proba(frame)[0]
    probability_by_status = dict(zip(model.classes_, probabilities))
    risk_percent = float(
        (probability_by_status.get("Warning", 0.0)
         + probability_by_status.get("Critical", 0.0))
        * 100
    )
    confidence_percent = float(max(probabilities) * 100)
    return {
        "status": status,
        "risk_percent": risk_percent,
        "confidence_percent": confidence_percent,
        "recommendation": RECOMMENDATIONS.get(
            status, "Review the readings and follow the manufacturer's procedures."
        ),
    }
