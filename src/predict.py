"""Load a trained artifact and return default probabilities for applications."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

from src.features import FEATURE_COLUMNS
from src.train import DEFAULT_MODEL_PATH, apply_probability_calibration


def is_default_prediction(probability: float, threshold: float) -> bool:
    """Return whether a probability meets the artifact's operating threshold."""
    return probability >= threshold


def classify_risk(probability: float, threshold: float) -> str:
    """Map a probability to the app's illustrative risk category."""
    if probability < 0.15:
        return "Low"
    if probability < threshold:
        return "Medium"
    return "High"


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load and minimally validate a model artifact created by ``src.train``."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Train it with `python -m src.train`."
        )
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(f"Invalid model artifact: {path}")
    if artifact.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            "Model feature schema does not match this application's feature schema."
        )
    return artifact


def predict_probabilities(
    data: pd.DataFrame, artifact: Mapping[str, Any]
) -> list[float]:
    """Predict per-application default probabilities for class 1."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    missing_columns = [column for column in FEATURE_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError(f"Input is missing required features: {missing_columns}")
    if "model" not in artifact:
        raise ValueError("Model artifact must contain a 'model'.")

    probabilities = artifact["model"].predict_proba(data[FEATURE_COLUMNS])[:, 1]
    calibrator = artifact.get("calibrator")
    if calibrator is not None:
        probabilities = apply_probability_calibration(calibrator, probabilities)
    return [float(probability) for probability in probabilities]