"""Evaluate a saved model once on the deterministic test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.features import FEATURE_COLUMNS
from src.predict import load_model
from src.preprocessing import split_data_three_way
from src.train import (
    DEFAULT_DATA_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    apply_probability_calibration,
    calculate_metrics,
)


def evaluate_model(
    data: pd.DataFrame,
    artifact: dict[str, Any],
    random_state: int | None = None,
) -> dict[str, Any]:
    """Evaluate the persisted model against its reproducible test split."""
    missing_features = sorted(set(FEATURE_COLUMNS) - set(data.columns))
    if missing_features:
        raise ValueError(f"Dataset is missing required features: {missing_features}")
    training = artifact.get("training", {})
    split_random_state = (
        training.get("random_state", 42) if random_state is None else random_state
    )
    validation_size = training.get("validation_size", 0.2)
    test_size = training.get("test_size", 0.2)
    model_data = data[FEATURE_COLUMNS + ["loan_status"]]
    _, _, X_test, _, _, y_test = split_data_three_way(
        model_data,
        target_column="loan_status",
        validation_size=validation_size,
        test_size=test_size,
        random_state=split_random_state,
    )
    raw_probabilities = artifact["model"].predict_proba(X_test[FEATURE_COLUMNS])[:, 1]
    calibrator = artifact.get("calibrator")
    probabilities = (
        apply_probability_calibration(calibrator, raw_probabilities)
        if calibrator is not None
        else raw_probabilities
    )
    threshold = float(artifact.get("threshold", 0.5))
    metrics = calculate_metrics(y_test, probabilities, threshold)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    return {
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["non_default", "default"],
            "values": matrix.tolist(),
        },
        "test_rows": int(len(y_test)),
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}")
    artifact = load_model(args.model)
    report = evaluate_model(pd.read_csv(args.data), artifact)
    artifact["evaluation"] = report
    artifact["metrics"] = report["metrics"]
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(
        json.dumps(
            {
                "validation_metrics": artifact.get("validation_metrics"),
                "calibration_comparison": artifact.get("calibration_comparison"),
                "validation_curves": artifact.get("validation_curves"),
                "evaluation": report,
                "training": artifact.get("training"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    print(f"Saved final test-set metrics to {args.metrics}")


if __name__ == "__main__":
    main()