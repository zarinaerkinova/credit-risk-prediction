"""Train, calibrate, and persist a credit default prediction pipeline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import FEATURE_COLUMNS
from src.preprocessing import build_preprocessing_pipeline, split_data_three_way

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "credit_risk_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "training_metrics.json"

XGBOOST_PARAM_DISTRIBUTIONS = {
    "classifier__n_estimators": [100, 200, 300, 400],
    "classifier__max_depth": [2, 3, 4, 5, 6],
    "classifier__learning_rate": [0.02, 0.04, 0.06, 0.1, 0.15],
    "classifier__subsample": [0.7, 0.85, 1.0],
    "classifier__colsample_bytree": [0.7, 0.85, 1.0],
    "classifier__min_child_weight": [1, 3, 5, 7],
    "classifier__reg_lambda": [1, 5, 10],
}


def _logistic_regression(random_state: int) -> BaseEstimator:
    return LogisticRegression(max_iter=1000, random_state=random_state)


def _xgboost(random_state: int) -> BaseEstimator:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=1,
        random_state=random_state,
    )


CLASSIFIERS: dict[str, Callable[[int], BaseEstimator]] = {
    "logistic_regression": _logistic_regression,
    "xgboost": _xgboost,
}

CalibrationModel = LogisticRegression | IsotonicRegression


def calculate_metrics(
    y_true: pd.Series, probabilities: Any, threshold: float = 0.5
) -> dict[str, float]:
    """Return classification and probability metrics for default class 1."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def _log_odds(probabilities: Any) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_probability_calibrator(
    y_calibration: pd.Series, probabilities: Any, method: str
) -> CalibrationModel | None:
    """Fit a probability calibrator, or return None for raw probabilities."""
    if method == "raw":
        return None
    if method == "platt":
        calibrator = LogisticRegression(max_iter=1000)
        calibrator.fit(_log_odds(probabilities), y_calibration)
        return calibrator
    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(probabilities, y_calibration)
        return calibrator
    raise ValueError(f"Unsupported calibration method: {method}")


def apply_probability_calibration(
    calibrator: CalibrationModel | None, probabilities: Any
) -> np.ndarray:
    """Apply the selected calibrator, leaving raw probabilities unchanged if absent."""
    raw_probabilities = np.asarray(probabilities, dtype=float)
    if calibrator is None:
        return raw_probabilities
    if isinstance(calibrator, LogisticRegression):
        return calibrator.predict_proba(_log_odds(raw_probabilities))[:, 1]
    return np.asarray(calibrator.predict(raw_probabilities), dtype=float)


def cross_validated_calibration_predictions(
    y_validation: pd.Series,
    raw_probabilities: Any,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Create out-of-fold validation probabilities for raw, Platt, and isotonic."""
    y_values = np.asarray(y_validation, dtype=int)
    raw_values = np.asarray(raw_probabilities, dtype=float)
    if cv_folds < 2:
        raise ValueError("calibration_cv_folds must be at least 2.")
    if len(y_values) != len(raw_values):
        raise ValueError("Validation labels and probabilities must have equal length.")

    predictions = {
        "raw": raw_values.copy(),
        "platt_sigmoid": np.full_like(raw_values, np.nan),
        "isotonic": np.full_like(raw_values, np.nan),
    }
    splitter = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=random_state
    )
    for calibration_indices, held_out_indices in splitter.split(raw_values, y_values):
        y_calibration = pd.Series(y_values[calibration_indices])
        platt = fit_probability_calibrator(
            y_calibration, raw_values[calibration_indices], method="platt"
        )
        isotonic = fit_probability_calibrator(
            y_calibration, raw_values[calibration_indices], method="isotonic"
        )
        if not isinstance(platt, LogisticRegression):
            raise TypeError("Platt calibration did not produce a LogisticRegression.")
        if not isinstance(isotonic, IsotonicRegression):
            raise TypeError("Isotonic calibration did not produce an IsotonicRegression.")

        predictions["platt_sigmoid"][held_out_indices] = (
            apply_probability_calibration(platt, raw_values[held_out_indices])
        )
        predictions["isotonic"][held_out_indices] = apply_probability_calibration(
            isotonic, raw_values[held_out_indices]
        )
    return predictions


def reliability_table(
    y_true: pd.Series, probabilities: Any, bins: int = 10
) -> list[dict[str, Any]]:
    """Summarize predicted and observed default rates in fixed-width bins."""
    probability_values = np.asarray(probabilities, dtype=float)
    target_values = np.asarray(y_true, dtype=int)
    bin_edges = np.linspace(0, 1, bins + 1)
    bin_indices = np.minimum(
        np.searchsorted(bin_edges[1:-1], probability_values, side="right"),
        bins - 1,
    )
    table: list[dict[str, Any]] = []
    for bin_index in range(bins):
        in_bin = bin_indices == bin_index
        count = int(in_bin.sum())
        table.append(
            {
                "bin": f"{bin_edges[bin_index]:.1f}-{bin_edges[bin_index + 1]:.1f}",
                "count": count,
                "mean_predicted_probability": (
                    float(probability_values[in_bin].mean()) if count else None
                ),
                "observed_default_rate": (
                    float(target_values[in_bin].mean()) if count else None
                ),
            }
        )
    return table


def compare_calibration_methods(
    y_validation: pd.Series,
    raw_probabilities: Any,
    cv_folds: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compare calibration by out-of-fold validation Brier score and reliability."""
    predictions = cross_validated_calibration_predictions(
        y_validation,
        raw_probabilities,
        cv_folds=cv_folds,
        random_state=random_state,
    )
    brier_scores = {
        method: float(brier_score_loss(y_validation, values))
        for method, values in predictions.items()
    }
    comparison = {
        "selection_metric": "brier_score",
        "cv_folds": cv_folds,
        "brier_scores": brier_scores,
        "reliability_tables": {
            method: reliability_table(y_validation, values)
            for method, values in predictions.items()
        },
        "selected_method": min(brier_scores, key=brier_scores.get),
    }
    return predictions, comparison


def select_f1_threshold(y_validation: pd.Series, probabilities: Any) -> float:
    """Choose the threshold with highest F1 on cross-validated probabilities."""
    precision, recall, thresholds = precision_recall_curve(
        y_validation, probabilities
    )
    if len(thresholds) == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    return float(thresholds[int(np.argmax(f1_scores))])


def build_validation_curve_data(
    y_validation: pd.Series, probabilities: Any
) -> dict[str, Any]:
    """Return ROC and precision-recall points for cross-validated validation scores."""
    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_validation, probabilities
    )
    precision, recall, _ = precision_recall_curve(
        y_validation, probabilities
    )
    return {
        "roc": {
            "false_positive_rate": false_positive_rate.tolist(),
            "true_positive_rate": true_positive_rate.tolist(),
        },
        "precision_recall": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
        },
        "positive_rate": float(y_validation.mean()),
    }


def train_model(
    data: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    random_state: int = 42,
    algorithm: str = "logistic_regression",
    validation_size: float = 0.2,
    test_size: float = 0.2,
    search_iterations: int = 12,
    cv_folds: int = 3,
    calibration_cv_folds: int = 5,
) -> dict[str, Any]:
    """Fit on train, calibrate/select threshold on validation, and save artifacts."""
    missing_features = sorted(set(FEATURE_COLUMNS) - set(data.columns))
    if missing_features:
        raise ValueError(f"Dataset is missing required features: {missing_features}")
    if algorithm not in CLASSIFIERS:
        raise ValueError(
            f"Unsupported algorithm '{algorithm}'. Choose from {sorted(CLASSIFIERS)}."
        )
    if algorithm == "xgboost" and search_iterations < 1:
        raise ValueError("search_iterations must be at least 1 for XGBoost.")
    if algorithm == "xgboost" and cv_folds < 2:
        raise ValueError("cv_folds must be at least 2 for XGBoost.")

    model_data = data[FEATURE_COLUMNS + ["loan_status"]]
    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        _,
    ) = split_data_three_way(
        model_data,
        target_column="loan_status",
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
    )
    X_train = X_train[FEATURE_COLUMNS]
    X_validation = X_validation[FEATURE_COLUMNS]
    pipeline = Pipeline(
        [
            ("preprocessing", build_preprocessing_pipeline(X_train)),
            ("classifier", CLASSIFIERS[algorithm](random_state)),
        ]
    )

    search_results: dict[str, Any] = {}
    if algorithm == "xgboost":
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=XGBOOST_PARAM_DISTRIBUTIONS,
            n_iter=search_iterations,
            scoring="average_precision",
            cv=StratifiedKFold(
                n_splits=cv_folds, shuffle=True, random_state=random_state
            ),
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        search_results = {
            "scoring": "average_precision",
            "cv_folds": cv_folds,
            "iterations": search_iterations,
            "best_cv_average_precision": float(search.best_score_),
            "best_parameters": search.best_params_,
        }
    else:
        pipeline.fit(X_train, y_train)

    validation_raw_probabilities = pipeline.predict_proba(X_validation)[:, 1]
    calibration_predictions, calibration_comparison = compare_calibration_methods(
        y_validation,
        validation_raw_probabilities,
        cv_folds=calibration_cv_folds,
        random_state=random_state,
    )
    selected_method = calibration_comparison["selected_method"]
    method_for_fit = {
        "raw": "raw",
        "platt_sigmoid": "platt",
        "isotonic": "isotonic",
    }[selected_method]
    calibrator = fit_probability_calibrator(
        y_validation, validation_raw_probabilities, method=method_for_fit
    )
    validation_probabilities = calibration_predictions[selected_method]
    threshold = select_f1_threshold(y_validation, validation_probabilities)
    validation_metrics = calculate_metrics(
        y_validation, validation_probabilities, threshold
    )
    validation_curves = build_validation_curve_data(
        y_validation, validation_probabilities
    )

    training: dict[str, Any] = {
        "algorithm": algorithm,
        "random_state": random_state,
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_validation)),
        "test_rows": int(len(X_test)),
        "validation_size": validation_size,
        "test_size": test_size,
        "positive_class": 1,
        "calibration": selected_method,
        "calibration_cv_folds": calibration_cv_folds,
        "threshold_selection": (
            "F1 maximized using out-of-fold validation probabilities"
        ),
    }
    if search_results:
        training["hyperparameter_search"] = search_results

    artifact: dict[str, Any] = {
        "model": pipeline,
        "calibrator": calibrator,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": threshold,
        "calibration_comparison": calibration_comparison,
        "validation_curves": validation_curves,
        "metrics": validation_metrics,
        "validation_metrics": validation_metrics,
        "training": training,
    }

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_file)

    metrics_file = Path(metrics_path)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(
        json.dumps(
            {
                "validation_metrics": validation_metrics,
                "calibration_comparison": calibration_comparison,
                "validation_curves": validation_curves,
                "threshold": threshold,
                "training": training,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--algorithm", choices=sorted(CLASSIFIERS), default="logistic_regression"
    )
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--search-iterations", type=int, default=12)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--calibration-cv-folds", type=int, default=5)
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}")
    artifact = train_model(
        pd.read_csv(args.data),
        model_path=args.model,
        metrics_path=args.metrics,
        random_state=args.random_state,
        algorithm=args.algorithm,
        validation_size=args.validation_size,
        test_size=args.test_size,
        search_iterations=args.search_iterations,
        cv_folds=args.cv_folds,
        calibration_cv_folds=args.calibration_cv_folds,
    )
    print(f"Saved model: {args.model}")
    print(f"Saved validation metrics: {args.metrics}")
    print(json.dumps(artifact["validation_metrics"], indent=2))
    print("Run `python -m src.evaluate` once for final test-set evaluation.")


if __name__ == "__main__":
    main()
