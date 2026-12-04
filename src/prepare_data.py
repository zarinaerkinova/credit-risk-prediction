"""Create leakage-safe preprocessed train and test datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS
from src.preprocessing import build_preprocessing_pipeline, split_data_three_way
from src.train import DEFAULT_DATA_PATH, PROJECT_ROOT

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def _as_dense(transformed: object) -> np.ndarray:
    """Convert sklearn's dense or sparse output into a NumPy array."""
    if hasattr(transformed, "toarray"):
        return transformed.toarray()
    return np.asarray(transformed)


def prepare_datasets(
    data: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    validation_size: float = 0.2,
) -> dict[str, Path]:
    """Split three ways, fit preprocessing on train only, and save prepared splits."""
    missing_features = sorted(set(FEATURE_COLUMNS) - set(data.columns))
    if missing_features:
        raise ValueError(f"Dataset is missing required features: {missing_features}")
    model_data = data[FEATURE_COLUMNS + ["loan_status"]]
    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    ) = split_data_three_way(
        model_data,
        target_column="loan_status",
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
    )
    preprocessor = build_preprocessing_pipeline(X_train)
    train_values = _as_dense(preprocessor.fit_transform(X_train, y_train))
    validation_values = _as_dense(preprocessor.transform(X_validation))
    test_values = _as_dense(preprocessor.transform(X_test))
    feature_names = preprocessor.get_feature_names_out()

    train_data = pd.DataFrame(
        train_values, columns=feature_names, index=X_train.index
    )
    train_data["loan_status"] = y_train
    validation_data = pd.DataFrame(
        validation_values, columns=feature_names, index=X_validation.index
    )
    validation_data["loan_status"] = y_validation
    test_data = pd.DataFrame(
        test_values, columns=feature_names, index=X_test.index
    )
    test_data["loan_status"] = y_test

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_path = destination / "train.csv"
    validation_path = destination / "validation.csv"
    test_path = destination / "test.csv"
    train_data.to_csv(train_path, index=False)
    validation_data.to_csv(validation_path, index=False)
    test_data.to_csv(test_path, index=False)
    return {
        "train": train_path,
        "validation": validation_path,
        "test": test_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}")
    paths = prepare_datasets(
        pd.read_csv(args.data),
        output_dir=args.output_dir,
        validation_size=args.validation_size,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    for split_name, path in paths.items():
        rows = len(pd.read_csv(path))
        print(f"Saved {rows:,} {split_name} rows to {path}")


if __name__ == "__main__":
    main()
