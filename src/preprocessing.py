"""Data validation, splitting, and reusable preprocessing for credit-risk data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split


def _invalid_value_masks(data: pd.DataFrame) -> dict[str, pd.Series]:
    """Return domain-rule masks for invalid feature values present in data."""
    masks: dict[str, pd.Series] = {}

    if "person_age" in data:
        masks["person_age"] = (data["person_age"] < 18) | (data["person_age"] > 100)
    if "person_income" in data:
        masks["person_income"] = data["person_income"] <= 0
    if "person_emp_length" in data:
        invalid = data["person_emp_length"] < 0
        if "person_age" in data:
            invalid |= data["person_emp_length"] > data["person_age"]
        masks["person_emp_length"] = invalid
    if "loan_amnt" in data:
        masks["loan_amnt"] = data["loan_amnt"] <= 0
    if "loan_int_rate" in data:
        masks["loan_int_rate"] = data["loan_int_rate"] <= 0
    if "loan_percent_income" in data:
        masks["loan_percent_income"] = data["loan_percent_income"] < 0
    if "cb_person_cred_hist_length" in data:
        invalid = data["cb_person_cred_hist_length"] < 0
        if "person_age" in data:
            invalid |= data["cb_person_cred_hist_length"] > data["person_age"]
        masks["cb_person_cred_hist_length"] = invalid

    return masks


def quality_checks(
    data: pd.DataFrame, target_column: str = "loan_status"
) -> dict[str, Any]:
    """Summarize missing, duplicate, domain-invalid, and target values."""
    invalid_counts = {
        column: int(mask.sum())
        for column, mask in _invalid_value_masks(data).items()
    }
    report: dict[str, Any] = {
        "rows": len(data),
        "columns": len(data.columns),
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_values": data.isna().sum().to_dict(),
        "invalid_values": invalid_counts,
    }

    if target_column in data:
        target = data[target_column]
        report["target_missing"] = int(target.isna().sum())
        report["target_invalid"] = int((~target.isin([0, 1]) & target.notna()).sum())
        report["target_distribution"] = target.value_counts(dropna=False).to_dict()

    return report


def split_data(
    data: pd.DataFrame,
    target_column: str = "loan_status",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Remove exact duplicates and return a reproducible stratified split."""
    if target_column not in data:
        raise ValueError(f"Target column '{target_column}' was not found.")

    deduplicated = data.drop_duplicates()
    if deduplicated[target_column].isna().any():
        raise ValueError("Target values cannot be missing.")
    if not deduplicated[target_column].isin([0, 1]).all():
        raise ValueError("The target must contain only binary values 0 and 1.")

    X = deduplicated.drop(columns=target_column)
    y = deduplicated[target_column]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def split_data_three_way(
    data: pd.DataFrame,
    target_column: str = "loan_status",
    validation_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Return stratified train, validation, and test splits with requested proportions."""
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be greater than 0 and less than 1.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must sum to less than 1.")

    X_train_validation, X_test, y_train_validation, y_test = split_data(
        data,
        target_column=target_column,
        test_size=test_size,
        random_state=random_state,
    )
    relative_validation_size = validation_size / (1 - test_size)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=relative_validation_size,
        random_state=random_state,
        stratify=y_train_validation,
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test


class CreditDataCleaner(BaseEstimator, TransformerMixin):
    """Convert implausible credit-data values to missing values for imputation."""

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> CreditDataCleaner:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cleaned = X.copy()
        for column, invalid_mask in _invalid_value_masks(cleaned).items():
            cleaned.loc[invalid_mask, column] = np.nan
        return cleaned

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> np.ndarray:
        names = (
            list(input_features)
            if input_features is not None
            else list(self.feature_names_in_)
        )
        return np.asarray(names, dtype=object)


def build_preprocessing_pipeline(X: pd.DataFrame) -> Pipeline:
    """Build the reusable cleaner, feature, imputation, encoding, and scaling pipeline."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    numeric_columns = [
        column
        for column in X.columns
        if pd.api.types.is_numeric_dtype(X[column])
    ]
    categorical_columns = [
        column
        for column in X.columns
        if not pd.api.types.is_numeric_dtype(X[column])
    ]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    return Pipeline(
        [
            ("clean_invalid", CreditDataCleaner()),
            ("preprocessing", column_transformer),
        ]
    )