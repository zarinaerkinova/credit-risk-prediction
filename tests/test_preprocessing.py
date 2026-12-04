import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import FEATURE_COLUMNS
from src.preprocessing import (
    build_preprocessing_pipeline,
    quality_checks,
    split_data,
    split_data_three_way,
)
from src.prepare_data import prepare_datasets


class PreprocessingTests(unittest.TestCase):
    def test_quality_checks_report_missing_duplicates_and_invalid_values(self):
        data = pd.DataFrame(
            {
                "person_age": [25, 144, 25],
                "person_income": [50000, 60000, 50000],
                "person_emp_length": [5, 150, 5],
                "loan_amnt": [10000, 12000, 10000],
                "loan_int_rate": [np.nan, 10.0, np.nan],
                "loan_status": [0, 1, 0],
            }
        )

        report = quality_checks(data)

        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(report["missing_values"]["loan_int_rate"], 2)
        self.assertEqual(report["invalid_values"]["person_age"], 1)
        self.assertEqual(report["invalid_values"]["person_emp_length"], 1)

    def test_split_removes_duplicates_and_preserves_target_distribution(self):
        data = pd.DataFrame(
            {
                "value": list(range(10)),
                "loan_status": [0, 1] * 5,
            }
        )
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)

        X_train, X_test, y_train, y_test = split_data(data, test_size=0.2)

        self.assertEqual(len(X_train) + len(X_test), 10)
        self.assertEqual(len(y_train) + len(y_test), 10)
        self.assertEqual(y_train.value_counts().to_dict(), {0: 4, 1: 4})
        self.assertEqual(y_test.value_counts().to_dict(), {0: 1, 1: 1})

    def test_three_way_split_is_stratified_and_preserves_requested_sizes(self):
        data = pd.DataFrame(
            {
                "value": list(range(20)),
                "loan_status": [0, 1] * 10,
            }
        )

        X_train, X_validation, X_test, y_train, y_validation, y_test = (
            split_data_three_way(data, validation_size=0.2, test_size=0.2)
        )

        self.assertEqual(
            [len(X_train), len(X_validation), len(X_test)], [12, 4, 4]
        )
        self.assertEqual(
            [len(y_train), len(y_validation), len(y_test)], [12, 4, 4]
        )
        self.assertTrue(
            all(target.value_counts().to_dict() == {0: len(target) // 2, 1: len(target) // 2}
                for target in (y_train, y_validation, y_test))
        )

    def test_pipeline_cleans_features_encodes_categories_and_scales(self):
        X_train = pd.DataFrame(
            {
                "person_income": [50000, 60000, 80000, 70000],
                "person_home_ownership": ["RENT", "OWN", "RENT", "MORTGAGE"],
                "person_emp_length": [5, 5, 10, np.nan],
                "loan_intent": ["PERSONAL", "MEDICAL", "EDUCATION", "VENTURE"],
                "loan_amnt": [10000, 12000, 15000, 9000],
                "loan_percent_income": [0.2, 0.2, 0.19, 0.13],
                "cb_person_default_on_file": ["N", "Y", "N", "N"],
                "cb_person_cred_hist_length": [5, 4, 12, 8],
            }
        )
        X_train = X_train[FEATURE_COLUMNS]
        X_test = X_train.iloc[[0]].copy()
        X_test.loc[X_test.index[0], "loan_intent"] = "UNSEEN_CATEGORY"
        pipeline = build_preprocessing_pipeline(X_train)

        train_result = pipeline.fit_transform(X_train)
        test_result = pipeline.transform(X_test)
        train_values = (
            train_result.toarray()
            if hasattr(train_result, "toarray")
            else train_result
        )
        test_values = (
            test_result.toarray() if hasattr(test_result, "toarray") else test_result
        )

        self.assertEqual(train_result.shape[0], len(X_train))
        self.assertEqual(test_result.shape[0], len(X_test))
        self.assertEqual(train_result.shape[1], test_result.shape[1])
        self.assertTrue(np.isfinite(train_values).all())
        self.assertTrue(np.isfinite(test_values).all())
        feature_names = pipeline.get_feature_names_out()
        income_index = list(feature_names).index("numeric__person_income")
        self.assertAlmostEqual(train_values[:, income_index].mean(), 0.0, places=7)
        self.assertFalse(any("person_age" in name for name in feature_names))

    def test_prepare_datasets_writes_preprocessed_splits_with_target(self):
        data = pd.DataFrame(
            {
                "person_income": list(range(40000, 52000, 1000)),
                "person_home_ownership": ["RENT", "OWN"] * 6,
                "person_emp_length": [5] * 12,
                "loan_intent": ["PERSONAL", "EDUCATION"] * 6,
                "loan_amnt": [10000] * 12,
                "loan_percent_income": [0.2] * 12,
                "cb_person_default_on_file": ["N", "Y"] * 6,
                "cb_person_cred_hist_length": [5] * 12,
                "loan_status": [0, 1] * 6,
            }
        )

        with TemporaryDirectory() as temporary_directory:
            paths = prepare_datasets(data, output_dir=temporary_directory)
            train_data = pd.read_csv(paths["train"])
            validation_data = pd.read_csv(paths["validation"])
            test_data = pd.read_csv(paths["test"])

        self.assertEqual(
            len(train_data) + len(validation_data) + len(test_data), len(data)
        )
        self.assertIn("loan_status", train_data.columns)
        self.assertIn("loan_status", validation_data.columns)
        self.assertIn("loan_status", test_data.columns)
        self.assertTrue(
            any(column.startswith("categorical__") for column in train_data.columns)
        )
        self.assertFalse(any("person_age" in column for column in train_data.columns))

if __name__ == "__main__":
    unittest.main()
