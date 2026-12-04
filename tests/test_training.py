import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import evaluate_model
from src.features import FEATURE_COLUMNS
from src.train import compare_calibration_methods, train_model


class TrainingTests(unittest.TestCase):
    def test_calibration_comparison_uses_oof_scores_and_reliability_tables(self):
        rng = np.random.default_rng(7)
        y_validation = pd.Series(np.tile([0, 1], 100))
        raw_probabilities = np.clip(
            0.15 + 0.65 * y_validation.to_numpy() + rng.normal(0, 0.2, 200),
            0.01,
            0.99,
        )

        predictions, comparison = compare_calibration_methods(
            y_validation,
            raw_probabilities,
            cv_folds=5,
            random_state=7,
        )

        self.assertEqual(
            set(predictions), {"raw", "platt_sigmoid", "isotonic"}
        )
        self.assertEqual(set(comparison["brier_scores"]), set(predictions))
        self.assertTrue(
            all(
                np.isfinite(probabilities).all()
                for probabilities in predictions.values()
            )
        )
        for table in comparison["reliability_tables"].values():
            self.assertEqual(len(table), 10)
            self.assertEqual(sum(row["count"] for row in table), len(y_validation))

    def test_xgboost_search_uses_train_cv_and_validation_for_calibration(self):
        rng = np.random.default_rng(42)
        row_count = 120
        data = pd.DataFrame(
            {
                "person_income": rng.integers(25000, 100000, row_count),
                "person_home_ownership": rng.choice(
                    ["RENT", "OWN", "MORTGAGE"], row_count
                ),
                "person_emp_length": rng.integers(0, 15, row_count),
                "loan_intent": rng.choice(
                    ["PERSONAL", "EDUCATION", "MEDICAL"], row_count
                ),
                "loan_amnt": rng.integers(1000, 30000, row_count),
                "loan_percent_income": rng.uniform(0.01, 0.6, row_count),
                "cb_person_default_on_file": rng.choice(["N", "Y"], row_count),
                "cb_person_cred_hist_length": rng.integers(1, 20, row_count),
                "loan_status": np.tile([0, 1], row_count // 2),
            }
        )
        data = data[FEATURE_COLUMNS + ["loan_status"]]

        with TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "model.joblib"
            metrics_path = Path(temporary_directory) / "metrics.json"
            artifact = train_model(
                data,
                model_path=model_path,
                metrics_path=metrics_path,
                algorithm="xgboost",
                search_iterations=1,
                cv_folds=2,
            )
            report = evaluate_model(data, artifact)

            self.assertTrue(model_path.is_file())
            self.assertTrue(metrics_path.is_file())
            self.assertEqual(artifact["training"]["algorithm"], "xgboost")
            self.assertEqual(
                artifact["training"]["hyperparameter_search"]["scoring"],
                "average_precision",
            )
            self.assertEqual(
                artifact["training"]["hyperparameter_search"]["cv_folds"], 2
            )
            self.assertEqual(artifact["training"]["train_rows"], 72)
            self.assertEqual(artifact["training"]["validation_rows"], 24)
            self.assertEqual(artifact["training"]["calibration_cv_folds"], 5)
            self.assertIn(
                artifact["training"]["calibration"],
                {"raw", "platt_sigmoid", "isotonic"},
            )
            self.assertEqual(
                artifact["training"]["threshold_selection"],
                "F1 maximized using out-of-fold validation probabilities",
            )
            self.assertEqual(report["test_rows"], 24)
            self.assertEqual(report["threshold"], artifact["threshold"])
            self.assertIn("average_precision", report["metrics"])


if __name__ == "__main__":
    unittest.main()
