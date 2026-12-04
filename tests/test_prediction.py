import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import FEATURE_COLUMNS
from src.predict import (
    classify_risk,
    is_default_prediction,
    predict_probabilities,
)
from src.train import apply_probability_calibration


class FixedProbabilityModel:
    def predict_proba(self, data):
        self.columns = list(data.columns)
        return np.tile([0.75, 0.25], (len(data), 1))


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.model = FixedProbabilityModel()
        self.artifact = {"model": self.model}
        self.application = pd.DataFrame(
            [{column: 1 for column in FEATURE_COLUMNS}]
        )

    def test_predicts_default_probability_in_canonical_feature_order(self):
        shuffled = self.application[FEATURE_COLUMNS[::-1]].copy()
        shuffled["loan_status"] = 1

        probabilities = predict_probabilities(shuffled, self.artifact)

        self.assertEqual(probabilities, [0.25])
        self.assertEqual(self.model.columns, FEATURE_COLUMNS)

    def test_missing_features_raise_a_clear_error(self):
        incomplete = self.application.drop(columns=["loan_amnt"])

        with self.assertRaisesRegex(ValueError, "loan_amnt"):
            predict_probabilities(incomplete, self.artifact)

    def test_input_must_be_a_dataframe(self):
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            predict_probabilities([], self.artifact)

    def test_calibrator_is_applied_to_raw_probabilities(self):
        calibrator = LogisticRegression().fit(
            np.array([[-2.0], [0.0], [2.0]]),
            np.array([0, 0, 1]),
        )
        artifact = {
            "model": self.model,
            "calibrator": calibrator,
        }

        probability = predict_probabilities(self.application, artifact)[0]
        expected = apply_probability_calibration(calibrator, [0.25])[0]

        self.assertAlmostEqual(probability, float(expected))
        self.assertNotEqual(probability, 0.25)

    def test_threshold_and_risk_category_use_the_same_boundary(self):
        threshold = 0.356

        self.assertFalse(is_default_prediction(threshold - 0.001, threshold))
        self.assertTrue(is_default_prediction(threshold, threshold))
        self.assertEqual(classify_risk(0.149, threshold), "Low")
        self.assertEqual(classify_risk(0.15, threshold), "Medium")
        self.assertEqual(classify_risk(threshold, threshold), "High")


if __name__ == "__main__":
    unittest.main()