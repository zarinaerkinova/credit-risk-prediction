import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict import classify_risk, load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "app.py"


class StreamlitAppTests(unittest.TestCase):
    def test_dashboard_uses_saved_test_report_and_validation_curves(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()

        self.assertFalse(app.exception)
        headings = [item.value for item in app.subheader]
        self.assertIn("Model performance", headings)
        self.assertIn("Confusion matrix — test set", headings)
        self.assertIn("ROC curve — validation", headings)
        self.assertIn("Precision-recall curve — validation", headings)
        metrics = app.dataframe[0].value
        self.assertEqual(metrics.loc[metrics["Metric"] == "ROC-AUC", "Test"].iloc[0], "0.9043")
        self.assertEqual(
            metrics.loc[
                metrics["Metric"] == "Average Precision", "Test"
            ].iloc[0],
            "0.8211",
        )

    def test_single_customer_prediction_risk_and_shap_explanation(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.number_input[0].set_value(10000)
        app.number_input[2].set_value(35000)
        app.selectbox[2].select("Y")
        app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertIn("High estimated default risk", [item.value for item in app.error])
        metric_values = {item.label: item.value for item in app.metric}
        self.assertEqual(metric_values["Risk category"], "High")
        self.assertEqual(metric_values["Predicted outcome"], "Default")
        self.assertIn(
            "Why did the model make this prediction?",
            [item.value for item in app.subheader],
        )
        self.assertTrue(
            any(
                "before Platt calibration" in item.value
                for item in app.caption
            )
        )

    def test_batch_csv_handles_unseen_categories_and_rejects_missing_columns(self):
        valid_csv = (
            b"person_income,person_home_ownership,person_emp_length,loan_intent,"
            b"loan_amnt,loan_percent_income,cb_person_default_on_file,"
            b"cb_person_cred_hist_length\n"
            b"59000,RENT,5,PERSONAL,10000,0.1695,N,8\n"
            b"59000,UNEXPECTED_HOME,5,UNEXPECTED_INTENT,10000,0.1695,"
            b"UNEXPECTED_FLAG,8\n"
        )
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.file_uploader[0].set_value(
            ("applications.csv", valid_csv, "text/csv")
        ).run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertIn("Successfully scored 2 applications.", [item.value for item in app.success])
        results = app.dataframe[-1].value
        threshold = load_model()["threshold"]
        self.assertEqual(len(results), 2)
        self.assertTrue(results["default_probability"].between(0, 1).all())
        for result in results.itertuples():
            expected_outcome = (
                "Default"
                if result.default_probability >= threshold
                else "Non-default"
            )
            self.assertEqual(result.predicted_outcome, expected_outcome)
            self.assertEqual(
                result.risk_category,
                classify_risk(result.default_probability, threshold),
            )

        missing_column_csv = (
            b"person_income,person_home_ownership,person_emp_length,loan_intent,"
            b"loan_percent_income,cb_person_default_on_file,"
            b"cb_person_cred_hist_length\n"
            b"59000,RENT,5,PERSONAL,0.1695,N,8\n"
        )
        app.file_uploader[0].set_value(
            ("missing-column.csv", missing_column_csv, "text/csv")
        ).run()
        self.assertFalse(app.exception)
        self.assertTrue(
            any("loan_amnt" in item.value for item in app.error)
        )


if __name__ == "__main__":
    unittest.main()
