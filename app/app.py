
"""Streamlit application for credit-risk prediction."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.features import CATEGORICAL_OPTIONS, FEATURE_COLUMNS
from src.predict import (
    classify_risk,
    is_default_prediction,
    load_model,
    predict_probabilities,
)
from src.explain import create_explainer, explain_customer

st.set_page_config(
    page_title="Credit Risk Scoring",
    page_icon="📊",
    layout="wide"
)

st.title("Credit Risk Scoring")
st.caption(
    "Default probability estimates to support—not replace—human review."
)

st.warning(
    "This demonstration model is not validated for lending decisions. "
    "Its validation-set calibration does not guarantee reliable future "
    "probabilities. Do not use it as the sole basis for approving, "
    "declining, or pricing credit."
)

try:
    artifact = load_model()

except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.code(
        "python -m src.train\n"
        "python -m streamlit run app/app.py",
        language="bash"
    )
    st.stop()


@st.cache_resource
def load_explainer(_artifact):
    """Cache the SHAP explainer across Streamlit reruns."""
    return create_explainer(_artifact)


try:
    explainer = load_explainer(artifact)

except Exception as error:
    st.error(f"Could not initialize SHAP explainer: {error}")
    st.stop()


threshold = float(artifact["threshold"])

def show_risk_message(risk):
    """Display a visual risk indicator."""

    if risk == "Low":
        st.success("Low estimated default risk")

    elif risk == "Medium":
        st.warning("Medium estimated default risk")

    else:
        st.error("High estimated default risk")

evaluation = artifact.get("evaluation")

if evaluation:
    metrics = evaluation.get("metrics", {})
    sidebar_title = "Final test-set evaluation"

else:
    metrics = artifact.get(
        "validation_metrics",
        artifact.get("metrics", {})
    )
    sidebar_title = "Validation (not test)"


if metrics:

    st.sidebar.subheader(sidebar_title)

    st.sidebar.caption(
        f"Operating threshold: {threshold:.3f}"
    )

    if "roc_auc" in metrics:
        st.sidebar.metric(
            "ROC-AUC",
            f"{metrics['roc_auc']:.4f}"
        )

    if "average_precision" in metrics:
        st.sidebar.metric(
            "Average Precision",
            f"{metrics['average_precision']:.4f}"
        )

    if "f1" in metrics:
        st.sidebar.metric(
            "F1-score",
            f"{metrics['f1']:.4f}"
        )

    st.sidebar.caption(
        "Historical evaluation results; not a guarantee "
        "of future model performance."
    )


performance_tab, single_tab, batch_tab = st.tabs(
    ["Performance dashboard", "Single application", "Batch CSV"]
)

with performance_tab:

    st.subheader("Model performance")
    st.caption(
        "Test metrics and confusion matrix are from the saved final evaluation. "
        "ROC and precision-recall curves use out-of-fold validation predictions."
    )

    validation_metrics = artifact.get("validation_metrics", {})
    if evaluation and validation_metrics:
        metric_columns = [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1", "f1"),
            ("ROC-AUC", "roc_auc"),
            ("Average Precision", "average_precision"),
        ]
        metric_rows = [
            {
                "Metric": label,
                "Test": f"{evaluation['metrics'][key]:.4f}",
                "Validation (OOF)": f"{validation_metrics[key]:.4f}",
            }
            for label, key in metric_columns
        ]
        st.dataframe(
            pd.DataFrame(metric_rows),
            width="stretch",
            hide_index=True,
        )
    elif evaluation:
        st.info("Validation metrics are not available in this model artifact.")
    else:
        st.info("Final test-set results are not available in this model artifact.")

    if evaluation:
        st.subheader("Confusion matrix — test set")
        confusion = evaluation["confusion_matrix"]
        matrix = confusion["values"]
        class_labels = [
            label.replace("_", " ").title()
            for label in confusion["labels"]
        ]
        figure, axis = plt.subplots()
        axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(len(class_labels)), class_labels)
        axis.set_yticks(range(len(class_labels)), class_labels)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        for row_index, row in enumerate(matrix):
            for column_index, count in enumerate(row):
                axis.text(
                    column_index,
                    row_index,
                    str(count),
                    ha="center",
                    va="center",
                )
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    validation_curves = artifact.get("validation_curves")
    if validation_curves and validation_metrics:
        roc_column, pr_column = st.columns(2)

        with roc_column:
            st.subheader("ROC curve — validation")
            figure, axis = plt.subplots()
            axis.plot(
                validation_curves["roc"]["false_positive_rate"],
                validation_curves["roc"]["true_positive_rate"],
                label=f"ROC-AUC {validation_metrics['roc_auc']:.4f}",
            )
            axis.plot([0, 1], [0, 1], linestyle="--", label="Chance")
            axis.set_xlabel("False positive rate")
            axis.set_ylabel("True positive rate")
            axis.legend()
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)

        with pr_column:
            st.subheader("Precision-recall curve — validation")
            figure, axis = plt.subplots()
            axis.plot(
                validation_curves["precision_recall"]["recall"],
                validation_curves["precision_recall"]["precision"],
                label=(
                    "Average precision "
                    f"{validation_metrics['average_precision']:.4f}"
                ),
            )
            axis.axhline(
                validation_curves["positive_rate"],
                linestyle="--",
                label="Default rate",
            )
            axis.set_xlabel("Recall")
            axis.set_ylabel("Precision")
            axis.legend()
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)
    else:
        st.info("Validation curve data is not available in this model artifact.")

with single_tab:

    st.subheader("Applicant and loan details")

    with st.form("application_form"):

        first_column, second_column, third_column = st.columns(3)

        with first_column:

            person_income = st.number_input(
                "Annual income ($)",
                min_value=1,
                value=60000,
                step=1000
            )

            person_emp_length = st.number_input(
                "Employment length (years)",
                min_value=0.0,
                max_value=100.0,
                value=5.0,
                step=1.0
            )

            person_home_ownership = st.selectbox(
                "Home ownership",
                CATEGORICAL_OPTIONS["person_home_ownership"]
            )

        with second_column:

            loan_intent = st.selectbox(
                "Loan purpose",
                CATEGORICAL_OPTIONS["loan_intent"]
            )

            loan_amnt = st.number_input(
                "Loan amount ($)",
                min_value=1,
                value=10000,
                step=500
            )

        with third_column:

            cb_person_default_on_file = st.selectbox(
                "Prior credit-bureau default on file",
                CATEGORICAL_OPTIONS["cb_person_default_on_file"]
            )

            cb_person_cred_hist_length = st.number_input(
                "Credit history length (years)",
                min_value=0,
                value=8,
                step=1
            )

            loan_percent_income = loan_amnt / person_income

            st.metric(
                "Loan amount / annual income",
                f"{loan_percent_income:.1%}"
            )

        submitted = st.form_submit_button(
            "Estimate default probability",
            type="primary"
        )


    if submitted:

        application = pd.DataFrame(
            [
                {
                    "person_income": person_income,
                    "person_home_ownership": person_home_ownership,
                    "person_emp_length": person_emp_length,
                    "loan_intent": loan_intent,
                    "loan_amnt": loan_amnt,
                    "loan_percent_income": loan_percent_income,
                    "cb_person_default_on_file":
                        cb_person_default_on_file,
                    "cb_person_cred_hist_length":
                        cb_person_cred_hist_length,
                }
            ],
            columns=FEATURE_COLUMNS
        )

        # Get calibrated default probability.
        probability = predict_probabilities(
            application,
            artifact
        )[0]

        # Binary classification using selected threshold.
        prediction = int(is_default_prediction(probability, threshold))

        # Risk category.
        risk = classify_risk(probability, threshold)

        st.divider()

        st.subheader("Credit risk assessment")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Default probability",
                f"{probability:.1%}"
            )

        with col2:
            st.metric(
                "Risk category",
                risk
            )

        with col3:
            st.metric(
                "Predicted outcome",
                "Default" if prediction else "Non-default"
            )

        show_risk_message(risk)

        st.caption(
            f"Binary classification threshold: {threshold:.2%}. "
            "Risk categories are illustrative, not lending policy."
        )

        st.divider()

        # ----------------------------------------------------
        # INDIVIDUAL SHAP EXPLANATION
        # ----------------------------------------------------

        st.subheader("Why did the model make this prediction?")

        st.write(
            "The following visualization shows how the customer's "
            "features influenced the underlying XGBoost prediction."
        )

        with st.spinner("Generating prediction explanation..."):

            explanation = explain_customer(
                application,
                artifact,
                explainer
            )

        fig = shap.plots.waterfall(
            explanation[0],
            max_display=10,
            show=False
        )

        # SHAP creates its own matplotlib figure.
        figure = plt.gcf()

        st.pyplot(
            figure,
            clear_figure=True
        )

        plt.close(figure)

        st.caption(
            "SHAP explains the underlying XGBoost model's raw output "
            "(log-odds), before Platt calibration. Positive SHAP "
            "contributions push towards default; negative contributions "
            "push away from default. These are model explanations, "
            "not causal reasons for default."
        )

        st.divider()

        st.subheader("Assessment summary")

        st.write(
            f"""
            - Estimated default probability: **{probability:.2%}**
            - Risk category: **{risk}**
            - Binary prediction: **{"Default" if prediction else "Non-default"}**
            - Classification threshold: **{threshold:.2%}**
            """
        )

with batch_tab:

    st.subheader("Score multiple applications")

    st.write(
        "Upload a CSV containing the model's eight input features. "
        "An optional loan_status column is ignored during scoring."
    )

    st.caption(
        "Additional columns are retained in the downloaded results "
        "but are not used by the model."
    )

    st.code(
        ", ".join(FEATURE_COLUMNS),
        language="text"
    )

    uploaded_file = st.file_uploader(
        "Upload applications CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch = pd.read_csv(uploaded_file)

            probabilities = predict_probabilities(
                batch,
                artifact
            )

        except (
            UnicodeDecodeError,
            pd.errors.ParserError,
            ValueError,
            TypeError,
            KeyError
        ) as error:

            st.error(
                f"Could not score this CSV: {error}"
            )

        else:

            results = batch.copy()

            # Calibrated probabilities.
            results["default_probability"] = probabilities

            # Risk classification.
            results["risk_category"] = [
                classify_risk(probability, threshold)
                for probability in probabilities
            ]

            # Binary prediction.
            results["predicted_outcome"] = [
                "Default" if is_default_prediction(probability, threshold)
                else "Non-default"
                for probability in probabilities
            ]

            st.success(
                f"Successfully scored {len(results):,} applications."
            )

            # Summary metrics.
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total applications",
                f"{len(results):,}"
            )

            col2.metric(
                "Predicted defaults",
                f"{(results['predicted_outcome'] == 'Default').sum():,}"
            )

            col3.metric(
                "Average default probability",
                f"{results['default_probability'].mean():.1%}"
            )

            # Results table.
            st.subheader("Prediction results")

            st.dataframe(
                results,
                width="stretch",
                hide_index=True
            )

            # Download results.
            output = BytesIO()

            results.to_csv(
                output,
                index=False
            )

            st.download_button(
                "Download scored CSV",
                data=output.getvalue(),
                file_name="credit_risk_scores.csv",
                mime="text/csv"
            )

            st.caption(
                f"Binary predictions use the {threshold:.2%} "
                "operating threshold."
            )
