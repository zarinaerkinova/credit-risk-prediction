
import shap
import pandas as pd

from src.features import FEATURE_COLUMNS


def create_explainer(artifact):
    """Create a TreeSHAP explainer for the trained XGBoost model."""

    model = artifact["model"]
    classifier = model.named_steps["classifier"]

    return shap.TreeExplainer(classifier)


def explain_customer(customer_data, artifact, explainer=None):
    """Explain one or more customer predictions."""

    model = artifact["model"]
    preprocessor = model.named_steps["preprocessing"]

    transformed = preprocessor.transform(
        customer_data[FEATURE_COLUMNS]
    )

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed,
        columns=feature_names
    )

    if explainer is None:
        explainer = create_explainer(artifact)

    shap_values = explainer(transformed_df)

    return shap_values
