# Credit Risk Prediction

An end-to-end machine learning project that predicts the probability of a borrower defaulting on a loan.

The project uses applicant and loan information to estimate default risk. It includes a trained ML model, probability calibration, model performance evaluation, individual predictions with SHAP explanations, and batch predictions through a CSV file.

## Try the live demo

**[Launch Credit Risk Prediction App](https://credit-risk-prediction-l.streamlit.app/)**

Explore the model's performance, enter applicant information to get a prediction, or upload a CSV file to score multiple applications at once.

## What does it do?

- **Default probability prediction:** Estimates the probability that a borrower will default.
- **Risk classification:** Assigns an illustrative Low, Medium, or High risk category.
- **Model performance dashboard:** Displays evaluation metrics, a confusion matrix, and ROC and precision-recall curves.
- **Individual explanations:** Uses SHAP to show which features influenced a prediction.
- **Batch predictions:** Accepts CSV files containing multiple applications and lets users download the results.

> **Note:** This is an educational portfolio project, not a tool for real lending decisions. It has not been validated for production use, fairness, or regulatory compliance.

## Technologies used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas, NumPy | Data processing |
| Scikit-learn | Preprocessing, baseline model, calibration, and evaluation |
| XGBoost | Final classification model |
| SHAP | Explaining individual predictions |
| Matplotlib | Performance visualizations |
| Streamlit | Interactive web application |

## Model performance

The final model was evaluated on a held-out test set.

| Metric | Score |
|---|---:|
| Accuracy | 88.30% |
| Precision | 75.84% |
| Recall | 68.34% |
| F1-score | 71.90% |
| ROC-AUC | 90.43% |
| Average Precision | 82.11% |

The model uses Platt scaling to calibrate its predicted probabilities. Its classification threshold was selected using validation data, not the test set.

You can explore the full performance dashboard in the [live application](https://credit-risk-prediction-l.streamlit.app/).

## How to run locally

**1. Clone the repository**

```bash
git clone https://github.com/zarinaerkinova/credit-risk-prediction/
cd credit-risk-prediction
```

**2. Create and activate a virtual environment**

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python -m streamlit run app/app.py
```

The application uses the saved model in `models/credit_risk_model.joblib`. You do not need the original training dataset to run the app.

## Project structure

```text
credit-risk-prediction/
│
├── app/
│   └── app.py
│
├── models/
│   └── credit_risk_model.joblib
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── explain.py
│   └── features.py
│
├── tests/
├── docs/
├── requirements.txt
└── README.md
```

## Training the model

The training pipeline requires the original dataset at `data/raw/dataset.csv`.

The dataset is not included in this repository because its redistribution license has not been established. Provide a properly licensed copy before running:

```bash
python -m src.train --algorithm xgboost
python -m src.evaluate
```

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

---

**Disclaimer:** Model predictions are estimates based on patterns in historical data. They should not be interpreted as financial advice or used as the sole basis for credit decisions.