# Customer Churn Intelligence Platform

A Streamlit portfolio project for customer churn analytics, ML comparison, batch prediction,
SHAP explanations, reports, prediction history, and an optional GenAI assistant.

## 1. Expected dataset

Place your Bank Customer Churn CSV at:

`data/Churn_Modelling.csv`

Required input columns:

- CreditScore
- Geography
- Gender
- Age
- Tenure
- Balance
- NumOfProducts
- HasCrCard
- IsActiveMember
- EstimatedSalary

Training target: `Exited` (0 = retained, 1 = churned).

The app expects Geography values France, Germany, Spain and Gender values Male/Female
(or 1/0). If your dataset uses different column names or categories, adjust `FEATURE_COLUMNS`
and the preprocessing code before training.

## 2. Windows setup (PowerShell)

```powershell
cd path\to\customer_churn_intelligence_platform
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this only in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## 3. Train and compare models

```powershell
python train_models.py
```

This creates:
- `models/churn_pipeline.joblib`
- `models/model_metrics.csv`
- `models/best_model.txt`

The best pipeline is selected by ROC-AUC on a held-out test split. This is a teaching/portfolio
baseline, not a production validation protocol. Add cross-validation, threshold tuning,
calibration, monitoring, and fairness review before real business use.

## 4. Start the app

```powershell
streamlit run app.py
```

## 5. Enable the generative AI assistant (optional)

Copy `.env.example` to `.env` and add your own API key:

```text
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4.1-mini
```

Keep `.env` private and out of GitHub. The assistant has a local FAQ fallback if no key is set.

## 6. Pages

- Overview: dataset KPIs and charts
- Predict Churn: single-customer prediction
- Bulk Prediction: upload CSV, predict, export CSV/PDF
- Model Performance: model metric comparison
- Explainability: SHAP feature contribution view
- AI Assistant: GenAI assistant (optional API) / local FAQ fallback
- Prediction History: SQLite history
- About: project notes

## 7. Important limitations

- Risk bands (below 40%, 40–69.9%, 70%+) are illustrative and must be tuned using validation data
  and business costs.
- A model score is not a guarantee and does not establish why a customer will churn.
- SHAP values explain the fitted model's behavior, not causal effects.
- Customer data should be anonymized and handled with consent and appropriate access controls.
- Model comparison currently uses one stratified holdout split; add repeated cross-validation
  and calibration before claiming production readiness.
