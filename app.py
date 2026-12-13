import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from chatbot import answer_question
from database import init_db, save_prediction, get_history
from utils import (
    FEATURE_COLUMNS, validate_customer_frame, predict_frame,
    risk_label, make_pdf_report, load_metrics
)

load_dotenv()
init_db()
st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1450px;}
[data-testid="stMetric"] {background: #171d2b; border: 1px solid #30394b;
  padding: 16px; border-radius: 12px;}
div[data-testid="stTabs"] button {font-weight: 600;}
.small-muted {color: #9aa6b2; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "models/churn_pipeline.joblib"
DATA_PATH = "data/Churn_Modelling.csv"

@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def get_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

model = get_model()
data = get_dataset()
metrics = load_metrics()

with st.sidebar:
    st.title("Churn Intelligence")
    st.caption("Customer analytics and prediction")
    page = st.radio(
        "Navigation",
        ["Overview", "Predict Churn", "Bulk Prediction", "Model Performance",
         "Explainability", "AI Assistant", "Prediction History", "About"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("Model status")
    if model is None:
        st.error("Model not found. Run: python train_models.py")
    else:
        st.success("Model loaded")
    st.caption("Dataset: " + ("Available" if data is not None else "Not found"))

st.title("Customer Churn Intelligence Platform")
st.caption("An explainable machine-learning application for customer retention analytics.")

if page == "Overview":
    st.subheader("Business Overview")
    if data is None:
        st.warning("Training dataset not found at data/Churn_Modelling.csv. Add your CSV and run training.")
    else:
        target = "Exited"
        if target not in data.columns:
            st.error("Dataset must contain the target column 'Exited'.")
        else:
            total = len(data)
            churned = int((data[target] == 1).sum())
            active = total - churned
            churn_rate = (churned / total * 100) if total else 0
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total customers", f"{total:,}")
            c2.metric("Churned customers", f"{churned:,}")
            c3.metric("Active customers", f"{active:,}")
            c4.metric("Churn rate", f"{churn_rate:.1f}%")

            left, right = st.columns(2)
            with left:
                pie = pd.DataFrame({"Status": ["Retained", "Churned"],
                                    "Customers": [active, churned]})
                st.plotly_chart(px.pie(pie, names="Status", values="Customers",
                                       hole=0.55, title="Customer retention mix"),
                                use_container_width=True)
            with right:
                if "Geography" in data.columns:
                    geo = data.groupby("Geography")[target].mean().mul(100).reset_index(name="Churn rate (%)")
                    st.plotly_chart(px.bar(geo, x="Geography", y="Churn rate (%)",
                                           title="Churn rate by geography",
                                           text_auto=".1f"),
                                    use_container_width=True)
            if "Age" in data.columns:
                age_data = data.copy()
                age_data["Age group"] = pd.cut(age_data["Age"],
                    bins=[0, 25, 35, 45, 55, 120],
                    labels=["18–25", "26–35", "36–45", "46–55", "56+"])
                age = age_data.groupby("Age group", observed=False)[target].mean().mul(100).reset_index(name="Churn rate (%)")
                st.plotly_chart(px.bar(age, x="Age group", y="Churn rate (%)",
                                       title="Churn rate by age group", text_auto=".1f"),
                                use_container_width=True)
            st.info("These are descriptive statistics from the supplied dataset, not causal explanations.")
    st.subheader("Latest model metrics")
    if metrics is not None and not metrics.empty:
        st.dataframe(metrics, use_container_width=True, hide_index=True)
    else:
        st.info("Train the models to populate comparison metrics.")

elif page == "Predict Churn":
    st.subheader("Single Customer Prediction")
    if model is None:
        st.error("Train the model first using `python train_models.py`.")
    else:
        with st.form("single_prediction"):
            a, b = st.columns(2)
            with a:
                credit = st.number_input("Credit Score", 300, 900, 700)
                geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
                gender = st.selectbox("Gender", ["Male", "Female"])
                age = st.number_input("Age", 18, 100, 35)
                tenure = st.number_input("Tenure (years)", 0, 10, 5)
            with b:
                balance = st.number_input("Balance", min_value=0.0, value=50000.0, step=1000.0)
                products = st.number_input("Number of Products", 1, 4, 2)
                credit_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
                active_member = st.selectbox("Is Active Member?", ["Yes", "No"])
                salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0, step=1000.0)
            submitted = st.form_submit_button("Predict Churn", use_container_width=True)
        if submitted:
            row = pd.DataFrame([{
                "CreditScore": credit, "Geography": geography, "Gender": gender,
                "Age": age, "Tenure": tenure, "Balance": balance,
                "NumOfProducts": products, "HasCrCard": 1 if credit_card == "Yes" else 0,
                "IsActiveMember": 1 if active_member == "Yes" else 0,
                "EstimatedSalary": salary
            }])
            try:
                result = predict_frame(model, row)
                probability = float(result.loc[0, "Churn probability"])
                prediction = int(result.loc[0, "Prediction"])
                label = risk_label(probability)
                if prediction:
                    st.error(f"Churn risk: {label}")
                else:
                    st.success(f"Prediction: Not likely to churn ({label} risk)")
                c1, c2, c3 = st.columns(3)
                c1.metric("Churn probability", f"{probability:.1%}")
                c2.metric("Prediction", "Churn" if prediction else "Retained")
                c3.metric("Risk category", label)
                saved_id = save_prediction("single", row.iloc[0].to_dict(), prediction, probability)
                st.caption(f"Saved to prediction history (record #{saved_id}).")
                st.session_state["last_customer"] = row
                st.session_state["last_probability"] = probability
            except Exception as exc:
                st.exception(exc)

elif page == "Bulk Prediction":
    st.subheader("Bulk Customer Prediction")
    st.write("Upload a CSV containing the customer input columns. The target column `Exited` is not required.")
    template = pd.DataFrame([{
        "CreditScore": 700, "Geography": "France", "Gender": "Male", "Age": 35,
        "Tenure": 5, "Balance": 50000, "NumOfProducts": 2,
        "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 50000
    }])
    st.download_button("Download CSV template", template.to_csv(index=False),
                       "customer_input_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded is not None:
        if model is None:
            st.error("Train the model first.")
        else:
            try:
                frame = pd.read_csv(uploaded)
                clean = validate_customer_frame(frame)
                st.write("Preview", clean.head(10))
                if st.button("Run bulk prediction", type="primary"):
                    results = predict_frame(model, clean)
                    output = clean.copy()
                    output["Churn prediction"] = results["Prediction"].map({0: "Retained", 1: "Churn"})
                    output["Churn probability"] = results["Churn probability"]
                    output["Risk level"] = output["Churn probability"].apply(risk_label)
                    st.dataframe(output, use_container_width=True)
                    st.download_button("Download predictions CSV", output.to_csv(index=False),
                        "churn_predictions.csv", "text/csv")
                    for i, row in output.iterrows():
                        save_prediction("bulk", clean.iloc[i].to_dict(),
                                        int(results.iloc[i]["Prediction"]),
                                        float(results.iloc[i]["Churn probability"]))
                    pdf = make_pdf_report(output, "Bulk Customer Churn Prediction Report")
                    st.download_button("Download PDF report", pdf,
                        "churn_prediction_report.pdf", "application/pdf")
                    st.success(f"Processed and saved {len(output)} predictions.")
            except Exception as exc:
                st.error(f"Could not process this file: {exc}")

elif page == "Model Performance":
    st.subheader("Model Comparison")
    if metrics is None or metrics.empty:
        st.info("No model metrics yet. Add the dataset and run `python train_models.py`.")
    else:
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        numeric_metrics = [c for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"] if c in metrics.columns]
        if numeric_metrics:
            melted = metrics.melt(id_vars="Model", value_vars=numeric_metrics,
                                  var_name="Metric", value_name="Score")
            st.plotly_chart(px.bar(melted, x="Model", y="Score", color="Metric",
                                   barmode="group", title="Model metric comparison"),
                            use_container_width=True)
        st.caption("Model selection in this starter project uses ROC-AUC. Review recall and the confusion matrix too, especially when churn classes are imbalanced.")

elif page == "Explainability":
    st.subheader("SHAP Explainability")
    st.write("SHAP estimates how model features contribute to an individual prediction. It explains model behavior, not causation.")
    if model is None:
        st.info("Train a model first.")
    else:
        try:
            import shap
            sample = st.session_state.get("last_customer")
            if sample is None and data is not None:
                sample = data[FEATURE_COLUMNS].dropna().head(1)
                if "Gender" in sample.columns and sample["Gender"].dtype != object:
                    sample = sample.copy()
                    sample["Gender"] = sample["Gender"].map({0: "Female", 1: "Male"}).fillna(sample["Gender"])
            if sample is None:
                st.info("Make a prediction first, or place the dataset in the data folder.")
            else:
                sample = validate_customer_frame(sample)
                transformed = model.named_steps["preprocessor"].transform(sample)
                estimator = model.named_steps["model"]
                explainer = shap.TreeExplainer(estimator)
                shap_values = explainer.shap_values(transformed)
                if isinstance(shap_values, list):
                    values = shap_values[1][0]
                elif getattr(shap_values, "ndim", 0) == 3:
                    values = shap_values[0, :, 1]
                else:
                    values = shap_values[0]
                feature_names = model.named_steps["preprocessor"].get_feature_names_out()
                explain = pd.DataFrame({"Feature": feature_names, "SHAP value": values})
                explain["Absolute impact"] = explain["SHAP value"].abs()
                explain = explain.sort_values("Absolute impact", ascending=True).tail(12)
                st.plotly_chart(px.bar(explain, x="SHAP value", y="Feature",
                                       orientation="h", title="Features influencing this prediction"),
                                use_container_width=True)
        except Exception as exc:
            st.warning("SHAP could not generate an explanation for this model/version combination.")
            st.code(str(exc))
            st.caption("Install the listed requirements and retrain the model if needed.")

elif page == "AI Assistant":
    st.subheader("Customer Churn AI Assistant")
    st.caption("Ask questions about churn patterns, model metrics, or the meaning of this dashboard.")
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    prompt = st.chat_input("Example: What does recall mean in churn prediction?")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        context = {
            "model_metrics": metrics.to_dict(orient="records") if metrics is not None else [],
            "dataset_rows": int(len(data)) if data is not None else None,
            "dataset_churn_rate": float(data["Exited"].mean()) if data is not None and "Exited" in data.columns else None
        }
        with st.chat_message("assistant"):
            response = answer_question(prompt, context)
            st.write(response)
        st.session_state.chat_messages.append({"role": "assistant", "content": response})

elif page == "Prediction History":
    st.subheader("Prediction History")
    history = get_history(limit=500)
    if history.empty:
        st.info("No predictions saved yet. Use Predict Churn or Bulk Prediction.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button("Download history CSV", history.to_csv(index=False),
                           "prediction_history.csv", "text/csv")

elif page == "About":
    st.subheader("About this project")
    st.markdown("""
    **Customer Churn Intelligence Platform** demonstrates an end-to-end machine-learning workflow:
    - Data preprocessing and model comparison
    - Probability-based churn prediction
    - Bulk inference and downloadable reports
    - SHAP-based model explanation
    - Prediction history using SQLite
    - Optional generative-AI assistant

    **Important:** A churn probability is a model estimate, not certainty. Validate performance on unseen data,
    monitor data drift, and avoid using predictions as the sole basis for decisions about customers.
    """)
    st.write("Expected input fields:")
    st.code(", ".join(FEATURE_COLUMNS))
