import io
import os
import joblib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

FEATURE_COLUMNS = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
]

NUMERIC_COLUMNS = [
    "CreditScore", "Gender", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary"
]
CATEGORICAL_COLUMNS = ["Geography"]

def validate_customer_frame(frame):
    df = frame.copy()
    # Common dataset exports sometimes include an index or target; ignore those.
    df = df.drop(columns=[c for c in ["RowNumber", "CustomerId", "Surname", "Exited",
                                     "Churn prediction", "Churn probability", "Risk level"]
                          if c in df.columns], errors="ignore")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df = df[FEATURE_COLUMNS]
    df["Gender"] = df["Gender"].replace({"Female": 0, "Male": 1, "female": 0, "male": 1})
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
    if df[NUMERIC_COLUMNS].isna().any().any():
        bad = df[NUMERIC_COLUMNS].columns[df[NUMERIC_COLUMNS].isna().any()].tolist()
        raise ValueError("Numeric columns contain blank or invalid values: " + ", ".join(bad))
    if not set(df["Geography"].unique()).issubset({"France", "Germany", "Spain"}):
        raise ValueError("Geography must be France, Germany, or Spain.")
    if not df["Gender"].isin([0, 1]).all():
        raise ValueError("Gender must be Male/Female or 1/0.")
    return df

def predict_frame(pipeline, frame):
    clean = validate_customer_frame(frame)
    probabilities = pipeline.predict_proba(clean)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return pd.DataFrame({"Prediction": predictions, "Churn probability": probabilities})

def risk_label(probability):
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"

def load_metrics(path="models/model_metrics.csv"):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

def make_pdf_report(frame, title):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4),
                            rightMargin=24, leftMargin=24, topMargin=28, bottomMargin=24)
    styles = getSampleStyleSheet()
    elements = [Paragraph(title, styles["Title"]), Spacer(1, 12),
                Paragraph(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
                          styles["Normal"]), Spacer(1, 12)]
    view = frame.copy()
    view = view.head(35).astype(str)
    table_data = [list(view.columns)] + view.values.tolist()
    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#26364a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f6")])
    ]))
    elements.append(table)
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(f"Rows included in this PDF: {len(view)} (maximum 35). "
                              "Full results should be downloaded as CSV.", styles["Italic"]))
    doc.build(elements)
    return buffer.getvalue()
