import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.compose import make_column_selector
from sklearn.preprocessing import FunctionTransformer

from utils import FEATURE_COLUMNS, NUMERIC_COLUMNS, CATEGORICAL_COLUMNS

DATA_PATH = "data/Churn_Modelling.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Put your Bank Customer Churn CSV there."
        )
    df = pd.read_csv(DATA_PATH)
    if "Exited" not in df.columns:
        raise ValueError("The dataset must have an 'Exited' target column (0 = retained, 1 = churned).")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    X = df[FEATURE_COLUMNS].copy()
    y = pd.to_numeric(df["Exited"], errors="coerce")
    X["Gender"] = X["Gender"].replace({"Female": 0, "Male": 1, "female": 0, "male": 1})
    X["Gender"] = pd.to_numeric(X["Gender"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X["Geography"] = X["Geography"].astype(str)
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if set(y.unique()) - {0, 1}:
        raise ValueError("Exited must contain only 0 and 1.")
    if y.nunique() != 2:
        raise ValueError("Target column must contain both classes 0 and 1.")

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_COLUMNS),
        ("categorical", categorical_pipe, CATEGORICAL_COLUMNS)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    try:
        from xgboost import XGBClassifier
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=350, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            random_state=42
        )
    except ImportError:
        print("XGBoost not installed; skipping it. Install xgboost to include it.")

    rows, fitted = [], {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, prob)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": auc
        })
        fitted[name] = pipeline
        print(f"{name}: ROC-AUC={auc:.4f}")

    results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    best_name = results.iloc[0]["Model"]
    best_pipeline = fitted[best_name]
    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "churn_pipeline.joblib"))
    results.to_csv(os.path.join(MODEL_DIR, "model_metrics.csv"), index=False)
    with open(os.path.join(MODEL_DIR, "best_model.txt"), "w", encoding="utf-8") as f:
        f.write(best_name)
    print("\nModel comparison:\n", results.to_string(index=False))
    print(f"\nSaved best model: {best_name}")
    print("Important: the displayed scores are from one held-out split. Consider cross-validation and threshold tuning before production use.")

if __name__ == "__main__":
    main()
