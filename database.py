import json
import sqlite3
from datetime import datetime, timezone
import pandas as pd

DB_PATH = "prediction_history.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source TEXT NOT NULL,
            customer_json TEXT NOT NULL,
            prediction INTEGER NOT NULL,
            probability REAL NOT NULL
        )
        """)
        conn.commit()

def save_prediction(source, customer, prediction, probability):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO predictions (created_at, source, customer_json, prediction, probability) VALUES (?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), source,
             json.dumps(customer, default=str), int(prediction), float(probability))
        )
        conn.commit()
        return cur.lastrowid

def get_history(limit=500):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT id, created_at, source, prediction, probability, customer_json FROM predictions ORDER BY id DESC LIMIT ?",
            conn, params=(int(limit),)
        )
    if df.empty:
        return df
    df["result"] = df["prediction"].map({0: "Retained", 1: "Churn"})
    df["risk"] = df["probability"].apply(
        lambda x: "High" if x >= .70 else ("Medium" if x >= .40 else "Low")
    )
    df = df.drop(columns=["customer_json"])
    return df
