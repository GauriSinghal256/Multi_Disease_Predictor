"""
db.py — MySQL connection helper
--------------------------------
Loads database credentials from a local .env file when available.
"""

import json
import os
from datetime import datetime

import mysql.connector


def load_env_file(path=".env"):
    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


load_env_file()

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME", "mediscan"),
}


def get_connection():
    """Returns a fresh MySQL connection."""
    return mysql.connector.connect(**DB_CONFIG)


def save_prediction(disease, input_data: dict, result: dict):
    """
    Saves a prediction record to the database.

    Parameters:
        disease    : 'diabetes' | 'heart' | 'cancer'
        input_data : dict of feature_name -> value
        result     : dict returned by Flask predict route
    """
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        sql = """
            INSERT INTO predictions
                (disease, input_data, result_label, prediction, risk_percent, confidence)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        cursor.execute(sql, (
            disease,
            json.dumps(input_data),
            result["label"],
            result["prediction"],
            result["risk_percent"],
            result["confidence"],
        ))
        conn.commit()
        inserted_id = cursor.lastrowid
        cursor.close()
        conn.close()
        return inserted_id
    except Exception as e:
        print(f"[DB ERROR] Could not save prediction: {e}")
        return None


def get_all_predictions(limit=50):
    """
    Fetches the last `limit` predictions from the database.
    Returns a list of dicts.
    """
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT id, disease, result_label, prediction,
                   risk_percent, confidence, created_at
            FROM predictions
            ORDER BY created_at DESC
            LIMIT %s
        """, (limit,))
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        # Convert datetime to string for JSON serialisation
        for row in rows:
            if isinstance(row.get("created_at"), datetime):
                row["created_at"] = row["created_at"].strftime("%d %b %Y, %I:%M %p")
        return rows
    except Exception as e:
        print(f"[DB ERROR] Could not fetch predictions: {e}")
        return []


def get_stats():
    """
    Returns summary statistics:
      total predictions, count per disease, positive rate.
    """
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute("SELECT COUNT(*) AS total FROM predictions")
        total = cursor.fetchone()["total"]

        cursor.execute("""
            SELECT disease,
                   COUNT(*) AS count,
                   ROUND(AVG(prediction)*100, 1) AS positive_rate
            FROM predictions
            GROUP BY disease
        """)
        by_disease = cursor.fetchall()

        cursor.close()
        conn.close()
        return {"total": total, "by_disease": by_disease}
    except Exception as e:
        print(f"[DB ERROR] Could not fetch stats: {e}")
        return {"total": 0, "by_disease": []}
