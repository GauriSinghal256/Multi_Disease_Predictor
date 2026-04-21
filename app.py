"""
app.py  —  Multi-Disease Prediction System
Flask backend: loads pre-trained sklearn models and serves predictions.
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import json
import os

# MySQL helper (gracefully disabled if DB not configured)
try:
    from db import save_prediction, get_all_predictions, get_stats
    DB_ENABLED = True
except Exception as _db_err:
    print(f"[WARNING] DB not connected: {_db_err}. Running without MySQL.")
    DB_ENABLED = False

app = Flask(__name__)

# ── Load models & metadata once at startup ──────────────────────────────────
BASE = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE, "models")

def load(name):
    model  = joblib.load(os.path.join(MODELS_DIR, f"{name}_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, f"{name}_scaler.pkl"))
    return model, scaler

diabetes_model,  diabetes_scaler  = load("diabetes")
heart_model,     heart_scaler     = load("heart")
cancer_model,    cancer_scaler    = load("cancer")

with open(os.path.join(MODELS_DIR, "meta.json")) as f:
    META = json.load(f)

# ── Friendly display labels for every feature ───────────────────────────────
LABELS = {
    # Diabetes
    "Pregnancies":               ("Number of Pregnancies",        "0–17"),
    "Glucose":                   ("Glucose Level (mg/dL)",        "0–200"),
    "BloodPressure":             ("Blood Pressure (mm Hg)",       "0–122"),
    "SkinThickness":             ("Skin Thickness (mm)",          "0–99"),
    "Insulin":                   ("Insulin Level (μU/mL)",        "0–846"),
    "BMI":                       ("BMI",                          "0–67"),
    "DiabetesPedigreeFunction":  ("Diabetes Pedigree Function",   "0.07–2.42"),
    "Age":                       ("Age",                          "21–81"),
    # Heart
    "age":       ("Age",                              "29–77"),
    "sex":       ("Sex (1=Male, 0=Female)",           "0 or 1"),
    "cp":        ("Chest Pain Type (0–3)",            "0–3"),
    "trestbps":  ("Resting Blood Pressure (mm Hg)",  "94–200"),
    "chol":      ("Cholesterol (mg/dL)",              "126–564"),
    "fbs":       ("Fasting Blood Sugar >120? (1/0)",  "0 or 1"),
    "restecg":   ("Resting ECG Result (0–2)",         "0–2"),
    "thalach":   ("Max Heart Rate Achieved",          "71–202"),
    "exang":     ("Exercise Induced Angina (1/0)",    "0 or 1"),
    "oldpeak":   ("ST Depression (oldpeak)",          "0–6.2"),
    "slope":     ("Slope of ST Segment (0–2)",        "0–2"),
    "ca":        ("Major Vessels Colored (0–4)",      "0–4"),
    "thal":      ("Thal (1=Normal,2=Fixed,3=Reversible)", "1–3"),
}

def get_feature_meta(features):
    result = []
    for f in features:
        label, hint = LABELS.get(f, (f.replace("_"," ").title(), ""))
        result.append({"name": f, "label": label, "hint": hint})
    return result


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    diseases = {
        "diabetes": {
            "title":       "Diabetes",
            "icon":        "💉",
            "description": "Predicts the likelihood of diabetes based on diagnostic measurements.",
            "accuracy":    META["diabetes"]["accuracy"],
            "color":       "#3b82f6",
        },
        "heart": {
            "title":       "Heart Disease",
            "icon":        "❤️",
            "description": "Detects potential heart disease using clinical parameters.",
            "accuracy":    META["heart"]["accuracy"],
            "color":       "#ef4444",
        },
        "cancer": {
            "title":       "Breast Cancer",
            "icon":        "🎗️",
            "description": "Classifies breast tumors as malignant or benign.",
            "accuracy":    META["cancer"]["accuracy"],
            "color":       "#8b5cf6",
        },
    }
    return render_template("index.html", diseases=diseases)


@app.route("/predict/<disease>", methods=["GET"])
def predict_form(disease):
    if disease not in META:
        return "Disease not found", 404
    features = get_feature_meta(META[disease]["features"])
    info = {
        "diabetes": {"title": "Diabetes Prediction",       "icon": "💉", "color": "#3b82f6"},
        "heart":    {"title": "Heart Disease Prediction",  "icon": "❤️",  "color": "#ef4444"},
        "cancer":   {"title": "Breast Cancer Detection",   "icon": "🎗️", "color": "#8b5cf6"},
    }[disease]
    return render_template("predict.html",
                           disease=disease,
                           features=features,
                           accuracy=META[disease]["accuracy"],
                           **info)


@app.route("/predict/<disease>", methods=["POST"])
def predict(disease):
    try:
        models  = {"diabetes": (diabetes_model, diabetes_scaler),
                   "heart":    (heart_model,    heart_scaler),
                   "cancer":   (cancer_model,   cancer_scaler)}

        if disease not in models:
            return jsonify({"error": "Unknown disease"}), 400

        model, scaler = models[disease]
        features = META[disease]["features"]

        # Parse form values
        values = []
        for feat in features:
            val = request.form.get(feat)
            if val is None or val.strip() == "":
                return jsonify({"error": f"Missing value for {feat}"}), 400
            values.append(float(val))

        X = np.array(values).reshape(1, -1)
        X_scaled = scaler.transform(X)

        prediction   = model.predict(X_scaled)[0]
        proba        = model.predict_proba(X_scaled)[0]
        confidence   = round(float(max(proba)) * 100, 2)
        risk_percent = round(float(proba[1]) * 100, 2)

        labels = {
            "diabetes": ("Not Diabetic",  "Diabetic"),
            "heart":    ("No Heart Disease", "Heart Disease Detected"),
            "cancer":   ("Benign Tumor",   "Malignant Tumor"),
        }
        result_label = labels[disease][int(prediction)]

        result = {
            "prediction":   int(prediction),
            "label":        result_label,
            "confidence":   confidence,
            "risk_percent": risk_percent,
            "positive":     int(prediction) == 1,
        }

        # Save to MySQL if connected
        if DB_ENABLED:
            input_dict = {feat: float(request.form.get(feat)) for feat in features}
            save_prediction(disease, input_dict, result)

        return jsonify(result)

    except ValueError as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/history")
def history():
    if not DB_ENABLED:
        return render_template("history.html", predictions=[], stats=None, db_enabled=False)
    predictions = get_all_predictions(limit=50)
    stats       = get_stats()
    return render_template("history.html", predictions=predictions, stats=stats, db_enabled=True)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
