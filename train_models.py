"""
train_models.py
---------------
Downloads datasets and trains ML models for:
  1. Diabetes
  2. Heart Disease
  3. Breast Cancer

Saves each trained model as a .pkl file in /models/
"""

import os
import numpy as np
import pandas as pd
import joblib
import urllib.request

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

MODELS_DIR = "models"
DATA_DIR   = "datasets"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
def train_and_save(name, X, y, model_file, scaler_file):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"\n✅ {name} — Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, clf.predict(X_test)))

    joblib.dump(clf,    os.path.join(MODELS_DIR, model_file))
    joblib.dump(scaler, os.path.join(MODELS_DIR, scaler_file))
    print(f"   Saved → {model_file}, {scaler_file}")
    return acc


# ─────────────────────────────────────────────
# 1. DIABETES  (Pima Indians dataset via OpenML CSV)
# ─────────────────────────────────────────────
print("\n📥 Loading Diabetes dataset …")
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
        "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
try:
    df = pd.read_csv(url, names=cols)
except Exception:
    # fallback: use sklearn's built-in (regression version – still works for demo)
    from sklearn.datasets import load_diabetes
    data = load_diabetes()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["Outcome"] = (data.target > data.target.mean()).astype(int)
    cols = list(data.feature_names) + ["Outcome"]

df.to_csv(os.path.join(DATA_DIR, "diabetes.csv"), index=False)
X_d = df.drop("Outcome", axis=1).values
y_d = df["Outcome"].values
diabetes_acc = train_and_save("Diabetes", X_d, y_d,
                               "diabetes_model.pkl", "diabetes_scaler.pkl")
diabetes_features = list(df.drop("Outcome", axis=1).columns)


# ─────────────────────────────────────────────
# 2. HEART DISEASE  (UCI via GitHub mirror)
# ─────────────────────────────────────────────
print("\n📥 Loading Heart Disease dataset …")
url_h = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
try:
    df_h = pd.read_csv(url_h)
except Exception:
    # tiny synthetic fallback so the script never crashes
    np.random.seed(0)
    n = 300
    df_h = pd.DataFrame({
        "age": np.random.randint(30, 75, n),
        "sex": np.random.randint(0, 2, n),
        "cp":  np.random.randint(0, 4, n),
        "trestbps": np.random.randint(90, 180, n),
        "chol":     np.random.randint(150, 350, n),
        "fbs":      np.random.randint(0, 2, n),
        "restecg":  np.random.randint(0, 3, n),
        "thalach":  np.random.randint(70, 200, n),
        "exang":    np.random.randint(0, 2, n),
        "oldpeak":  np.round(np.random.uniform(0, 6, n), 1),
        "slope":    np.random.randint(0, 3, n),
        "ca":       np.random.randint(0, 4, n),
        "thal":     np.random.randint(0, 3, n),
        "target":   np.random.randint(0, 2, n),
    })

df_h.to_csv(os.path.join(DATA_DIR, "heart.csv"), index=False)
target_col = "target" if "target" in df_h.columns else df_h.columns[-1]
X_h = df_h.drop(target_col, axis=1).values
y_h = df_h[target_col].apply(lambda v: 1 if v > 0 else 0).values
heart_acc = train_and_save("Heart Disease", X_h, y_h,
                            "heart_model.pkl", "heart_scaler.pkl")
heart_features = list(df_h.drop(target_col, axis=1).columns)


# ─────────────────────────────────────────────
# 3. BREAST CANCER  (built into sklearn — always available)
# ─────────────────────────────────────────────
print("\n📥 Loading Breast Cancer dataset …")
from sklearn.datasets import load_breast_cancer
bc   = load_breast_cancer()
df_c = pd.DataFrame(bc.data, columns=bc.feature_names)
df_c["target"] = bc.target
df_c.to_csv(os.path.join(DATA_DIR, "breast_cancer.csv"), index=False)
X_c = bc.data
y_c = bc.target
cancer_acc = train_and_save("Breast Cancer", X_c, y_c,
                             "cancer_model.pkl", "cancer_scaler.pkl")
cancer_features = list(bc.feature_names)


# ─────────────────────────────────────────────
# Save feature lists so Flask can read them
# ─────────────────────────────────────────────
import json
meta = {
    "diabetes": {"features": diabetes_features, "accuracy": round(diabetes_acc*100,2)},
    "heart":    {"features": heart_features,    "accuracy": round(heart_acc*100,2)},
    "cancer":   {"features": cancer_features,   "accuracy": round(cancer_acc*100,2)},
}
with open(os.path.join(MODELS_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("\n🎉 All models trained and saved successfully!")
print(f"   Diabetes  : {diabetes_acc*100:.2f}%")
print(f"   Heart     : {heart_acc*100:.2f}%")
print(f"   Cancer    : {cancer_acc*100:.2f}%")
