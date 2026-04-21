# 🏥 MediScan — Multi-Disease Prediction System

A full-stack ML web app that predicts the risk of **Diabetes**, **Heart Disease**, and **Breast Cancer** using trained Random Forest classifiers.

---

## 🗂️ Project Structure
```
multi-disease-predictor/
│
├── app.py                  ← Flask backend (routes + prediction logic)
├── train_models.py         ← Downloads data & trains all ML models
├── requirements.txt        ← Python dependencies
│
├── datasets/               ← CSV datasets (auto-created by train_models.py)
│   ├── diabetes.csv
│   ├── heart.csv
│   └── breast_cancer.csv
│
├── models/                 ← Saved .pkl model & scaler files
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── heart_model.pkl
│   ├── heart_scaler.pkl
│   ├── cancer_model.pkl
│   ├── cancer_scaler.pkl
│   └── meta.json           ← Feature names + accuracies
│
└── templates/              ← HTML pages (Jinja2)
    ├── index.html          ← Home page (disease cards)
    └── predict.html        ← Prediction form page
```

---

## ⚙️ Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all models (only needs to run once)
python train_models.py

# 3. Start the web app
python app.py

# 4. Open in browser
# http://localhost:5000
```

---

## 🤖 scikit-learn Concepts Used (with explanation)

### 1. `train_test_split` — Splitting data
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
- **What it does**: Splits your dataset into training data (80%) and testing data (20%)
- **Why**: You train the model on train set, then TEST on unseen data to check real accuracy
- `random_state=42` → makes the split reproducible (same split every time)

---

### 2. `StandardScaler` — Feature Scaling
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # learn mean/std FROM training data, then scale
X_test  = scaler.transform(X_test)        # ONLY scale using the already-learned values
```
- **What it does**: Converts all feature values to same scale (mean=0, std=1)
- **Why**: Some features like "cholesterol=246" vs "sex=1" are on very different scales
  — this confuses ML models. Scaling fixes that.
- **IMPORTANT**: Always `fit` on train, only `transform` on test. Never fit on test!

---

### 3. `RandomForestClassifier` — The ML Model
```python
from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)       # TRAINING: model learns patterns
predictions = clf.predict(X_test)  # PREDICTION: model predicts on new data
```
- **What it does**: Builds 100 decision trees and combines their votes (majority wins)
- **Why Random Forest?**: More accurate than a single decision tree, handles messy data well
- `n_estimators=100` → number of trees (more = slower but more accurate)

---

### 4. `accuracy_score` — Measuring Performance
```python
from sklearn.metrics import accuracy_score, classification_report

acc = accuracy_score(y_test, predictions)
print(f"Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, predictions))
```
- **accuracy_score**: % of correct predictions
- **classification_report**: Shows precision, recall, F1-score per class
  - **Precision**: Of all "positive" predictions, how many were actually positive?
  - **Recall**: Of all actual positives, how many did we catch?
  - **F1-score**: Harmonic mean of precision + recall (best overall score)

---

### 5. `joblib` — Saving & Loading Models
```python
import joblib

# Save (after training)
joblib.dump(clf,    "models/diabetes_model.pkl")
joblib.dump(scaler, "models/diabetes_scaler.pkl")

# Load (in Flask app, so we don't retrain every request)
clf    = joblib.load("models/diabetes_model.pkl")
scaler = joblib.load("models/diabetes_scaler.pkl")
```
- **What it does**: Saves trained model to disk as a .pkl (pickle) file
- **Why**: Training takes time. Save once, load forever in production.

---

### 6. `predict_proba` — Getting Probabilities (not just 0/1)
```python
proba = clf.predict_proba(X_scaled)[0]
# Returns e.g. [0.28, 0.72] → 28% chance no disease, 72% chance disease
risk_percent = proba[1] * 100   # probability of positive class
```
- **What it does**: Returns probability scores instead of hard 0/1 labels
- **Why**: More useful than just "yes/no" — you get "72% risk" which is informative

---

## 🧠 Full ML Pipeline (how it all connects)

```
Raw Data (CSV)
     ↓
Pandas (load & clean)
     ↓
train_test_split (80% train, 20% test)
     ↓
StandardScaler.fit_transform(X_train)   ← learns scaling from train data
     ↓
RandomForestClassifier.fit(X_train, y_train)   ← model learns
     ↓
model.predict(X_test) → accuracy_score   ← evaluate
     ↓
joblib.dump() → save .pkl files
     ↓
Flask loads .pkl → user submits form → scaler.transform() → model.predict_proba()
     ↓
Show result in browser
```

---

## 📊 Model Accuracies
| Disease       | Algorithm     | Accuracy |
|---------------|---------------|----------|
| Diabetes      | Random Forest | ~73%     |
| Heart Disease | Random Forest | ~88%     |
| Breast Cancer | Random Forest | ~96%     |

---

## 🔮 Future Improvements
- Add more diseases (Parkinson's, Kidney Disease)
- Try SVM / XGBoost and compare accuracies
- Add EDA visualizations (matplotlib/seaborn graphs)
