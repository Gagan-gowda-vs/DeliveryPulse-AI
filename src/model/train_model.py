import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("data/dataset.csv")

print("Dataset Loaded:")
print(df.head())

# =========================
# 2. PREPROCESSING
# =========================

# Drop non-useful columns
df = df.drop(columns=["project_id", "timestamp"])

# Encode target (risk_level)
label_encoder = LabelEncoder()
df["risk_level"] = label_encoder.fit_transform(df["risk_level"])

# Features & Target
X = df.drop("risk_level", axis=1)
y = df["risk_level"]

print("\nFeatures Used:")
print(X.columns)

# =========================
# 3. TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# =========================
# 4. MODEL (Random Forest)
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# =========================
# 5. PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# 6. EVALUATION
# =========================
print("\n🔍 Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# 7. FEATURE IMPORTANCE (IMPORTANT)
# =========================
feature_importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\n📊 Feature Importance:")
print(feature_importance)

# =========================
# 8. SAVE MODEL
# =========================
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("\n✅ Model and encoder saved successfully!")