import pandas as pd
import pickle
import time

# =========================
# LOAD MODEL
# =========================
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

print("✅ Model loaded successfully")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/dataset.csv")

# Keep original for display
df_original = df.copy()

# Remove unused columns for prediction
df = df.drop(columns=["project_id", "timestamp", "risk_level"])

# =========================
# SIMULATION LOOP
# =========================
print("\n🚀 Starting Real-Time Simulation...\n")

for i in range(len(df)):

    row = df.iloc[i]
    original_row = df_original.iloc[i]

    # Convert to DataFrame (required for prediction)
    row_df = pd.DataFrame([row])

    # Predict
    prediction = model.predict(row_df)
    predicted_label = label_encoder.inverse_transform(prediction)[0]

    # =========================
    # OUTPUT (SIMULATED LIVE)
    # =========================
    print("--------------------------------------------------")
    print(f"Project: {original_row['project_id']}")
    print(f"Day: {original_row['days_passed']}")
    print(f"Tasks Pending: {original_row['tasks_pending']}")
    print(f"Bugs: {original_row['bug_count']}")
    print(f"Days Left: {original_row['days_left']}")

    print(f"👉 Predicted Risk: {predicted_label}")
    print(f"✅ Actual Risk: {original_row['risk_level']}")

    # =========================
    # ALERT LOGIC
    # =========================
    if predicted_label == "High":
        print("⚠️ ALERT: High Risk Detected!")

    elif predicted_label == "Medium":
        print("⚠️ Warning: Medium Risk")

    else:
        print("🟢 Low Risk - All Good")

    # Wait to simulate real-time
    time.sleep(1)   # you can change to 2 or 3 seconds