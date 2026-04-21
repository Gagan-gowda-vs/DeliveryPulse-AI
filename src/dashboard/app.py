import streamlit as st
import pandas as pd
import pickle
import time
import matplotlib.pyplot as plt

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="DeliveryPulse AI",
    layout="wide"
)

st.title("🚀 DeliveryPulse AI Dashboard")
st.subheader("Real-Time Project Monitoring & Risk Prediction")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    return model, encoder

model, label_encoder = load_model()

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/dataset.csv")

# =========================
# PROJECT SELECTION
# =========================
projects = df["project_id"].unique()
selected_project = st.selectbox("Select Project", projects)

project_data = df[df["project_id"] == selected_project]

# =========================
# LIVE SIMULATION
# =========================
st.markdown("### 🔄 Live Monitoring")

placeholder = st.empty()

for i in range(len(project_data)):

    row = project_data.iloc[i]

    input_data = row.drop(["project_id", "timestamp", "risk_level"])
    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)
    risk = label_encoder.inverse_transform(prediction)[0]

    with placeholder.container():

        col1, col2, col3 = st.columns(3)

        # =========================
        # METRICS
        # =========================
        col1.metric("📌 Tasks Pending", int(row["tasks_pending"]))
        col2.metric("🐞 Bug Count", int(row["bug_count"]))
        col3.metric("⏳ Days Left", int(row["days_left"]))

        st.markdown("---")

        # =========================
        # RISK DISPLAY
        # =========================
        if risk == "High":
            st.error(f"🔴 HIGH RISK")
        elif risk == "Medium":
            st.warning(f"🟠 MEDIUM RISK")
        else:
            st.success(f"🟢 LOW RISK")

        # =========================
        # ALERTS
        # =========================
        st.markdown("### ⚠️ Alerts")

        if risk == "High":
            st.error("High risk detected! Immediate attention required.")
        elif risk == "Medium":
            st.warning("Moderate risk. Monitor closely.")
        else:
            st.success("Project is on track.")

        # =========================
        # GRAPHS
        # =========================
        st.markdown("### 📈 Trends")

        fig, ax = plt.subplots()

        past_data = project_data.iloc[:i+1]

        ax.plot(past_data["days_passed"], past_data["tasks_completed"], label="Tasks Completed")
        ax.plot(past_data["days_passed"], past_data["bug_count"], label="Bug Count")

        ax.set_xlabel("Days")
        ax.set_ylabel("Values")
        ax.legend()

        st.pyplot(fig)

    time.sleep(1)