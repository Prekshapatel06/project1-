import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(page_title="AI Software Health Platform", layout="wide")

# ---------------------------------
# Load Trained Models
# ---------------------------------
failure_model = joblib.load("failure_model.pkl")
anomaly_model = joblib.load("anomaly_model.pkl")

# ---------------------------------
# Title Section
# ---------------------------------
st.title("AI-Driven Autonomous Software Health Platform")
st.markdown("### Intelligent Failure Risk, Trust & Anomaly Analysis System")

# ---------------------------------
# Sidebar Inputs
# ---------------------------------
st.sidebar.header("System Input Parameters")

cpu = st.sidebar.slider("CPU Usage (%)", 0, 100, 50)
memory = st.sidebar.slider("Memory Usage (%)", 0, 100, 50)
disk = st.sidebar.slider("Disk IO (MB/s)", 0, 500, 100)
network = st.sidebar.slider("Network Load (%)", 0, 100, 50)

# ---------------------------------
# Analyze Button
# ---------------------------------
if st.sidebar.button("Analyze System"):

    # Prepare Input DataFrame
    input_df = pd.DataFrame(
        [[cpu, memory, disk, network]],
        columns=['cpu_usage', 'memory_usage', 'disk_io', 'network_load']
    )

    # ---------------------------------
    # 1️⃣ Machine Learning Classification
    # ---------------------------------
    prediction = failure_model.predict(input_df)[0]

    # ---------------------------------
    # 2️⃣ Anomaly Detection
    # ---------------------------------
    anomaly_result = anomaly_model.predict(input_df)[0]

    # ---------------------------------
    # 3️⃣ Continuous Risk Calculation
    # ---------------------------------

    # Normalize disk value (0–500 → 0–100)
    disk_normalized = (disk / 500) * 100

    # Weighted Risk Formula
    risk = (
        0.30 * cpu +
        0.30 * memory +
        0.20 * disk_normalized +
        0.20 * network
    )

    risk = round(risk, 2)
    risk = max(0, min(100, risk))  # Ensure 0–100 range

    trust_score = round(100 - risk, 2)

    # ---------------------------------
    # Display Risk & Trust
    # ---------------------------------
    st.subheader("AI Health Analysis Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Failure Risk (%)", risk)

    with col2:
        st.metric("Trust Score (%)", trust_score)

    st.progress(int(risk))

    # Risk Level
    if risk < 40:
        st.success("🟢 Low Risk – System Stable")
    elif 40 <= risk < 70:
        st.warning("🟡 Medium Risk – Monitor System")
    else:
        st.error("🔴 High Risk – Immediate Attention Required")

    # ---------------------------------
    # ML Prediction Output
    # ---------------------------------
    st.subheader("Machine Learning Classification")

    if prediction == 1:
        st.error("⚠ ML Prediction: FAILURE LIKELY")
    else:
        st.success("✅ ML Prediction: SYSTEM NORMAL")

    # ---------------------------------
    # Anomaly Detection Output
    # ---------------------------------
    st.subheader("Anomaly Detection Result")

    if anomaly_result == -1:
        st.error("🚨 Anomaly Detected – Unusual System Behavior")
    else:
        st.success("✅ No Anomaly – System Behavior Normal")

# ---------------------------------
# Simulated Live Monitoring Graph
# ---------------------------------
st.subheader("Simulated Live System Monitoring")

chart_data = pd.DataFrame(
    np.random.randn(20, 1),
    columns=["System Load"]
)

st.line_chart(chart_data)