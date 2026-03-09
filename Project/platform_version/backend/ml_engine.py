import joblib
import numpy as np
import os

# Correct model path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models")

# Load correct models (MAKE SURE you copied new models here)
failure_model = joblib.load(os.path.join(MODEL_PATH, "failure_model.pkl"))
anomaly_model = joblib.load(os.path.join(MODEL_PATH, "anomaly_model.pkl"))

def analyze_system(cpu_usage, memory_usage, disk_io, network_load):

    data = np.array([[cpu_usage, memory_usage, disk_io, network_load]])

    # Failure prediction
    failure_prediction = failure_model.predict(data)[0]

    # Anomaly detection (-1 = anomaly, 1 = normal)
    anomaly_raw = anomaly_model.predict(data)[0]
    anomaly = 1 if anomaly_raw == -1 else 0

    return {
        "failure_prediction": int(failure_prediction),
        "anomaly": anomaly
    }