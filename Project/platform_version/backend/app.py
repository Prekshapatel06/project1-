from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

# -----------------------------
# Load Models
# -----------------------------
MODEL_PATH = os.path.join("models", "failure_model.pkl")
ANOMALY_PATH = os.path.join("models", "anomaly_model.pkl")

failure_model = joblib.load(MODEL_PATH)
anomaly_model = joblib.load(ANOMALY_PATH)

print("Model expects:", failure_model.n_features_in_, "features")

# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def home():
    return render_template("dashboard.html")

# -----------------------------
# Analyze Route
# -----------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        cpu = float(request.form["cpu_usage"])
        memory = float(request.form["memory_usage"])
        disk = float(request.form["disk_io"])
        network = float(request.form["network_load"])

        input_data = np.array([[cpu, memory, disk, network]])

        print("Input shape:", input_data.shape)

        prediction = failure_model.predict(input_data)[0]
        anomaly = anomaly_model.predict(input_data)[0]

        if prediction == 1:
            result_text = "⚠ System Likely To Fail"
        else:
            result_text = "✅ System Stable"

        anomaly_text = "⚠ Anomaly Detected" if anomaly == -1 else "No Anomaly"

        return render_template("dashboard.html",
                               result=result_text,
                               anomaly=anomaly_text)

    except Exception as e:
        print("ERROR:", e)
        return f"Server Error: {str(e)}"

# -----------------------------
# Run Server
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)