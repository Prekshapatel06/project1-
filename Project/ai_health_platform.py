import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score, classification_report


# =====================================================
# LOAD DATA
# =====================================================

try:
    data = pd.read_csv("software_data.csv")
    print("\n✅ Dataset Loaded Successfully\n")
except:
    print("❌ Error: software_data.csv not found!")
    exit()

print("Available Columns:", list(data.columns))

if "timestamp" not in data.columns:
    data["timestamp"] = range(len(data))


# =====================================================
# FEATURE ENGINEERING
# =====================================================

data["cpu_rolling_avg"] = data["cpu_usage"].rolling(5).mean()
data["memory_rolling_avg"] = data["memory_usage"].rolling(5).mean()

data = data.bfill().ffill()


# =====================================================
# DEFINE FEATURES
# =====================================================

features = [
    "cpu_usage",
    "memory_usage",
    "disk_io",
    "network_load",
    "cpu_rolling_avg",
    "memory_rolling_avg"
]

X = data[features]
y = data["failed"]


# =====================================================
# TRAIN MODEL
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "ai_health_model.pkl")


# =====================================================
# MODEL EVALUATION
# =====================================================

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("============== AI PLATFORM REPORT ==============")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# =====================================================
# FAILURE PROBABILITY
# =====================================================

sample = X_test.iloc[[0]]
prob = model.predict_proba(sample)
print("Sample Failure Probability:", round(prob[0][1] * 100, 2), "%")


# =====================================================
# HEALTH INDEX SYSTEM
# =====================================================

def compute_health(row):
    score = 100 - (
        row["cpu_usage"] * 0.3 +
        row["memory_usage"] * 0.25 +
        row["disk_io"] / 5 * 0.25 +
        row["network_load"] * 0.2
    ) / 2
    return round(max(score, 0), 2)

data["health_index"] = data.apply(compute_health, axis=1)

avg_health = round(data["health_index"].mean(), 2)
print("Average System Health Index:", avg_health)

if avg_health > 75:
    risk_level = "LOW RISK"
elif avg_health > 50:
    risk_level = "MODERATE RISK"
else:
    risk_level = "CRITICAL RISK"

print("System Risk Level:", risk_level)


# =====================================================
# ANOMALY DETECTION
# =====================================================

iso = IsolationForest(contamination=0.05, random_state=42)
iso.fit(X)

data["anomaly"] = iso.predict(X)

anomaly_count = (data["anomaly"] == -1).sum()
print("Detected Anomalies:", anomaly_count)

print("=================================================\n")


# =====================================================
# ALL 4 GRAPHS IN ONE WINDOW (DASHBOARD STYLE)
# =====================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1️⃣ Health Index Trend
axes[0, 0].plot(data["timestamp"], data["health_index"])
axes[0, 0].set_title("Software Health Index Over Time")
axes[0, 0].set_xlabel("Timestamp")
axes[0, 0].set_ylabel("Health Index")

# 2️⃣ Correlation Heatmap
sns.heatmap(data[features].corr(), annot=True, ax=axes[0, 1])
axes[0, 1].set_title("Feature Correlation Heatmap")

# 3️⃣ Anomaly Detection (CPU Usage)
axes[1, 0].scatter(
    data["timestamp"],
    data["cpu_usage"],
    c=data["anomaly"],
    cmap="coolwarm"
)
axes[1, 0].set_title("Anomaly Detection Over Time (CPU Usage)")
axes[1, 0].set_xlabel("Timestamp")
axes[1, 0].set_ylabel("CPU Usage")

# 4️⃣ Feature Importance
importances = model.feature_importances_
axes[1, 1].bar(features, importances)
axes[1, 1].set_title("Feature Importance Analysis")
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()


# =====================================================
# AUTONOMOUS MONITORING SIMULATION
# =====================================================

print("Starting Autonomous Monitoring Simulation...\n")

for i in range(3):
    print("Monitoring System Health...")
    time.sleep(2)

print("\nMonitoring Completed Successfully.")
