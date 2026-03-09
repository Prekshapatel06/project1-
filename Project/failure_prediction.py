import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import IsolationForest
import joblib

# ----------------------------
# Load Dataset
# ----------------------------
print("Loading dataset...")
data = pd.read_csv("software_data.csv")

# ----------------------------
# Feature Selection
# ----------------------------
features = ['cpu_usage', 'memory_usage', 'disk_io', 'network_load']

X = data[features]
y = data['failed']

# ----------------------------
# Train-Test Split
# ----------------------------
print("Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ----------------------------
# Decision Tree Model Training
# ----------------------------
print("Training Decision Tree model...")
failure_model = DecisionTreeClassifier(random_state=42)
failure_model.fit(X_train, y_train)

# ----------------------------
# Model Evaluation
# ----------------------------
y_pred = failure_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n--------------------------------")
print(" AI SOFTWARE FAILURE ANALYZER ")
print("--------------------------------")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("--------------------------------\n")

# ----------------------------
# Save Failure Prediction Model
# ----------------------------
joblib.dump(failure_model, "failure_model.pkl")
print("Failure prediction model saved successfully!")

# ----------------------------
# Train Anomaly Detection Model
# ----------------------------
print("\nTraining Anomaly Detection Model...")

anomaly_model = IsolationForest(
    contamination=0.1,   # 10% expected anomalies
    random_state=42
)

anomaly_model.fit(X)

# Save anomaly model
joblib.dump(anomaly_model, "anomaly_model.pkl")
print("Anomaly detection model saved successfully!")

# ----------------------------
# Visualization Section
# ----------------------------
print("\nGenerating System Analysis Graphs...")

# CPU vs Failure
plt.figure()
plt.scatter(data['cpu_usage'], data['failed'])
plt.xlabel("CPU Usage (%)")
plt.ylabel("Failure (0=No, 1=Yes)")
plt.title("CPU Usage vs Failure")
plt.show()

# Memory vs Failure
plt.figure()
plt.scatter(data['memory_usage'], data['failed'])
plt.xlabel("Memory Usage (%)")
plt.ylabel("Failure (0=No, 1=Yes)")
plt.title("Memory Usage vs Failure")
plt.show()

# Disk IO vs Failure
plt.figure()
plt.scatter(data['disk_io'], data['failed'])
plt.xlabel("Disk IO (MB/s)")
plt.ylabel("Failure (0=No, 1=Yes)")
plt.title("Disk IO vs Failure")
plt.show()

# Network Load vs Failure
plt.figure()
plt.scatter(data['network_load'], data['failed'])
plt.xlabel("Network Load (%)")
plt.ylabel("Failure (0=No, 1=Yes)")
plt.title("Network Load vs Failure")
plt.show()

print("\nAll models trained and saved successfully!")