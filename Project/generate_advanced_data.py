import pandas as pd
import numpy as np

print("\n🚀 GENERATING ADVANCED AI DATASET...\n")

np.random.seed(42)

rows = 1500
timestamps = np.arange(rows)


trend = np.linspace(50, 80, rows)
seasonal = 10 * np.sin(np.linspace(0, 20, rows))

cpu_usage = trend + seasonal + np.random.normal(0, 5, rows)
memory_usage = trend + np.random.normal(0, 6, rows)
disk_io = 40 + 15 * np.sin(np.linspace(0, 15, rows)) + np.random.normal(0, 7, rows)
network_load = 45 + 20 * np.cos(np.linspace(0, 10, rows)) + np.random.normal(0, 8, rows)


cpu_usage = np.clip(cpu_usage, 10, 100)
memory_usage = np.clip(memory_usage, 20, 100)
disk_io = np.clip(disk_io, 5, 100)
network_load = np.clip(network_load, 5, 100)


anomaly_indices = np.random.choice(rows, size=50, replace=False)
cpu_usage[anomaly_indices] = np.random.uniform(90, 100, 50)
memory_usage[anomaly_indices] = np.random.uniform(85, 100, 50)

failure_score = (
    (cpu_usage * 0.35) +
    (memory_usage * 0.30) +
    (disk_io * 0.20) +
    (network_load * 0.15)
)

failed = (failure_score > 85).astype(int)

data = pd.DataFrame({
    "timestamp": timestamps,
    "cpu_usage": cpu_usage,
    "memory_usage": memory_usage,
    "disk_io": disk_io,
    "network_load": network_load,
    "failed": failed
})

data.to_csv("software_data.csv", index=False)

print("✅ Advanced Dataset Created Successfully!")
print("Total Rows Generated:", len(data))
print("Failure Cases:", data['failed'].sum())
print("Anomaly Spikes Injected:", len(anomaly_indices))
print("\nDataset saved as software_data.csv\n")
