
import pandas as pd
import matplotlib.pyplot as plt

# Load anomaly detection results
data = pd.read_csv(
    "data/processed/anomaly_detection_results.csv"
)

# Separate normal readings and anomalies
normal = data[data["Anomaly"] == 1]
anomalies = data[data["Anomaly"] == -1]

# Create visualization
plt.figure(figsize=(12, 6))

# Plot normal readings
plt.scatter(
    normal.index,
    normal["Global_active_power"],
    color="blue",
    s=2,
    label="Normal Readings"
)

# Plot anomalies
plt.scatter(
    anomalies.index,
    anomalies["Global_active_power"],
    color="red",
    s=5,
    label="Potential Anomalies"
)

# Add title and labels
plt.title("Electricity Consumption Anomaly Detection")
plt.xlabel("Observation Index")
plt.ylabel("Global Active Power")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save visualization
plt.savefig(
    "data/processed/anomaly_visualization.png"
)

# Display graph
plt.show()

print("\nANOMALY VISUALIZATION COMPLETED!")
print("Normal Readings:", len(normal))
print("Potential Anomalies:", len(anomalies))
