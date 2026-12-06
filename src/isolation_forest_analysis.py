
import pandas as pd
from sklearn.ensemble import IsolationForest

# Load processed dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Select relevant features
features = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

# Keep available columns
features = [col for col in features if col in data.columns]

# Remove missing values
sample_data = data[features].dropna()

# Sample data for faster processing
if len(sample_data) > 100000:
    sample_data = sample_data.sample(
        n=100000, random_state=42
    )

# Create Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42
)

# Train model and predict anomalies
predictions = model.fit_predict(sample_data)

# Add predictions to dataset
sample_data = sample_data.copy()
sample_data["Anomaly"] = predictions

# Count normal readings and anomalies
normal = (predictions == 1).sum()
anomalies = (predictions == -1).sum()

print("ISOLATION FOREST ANALYSIS")
print("-------------------------")
print("Normal Readings:", normal)
print("Potential Anomalies:", anomalies)

# Save results
sample_data.to_csv(
    "data/processed/anomaly_detection_results.csv",
    index=False
)

print("\nANOMALY DETECTION COMPLETED!")
