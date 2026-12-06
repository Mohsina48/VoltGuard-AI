
import pandas as pd

# Load dataset
data = pd.read_csv(
    "data/processed/feature_engineered_data.csv"
)

# Sort observations chronologically
data["datetime"] = pd.to_datetime(data["datetime"])
data = data.sort_values("datetime").reset_index(drop=True)

# Define target: next recorded active power reading
data["target"] = data["Global_active_power"].shift(-1)

# Select input features
features = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "year",
    "Total_sub_metering",
    "Other_consumption",
    "lag_1",
    "lag_60",
    "lag_1440",
    "rolling_mean_60"
]

# Prepare X and y
X = data[features]
y = data["target"]

# Remove final row (no next reading exists)
X = X.iloc[:-1]
y = y.iloc[:-1]

# Combine features and target
prediction_data = X.copy()
prediction_data["target"] = y

# Save prepared dataset
prediction_data.to_csv(
    "data/processed/prediction_dataset.csv",
    index=False
)

print("\nPREDICTION DATA PREPARATION COMPLETED!")

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

print("\nFEATURE PREVIEW:")
print(X.head())

print("\nTARGET PREVIEW:")
print(y.head())

print("\nSAVED: prediction_dataset.csv")

