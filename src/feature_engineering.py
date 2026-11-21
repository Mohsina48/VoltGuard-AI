import pandas as pd

# Load cleaned dataset
data = pd.read_csv("data/processed/cleaned_data.csv")

print("DATASET LOADED SUCCESSFULLY")
print(data.head())
print(data.shape)
# Convert datetime column to datetime format
data["datetime"] = pd.to_datetime(data["datetime"])

# Extract time-based features
data["hour"] = data["datetime"].dt.hour
data["day"] = data["datetime"].dt.day
data["month"] = data["datetime"].dt.month
data["day_of_week"] = data["datetime"].dt.day_of_week

# Create weekend feature
data["is_weekend"] = data["day_of_week"].apply(
    lambda x: 1 if x >= 5 else 0
)

# Display new features
print("\nTIME-BASED FEATURES:")
print(data[["datetime", "hour", "day", "month",
             "day_of_week", "is_weekend"]].head(10))
# Extract hour from datetime
data["hour"] = data["datetime"].dt.hour

# Extract day of the month
data["day"] = data["datetime"].dt.day

# Extract month
data["month"] = data["datetime"].dt.month

# Extract year
data["year"] = data["datetime"].dt.year
print("\nNEW TIME-BASED FEATURES:")
print(data[["datetime", "hour", "day", "month", "year", "day_of_week", "is_weekend"]].head(10))
# Average electricity consumption by hour
print("\nAVERAGE CONSUMPTION BY HOUR:")

hourly_consumption = data.groupby("hour")["Global_active_power"].mean()

print(hourly_consumption)
# Average consumption on weekdays and weekends
print("\nWEEKDAY VS WEEKEND CONSUMPTION:")

weekend_consumption = data.groupby("is_weekend")["Global_active_power"].mean()

print(weekend_consumption)
# Save feature-engineered dataset

print("\nFEATURE-ENGINEERED DATASET SAVED SUCCESSFULLY!")
# Create a new feature: total sub-metering
data["Total_sub_metering"] = (
    data["Sub_metering_1"] +
    data["Sub_metering_2"] +
    data["Sub_metering_3"]
)

# Create a feature: electricity consumption excluding sub-metering
data["Other_consumption"] = (
    data["Global_active_power"] * 1000 / 60 -
    data["Sub_metering_1"] -
    data["Sub_metering_2"] -
    data["Sub_metering_3"]
)

print("\nNEW FEATURES CREATED:")
print(data[[
    "Global_active_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Total_sub_metering",
    "Other_consumption"
]].head())
# Create lag features

# Electricity consumption 1 minute ago
data["lag_1"] = data["Global_active_power"].shift(1)

# Electricity consumption 1 hour ago
data["lag_60"] = data["Global_active_power"].shift(60)

# Electricity consumption 24 hours ago
data["lag_1440"] = data["Global_active_power"].shift(1440)

print("\nLAG FEATURES CREATED:")
print(data[["Global_active_power", "lag_1", "lag_60", "lag_1440"]].head(10))
# Calculate rolling average of electricity consumption
data["rolling_mean_60"] = data["Global_active_power"].shift(1).rolling(window=60).mean()
print("\nROLLING AVERAGE CREATED:")
print(data[["Global_active_power", "rolling_mean_60"]].head(10))
# Remove rows with missing values caused by lag features
data.dropna(
    subset=["lag_1", "lag_60", "lag_1440", "rolling_mean_60"],
    inplace=True
)

print("\nMISSING VALUES AFTER CLEANING:")
print(data.isnull().sum())
data.to_csv("data/processed/feature_engineered_data.csv", index=False)
print("\nFINAL FEATURE-ENGINEERED DATASET SAVED SUCCESSFULLY!")
