
import pandas as pd

# Load dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Select relevant columns
features = [
    "Global_active_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

# Calculate correlation
correlation = data[features].corr()

# Display correlation with active power
print("\nCORRELATION WITH GLOBAL ACTIVE POWER:")
print(correlation["Global_active_power"].sort_values(ascending=False))

print("\nSUB-METERING CORRELATION ANALYSIS COMPLETED!")
