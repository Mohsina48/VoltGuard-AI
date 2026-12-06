
import pandas as pd

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Calculate first and third quartiles
Q1 = data["Global_active_power"].quantile(0.25)
Q3 = data["Global_active_power"].quantile(0.75)

# Calculate Interquartile Range
IQR = Q3 - Q1

# Calculate outlier boundaries
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

# Identify potential outliers
outliers = data[
    (data["Global_active_power"] < lower_limit) |
    (data["Global_active_power"] > upper_limit)
]

# Display results
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("\nLOWER LIMIT:", lower_limit)
print("UPPER LIMIT:", upper_limit)

print("\nTOTAL NUMBER OF OUTLIERS:", len(outliers))

print("\nOUTLIER DATA PREVIEW:")
print(outliers[["Global_active_power"]].head(10))

print("\nOUTLIER ANALYSIS COMPLETED!")
