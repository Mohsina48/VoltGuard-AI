import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Display basic statistical information
print("\nSTATISTICAL SUMMARY:")
print(data["Global_active_power"].describe())

# Calculate skewness
skewness = data["Global_active_power"].skew()

print("\nSKEWNESS:", skewness)

# Create histogram
plt.figure(figsize=(10, 5))

plt.hist(data["Global_active_power"], bins=50)

plt.title("Distribution of Global Active Power")
plt.xlabel("Global Active Power")
plt.ylabel("Frequency")

plt.grid(axis="y")
plt.tight_layout()

# Save histogram
plt.savefig("data/processed/power_distribution.png")

plt.show()

print("\nDISTRIBUTION ANALYSIS COMPLETED!")