import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

print("DATASET LOADED SUCCESSFULLY")

# Dataset information
print("\nDATASET SHAPE:")
print(data.shape)

print("\nCOLUMN NAMES:")
print(data.columns)

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(data.describe())

# Electricity consumption distribution
plt.figure(figsize=(10, 5))

plt.hist(data["Global_active_power"], bins=50)

plt.title("Distribution of Electricity Consumption")
plt.xlabel("Global Active Power")
plt.ylabel("Frequency")

plt.show()