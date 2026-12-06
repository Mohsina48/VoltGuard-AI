
import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Select a sample for faster visualization
sample_data = data.sample(n=5000, random_state=42)

# Create subplots
plt.figure(figsize=(15, 5))

# Sub-metering 1
plt.subplot(1, 3, 1)
plt.scatter(
    sample_data["Sub_metering_1"],
    sample_data["Global_active_power"],
    alpha=0.4
)
plt.title("Sub-metering 1 vs Active Power")
plt.xlabel("Sub-metering 1")
plt.ylabel("Global Active Power")
plt.grid()

# Sub-metering 2
plt.subplot(1, 3, 2)
plt.scatter(
    sample_data["Sub_metering_2"],
    sample_data["Global_active_power"],
    alpha=0.4
)
plt.title("Sub-metering 2 vs Active Power")
plt.xlabel("Sub-metering 2")
plt.ylabel("Global Active Power")
plt.grid()

# Sub-metering 3
plt.subplot(1, 3, 3)
plt.scatter(
    sample_data["Sub_metering_3"],
    sample_data["Global_active_power"],
    alpha=0.4
)
plt.title("Sub-metering 3 vs Active Power")
plt.xlabel("Sub-metering 3")
plt.ylabel("Global Active Power")
plt.grid()

plt.tight_layout()

# Save visualization
plt.savefig("data/processed/submetering_analysis.png")

plt.show()

print("\nSUB-METERING ANALYSIS COMPLETED!")
