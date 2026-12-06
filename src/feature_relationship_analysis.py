
import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Select a sample to make visualization faster
sample_data = data.sample(n=5000, random_state=42)

# Create scatter plots
plt.figure(figsize=(15, 5))

# Active Power vs Global Intensity
plt.subplot(1, 2, 1)
plt.scatter(
    sample_data["Global_intensity"],
    sample_data["Global_active_power"],
    alpha=0.4
)
plt.title("Active Power vs Global Intensity")
plt.xlabel("Global Intensity")
plt.ylabel("Global Active Power")
plt.grid()

# Active Power vs Voltage
plt.subplot(1, 2, 2)
plt.scatter(
    sample_data["Voltage"],
    sample_data["Global_active_power"],
    alpha=0.4
)
plt.title("Active Power vs Voltage")
plt.xlabel("Voltage")
plt.ylabel("Global Active Power")
plt.grid()

plt.tight_layout()

# Save visualization
plt.savefig("data/processed/feature_relationships.png")

plt.show()

print("\nFEATURE RELATIONSHIP ANALYSIS COMPLETED!")
