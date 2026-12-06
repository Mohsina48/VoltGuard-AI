
import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Calculate quartiles
Q1 = data["Global_active_power"].quantile(0.25)
Q3 = data["Global_active_power"].quantile(0.75)

# Calculate IQR and upper limit
IQR = Q3 - Q1
upper_limit = Q3 + 1.5 * IQR

# Separate normal readings and outliers
normal = data[data["Global_active_power"] <= upper_limit]
outliers = data[data["Global_active_power"] > upper_limit]

# Create visualization
plt.figure(figsize=(12, 6))

plt.scatter(
    normal.index[::100],
    normal["Global_active_power"].iloc[::100],
    color="blue",
    s=5,
    label="Normal Readings"
)

plt.scatter(
    outliers.index[::20],
    outliers["Global_active_power"].iloc[::20],
    color="red",
    s=8,
    label="Potential Outliers"
)

plt.axhline(
    y=upper_limit,
    color="green",
    linestyle="--",
    label="Upper Outlier Limit"
)

plt.title("Electricity Consumption Outlier Visualization")
plt.xlabel("Observation Index")
plt.ylabel("Global Active Power")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save visualization
plt.savefig("data/processed/outlier_visualization.png")

# Display visualization
plt.show()

print("NORMAL READINGS:", len(normal))
print("POTENTIAL OUTLIERS:", len(outliers))
print("\nOUTLIER VISUALIZATION COMPLETED!")
