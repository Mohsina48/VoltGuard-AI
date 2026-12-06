
import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Create box plot of electricity consumption
plt.figure(figsize=(10, 5))

plt.boxplot(data["Global_active_power"])

plt.title("Box Plot of Electricity Consumption")
plt.ylabel("Global Active Power")

plt.grid(axis="y")
plt.tight_layout()

# Save box plot
plt.savefig("data/processed/power_boxplot.png")

# Display box plot
plt.show()

print("\nBOX PLOT ANALYSIS COMPLETED!")
