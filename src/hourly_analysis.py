import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Calculate average electricity consumption for each hour
hourly_consumption = data.groupby("hour")["Global_active_power"].mean()

# Display hourly consumption
print("\nAVERAGE ELECTRICITY CONSUMPTION BY HOUR:")
print(hourly_consumption)

# Identify peak and lowest consumption hours
peak_hour = hourly_consumption.idxmax()
lowest_hour = hourly_consumption.idxmin()

print("\nPEAK CONSUMPTION HOUR:", peak_hour)
print("LOWEST CONSUMPTION HOUR:", lowest_hour)

# Create visualization
plt.figure(figsize=(12, 6))

plt.plot(
    hourly_consumption.index,
    hourly_consumption.values,
    marker="o"
)

plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Global Active Power")
plt.xticks(range(24))
plt.grid(True)

plt.tight_layout()

# Save the graph
plt.savefig("data/processed/hourly_consumption.png")

# Display graph
plt.show()

print("\nHOURLY ANALYSIS COMPLETED SUCCESSFULLY!")