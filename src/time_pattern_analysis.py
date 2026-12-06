
import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Calculate average consumption by hour
hourly_consumption = data.groupby("hour")["Global_active_power"].mean()

# Display hourly consumption
print("\nAVERAGE ELECTRICITY CONSUMPTION BY HOUR:")
print(hourly_consumption)

# Find peak and lowest consumption hours
peak_hour = hourly_consumption.idxmax()
lowest_hour = hourly_consumption.idxmin()

print("\nPEAK CONSUMPTION HOUR:", peak_hour)
print("LOWEST CONSUMPTION HOUR:", lowest_hour)

# Create hourly visualization
plt.figure(figsize=(12, 5))

plt.plot(
    hourly_consumption.index,
    hourly_consumption.values,
    marker="o"
)

plt.title("Electricity Consumption Throughout the Day")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Global Active Power")
plt.xticks(range(24))
plt.grid()

plt.tight_layout()

# Save visualization
plt.savefig("data/processed/time_pattern_analysis.png")

plt.show()

print("\nTIME PATTERN ANALYSIS COMPLETED!")
