import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Calculate average electricity consumption for each day
daily_consumption = data.groupby("day_of_week")["Global_active_power"].mean()

# Display results
print("\nAVERAGE ELECTRICITY CONSUMPTION BY DAY:")
print(daily_consumption)

# Identify highest and lowest consumption days
highest_day = daily_consumption.idxmax()
lowest_day = daily_consumption.idxmin()

print("\nHIGHEST CONSUMPTION DAY:", highest_day)
print("LOWEST CONSUMPTION DAY:", lowest_day)
# Compare weekday and weekend consumption

weekday_consumption = data[data["is_weekend"] == 0]["Global_active_power"].mean()

weekend_consumption = data[data["is_weekend"] == 1]["Global_active_power"].mean()

print("\nWEEKDAY AVERAGE CONSUMPTION:", weekday_consumption)
print("WEEKEND AVERAGE CONSUMPTION:", weekend_consumption)

if weekend_consumption > weekday_consumption:
    print("Electricity consumption is higher during weekends.")
else:
    print("Electricity consumption is higher during weekdays.")

# Create visualization
plt.figure(figsize=(10, 6))

plt.bar(daily_consumption.index, daily_consumption.values)

plt.title("Average Electricity Consumption by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Global Active Power")
plt.xticks(
    range(7),
    ["Monday", "Tuesday", "Wednesday", "Thursday",
     "Friday", "Saturday", "Sunday"],
    rotation=45
)

plt.grid(axis="y")
plt.tight_layout()

# Save graph
plt.savefig("data/processed/daily_consumption.png")

# Display graph
plt.show()

print("\nDAILY ANALYSIS COMPLETED SUCCESSFULLY!")