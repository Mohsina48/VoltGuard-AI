import pandas as pd

# Load the dataset
file_path = "data/raw/household_power_consumption.txt"

data = pd.read_csv(
    file_path,
    sep=";",
    na_values=["?"],
    low_memory=False
)

# Display the first 5 rows
print("FIRST FIVE ROWS:")
print(data.head())

# Display the dimensions of the dataset
print("\nDATASET SHAPE:")
print(data.shape)

# Display information about columns
print("\nDATASET INFORMATION:")
data.info()

# Check for missing values
print("\nMISSING VALUES:")
print(data.isna().sum())

# Display statistical information
print("\nSTATISTICAL SUMMARY:")
print(data.describe())
# Convert Date and Time into datetime format

data["datetime"] = pd.to_datetime(
    data["Date"] + " " + data["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

print("\nDATETIME CONVERSION:")
print(data[["Date", "Time", "datetime"]].head())
# Check missing values

print("\nMISSING VALUES:")
print(data.isnull().sum())

# Calculate percentage of missing values
print("\nMISSING VALUES PERCENTAGE:")
print((data.isnull().sum() / len(data)) * 100)
# Check for duplicate rows
print("\nDUPLICATE ROWS:")
print(data.duplicated().sum())
# Display rows containing missing values
print("\nROWS WITH MISSING VALUES:")
print(data[data.isnull().any(axis=1)].head())
# Check missing values again
print("\nMISSING VALUES BEFORE CLEANING:")
print(data.isnull().sum())
# Fill missing values using median
data = data.fillna(data.median(numeric_only=True))

print("\nMISSING VALUES AFTER CLEANING:")
print(data.isnull().sum())
# Save cleaned dataset
data.to_csv("data/processed/cleaned_data.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")