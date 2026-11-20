import pandas as pd

# Load the cleaned dataset
data = pd.read_csv("data/processed/cleaned_data.csv")

# Display first five rows
print("CLEANED DATASET:")
print(data.head())

# Display dataset shape
print("\nDATASET SHAPE:")
print(data.shape)

# Check missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# Check column names
print("\nCOLUMN NAMES:")
print(data.columns)