import pandas as pd

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Display dataset information
print("FINAL DATASET SHAPE:")
print(data.shape)

print("\nCOLUMN NAMES:")
print(data.columns)

print("\nMISSING VALUES:")
print(data.isnull().sum())

print("\nDATASET PREVIEW:")
print(data.head())

print("\nFEATURE ENGINEERING VERIFIED!")