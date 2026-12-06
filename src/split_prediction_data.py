
import pandas as pd

# Load prediction dataset
data = pd.read_csv(
    "data/processed/prediction_dataset.csv"
)

# Separate features and target
X = data.drop("target", axis=1)
y = data["target"]

# Calculate 80% split point
split_index = int(len(data) * 0.80)

# Split chronologically
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Display shapes
print("\nTRAINING DATA SHAPE:")
print(X_train.shape)

print("\nTESTING DATA SHAPE:")
print(X_test.shape)

print("\nTRAINING TARGET SHAPE:")
print(y_train.shape)

print("\nTESTING TARGET SHAPE:")
print(y_test.shape)

# Save datasets
X_train.to_csv(
    "data/processed/X_train.csv", index=False
)

X_test.to_csv(
    "data/processed/X_test.csv", index=False
)

y_train.to_csv(
    "data/processed/y_train.csv", index=False
)

y_test.to_csv(
    "data/processed/y_test.csv", index=False
)

print("\nTRAIN-TEST SPLIT COMPLETED!")
