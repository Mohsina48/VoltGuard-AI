import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# Load training and testing data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

# Select numerical columns
numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns

# Create scaler
scaler = StandardScaler()

# Fit only on training data
X_train_scaled = scaler.fit_transform(
    X_train[numeric_columns]
)

# Transform testing data
X_test_scaled = scaler.transform(
    X_test[numeric_columns]
)

# Convert back to DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=numeric_columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=numeric_columns
)

# Save scaled datasets
X_train_scaled.to_csv(
    "data/processed/X_train_scaled.csv",
    index=False
)

X_test_scaled.to_csv(
    "data/processed/X_test_scaled.csv",
    index=False
)

# Save scaler for future predictions
joblib.dump(
    scaler,
    "data/processed/scaler.pkl"
)

print("\nFEATURE SCALING COMPLETED!")

print("\nSCALED TRAINING DATA:")
print(X_train_scaled.head())

print("\nSCALED TESTING DATA:")
print(X_test_scaled.head())

print("\nSCALER SAVED SUCCESSFULLY!")
