
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load training and testing datasets
X_train = pd.read_csv(
    "data/processed/X_train.csv"
)

X_test = pd.read_csv(
    "data/processed/X_test.csv"
)

y_train = pd.read_csv(
    "data/processed/y_train.csv"
).squeeze("columns")

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze("columns")

# Use a sample of training data
X_sample = X_train.sample(
    n=200000,
    random_state=42
)

y_sample = y_train.loc[X_sample.index]

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTRAINING RANDOM FOREST MODEL...")

model.fit(X_sample, y_sample)

# Predict electricity consumption
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)

# Display results
print("\nRANDOM FOREST RESULTS")
print("---------------------")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 SCORE:", r2)

# Save trained model
joblib.dump(
    model,
    "data/processed/random_forest_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY!")

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual": y_test.iloc[:10].values,
    "Predicted": predictions[:10]
})

print("\nACTUAL VS PREDICTED:")
print(results)

print("\nRANDOM FOREST TRAINING COMPLETED!")
