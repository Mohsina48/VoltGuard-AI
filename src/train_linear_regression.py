
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load scaled training and testing data
X_train = pd.read_csv(
    "data/processed/X_train_scaled.csv"
)

X_test = pd.read_csv(
    "data/processed/X_test_scaled.csv"
)

# Load target values
y_train = pd.read_csv(
    "data/processed/y_train.csv"
).squeeze("columns")

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze("columns")

# Create Linear Regression model
model = LinearRegression()

# Train the model
print("\nTRAINING LINEAR REGRESSION MODEL...")

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)

# Display results
print("\nLINEAR REGRESSION RESULTS")
print("-------------------------")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 SCORE:", r2)

# Save trained model
joblib.dump(
    model,
    "data/processed/linear_regression_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY!")

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual": y_test.iloc[:10].values,
    "Predicted": predictions[:10]
})

print("\nACTUAL VS PREDICTED:")
print(results)

print("\nLINEAR REGRESSION TRAINING COMPLETED!")
