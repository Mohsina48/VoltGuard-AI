
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

# Load trained Random Forest model
model = joblib.load(
    "data/processed/random_forest_model.pkl"
)

# Load testing data
X_test = pd.read_csv(
    "data/processed/X_test.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze("columns")

# Generate predictions
predictions = model.predict(X_test)

# Calculate residuals
residuals = y_test.to_numpy() - predictions

# Create output directory
os.makedirs("data/processed", exist_ok=True)


# 1. ACTUAL VS PREDICTED
plt.figure(figsize=(12, 5))

plt.plot(
    y_test.to_numpy()[:500],
    label="Actual",
    alpha=0.8
)

plt.plot(
    predictions[:500],
    label="Predicted",
    alpha=0.8
)

plt.title("Actual vs Predicted Electricity Consumption")
plt.xlabel("Observation")
plt.ylabel("Global Active Power")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/processed/actual_vs_predicted.png"
)

plt.show()


# 2. PREDICTION SCATTER PLOT
plt.figure(figsize=(7, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.3
)

minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    color="red",
    label="Perfect Prediction"
)

plt.title("Actual vs Predicted Scatter Plot")
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/processed/prediction_scatter.png"
)

plt.show()


# 3. RESIDUAL DISTRIBUTION
plt.figure(figsize=(9, 5))

plt.hist(
    residuals,
    bins=50,
    edgecolor="black"
)

plt.axvline(
    0,
    color="red",
    linestyle="--",
    label="Zero Error"
)

plt.title("Residual Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/processed/residual_distribution.png"
)

plt.show()


# SAVE PREDICTIONS
results = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": predictions,
    "Residual": residuals
})

results.to_csv(
    "data/processed/prediction_results.csv",
    index=False
)

print("\nPREDICTION VISUALIZATION COMPLETED!")
print("Predictions:", len(predictions))
print("Mean Absolute Error:", np.mean(np.abs(residuals)))
print("Mean Residual:", np.mean(residuals))
