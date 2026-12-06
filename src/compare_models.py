
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load test datasets
X_test = pd.read_csv("data/processed/X_test.csv")
X_test_scaled = pd.read_csv("data/processed/X_test_scaled.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze("columns")

# Load trained models
linear_model = joblib.load(
    "data/processed/linear_regression_model.pkl"
)

forest_model = joblib.load(
    "data/processed/random_forest_model.pkl"
)

# Generate predictions
linear_predictions = linear_model.predict(X_test_scaled)
forest_predictions = forest_model.predict(X_test)

# Calculate evaluation metrics
results = {
    "Model": ["Linear Regression", "Random Forest"],

    "MAE": [
        mean_absolute_error(y_test, linear_predictions),
        mean_absolute_error(y_test, forest_predictions)
    ],

    "MSE": [
        mean_squared_error(y_test, linear_predictions),
        mean_squared_error(y_test, forest_predictions)
    ],

    "RMSE": [
        np.sqrt(mean_squared_error(y_test, linear_predictions)),
        np.sqrt(mean_squared_error(y_test, forest_predictions))
    ],

    "R2 Score": [
        r2_score(y_test, linear_predictions),
        r2_score(y_test, forest_predictions)
    ]
}

comparison = pd.DataFrame(results)

# Display comparison
print("\nMODEL PERFORMANCE COMPARISON")
print("============================")
print(comparison.to_string(index=False))

# Save comparison results
comparison.to_csv(
    "data/processed/model_comparison.csv",
    index=False
)

# Visualize comparison
metrics = ["MAE", "MSE", "RMSE", "R2 Score"]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, metric in zip(axes.flatten(), metrics):

    ax.bar(
        comparison["Model"],
        comparison[metric]
    )

    ax.set_title(metric)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)

    ax.tick_params(axis="x", rotation=10)

plt.suptitle("Linear Regression vs Random Forest")

plt.tight_layout()

plt.savefig(
    "data/processed/model_comparison.png"
)

plt.show()

# Identify best model by R2
best_model = comparison.loc[
    comparison["R2 Score"].idxmax(),
    "Model"
]

print("\nBEST PERFORMING MODEL:", best_model)

print("\nMODEL COMPARISON COMPLETED!")
