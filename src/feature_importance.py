
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained Random Forest model
model = joblib.load(
    "data/processed/random_forest_model.pkl"
)

# Load training data to obtain feature names
X_train = pd.read_csv(
    "data/processed/X_train.csv"
)

# Extract feature importance
importance = model.feature_importances_

# Create feature importance DataFrame
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
top_features = feature_importance.head(15)

print("\nTOP 15 IMPORTANT FEATURES")
print("=========================")
print(top_features.to_string(index=False))

# Save feature importance results
feature_importance.to_csv(
    "data/processed/feature_importance.csv",
    index=False
)

# Create horizontal bar chart
plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

# Save visualization
plt.savefig(
    "data/processed/feature_importance.png"
)

plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
