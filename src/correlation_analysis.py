import pandas as pd
import matplotlib.pyplot as plt

# Load feature-engineered dataset
data = pd.read_csv("data/processed/feature_engineered_data.csv")

# Select numerical columns
numerical_data = data.select_dtypes(include="number")

# Calculate correlation matrix
correlation_matrix = numerical_data.corr()

# Display correlation matrix
print("CORRELATION MATRIX:")
print(correlation_matrix)

# Correlation with Global Active Power
print("\nCORRELATION WITH GLOBAL ACTIVE POWER:")
print(correlation_matrix["Global_active_power"].sort_values(ascending=False))

# Create heatmap
plt.figure(figsize=(14, 10))

plt.imshow(correlation_matrix, cmap="coolwarm", interpolation="nearest")

plt.colorbar(label="Correlation Coefficient")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("Correlation Heatmap of Electricity Consumption Features")

plt.tight_layout()

# Save heatmap
plt.savefig("data/processed/correlation_heatmap.png")

# Display heatmap
plt.show()

print("\nCORRELATION ANALYSIS COMPLETED SUCCESSFULLY!")