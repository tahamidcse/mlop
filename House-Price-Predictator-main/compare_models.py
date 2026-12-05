# ============================================================
# House Price Predictor
# Part 8: Model Comparison
# ============================================================

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# Create folders
# ============================================================

os.makedirs("results", exist_ok=True)
os.makedirs("images", exist_ok=True)

# ============================================================
# Load Dataset
# ============================================================

X_test = pd.read_csv("dataset/X_test_scaled.csv")
y_test = pd.read_csv("dataset/y_test.csv").squeeze()

# ============================================================
# Load Models
# ============================================================

linear = joblib.load("models/linear_regression.pkl")
tree = joblib.load("models/decision_tree.pkl")
forest = joblib.load("models/random_forest.pkl")

# ============================================================
# Evaluation Function
# ============================================================

def evaluate(model, name):

    prediction = model.predict(X_test)

    mae = mean_absolute_error(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, prediction)

    return [name, mae, mse, rmse, r2]

# ============================================================
# Compare Models
# ============================================================

results = []

results.append(evaluate(linear, "Linear Regression"))
results.append(evaluate(tree, "Decision Tree"))
results.append(evaluate(forest, "Random Forest"))

comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "MAE",
        "MSE",
        "RMSE",
        "R2 Score"
    ]
)

print("\n========== MODEL COMPARISON ==========\n")

print(comparison)

# ============================================================
# Save CSV
# ============================================================

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nComparison CSV Saved Successfully!")

# ============================================================
# Best Model
# ============================================================

best = comparison.loc[
    comparison["R2 Score"].idxmax()
]

print("\nBest Model")

print(best)

# ============================================================
# R2 Comparison Graph
# ============================================================

plt.figure(figsize=(8,6))

plt.bar(
    comparison["Model"],
    comparison["R2 Score"]
)

plt.title("Model Comparison (R2 Score)")
plt.ylabel("R2 Score")
plt.xticks(rotation=10)

plt.tight_layout()

plt.savefig(
    "images/model_comparison.png",
    dpi=300
)

plt.show()

print("\nGraph Saved Successfully!")

print("\n" + "="*60)
print("MODEL COMPARISON COMPLETED SUCCESSFULLY")
print("="*60)