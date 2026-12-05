# ============================================================
# House Price Predictor
# Part 7: Random Forest Regression
# ============================================================

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# Load Dataset
# ============================================================

print("=" * 60)
print("Loading Preprocessed Dataset...")
print("=" * 60)

X_train = pd.read_csv("dataset/X_train_scaled.csv")
X_test = pd.read_csv("dataset/X_test_scaled.csv")
y_train = pd.read_csv("dataset/y_train.csv").squeeze()
y_test = pd.read_csv("dataset/y_test.csv").squeeze()

print("Dataset Loaded Successfully!")

# ============================================================
# Create Random Forest Model
# ============================================================

print("\nCreating Random Forest Model...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    max_depth=15,
    n_jobs=-1
)

# ============================================================
# Train Model
# ============================================================

print("Training Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# ============================================================
# Prediction
# ============================================================

print("\nMaking Predictions...")

y_pred = model.predict(X_test)

# ============================================================
# Evaluation
# ============================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n========== Random Forest Performance ==========")

print(f"Mean Absolute Error (MAE) : {mae:.4f}")
print(f"Mean Squared Error (MSE)  : {mse:.4f}")
print(f"Root Mean Squared Error   : {rmse:.4f}")
print(f"R² Score                  : {r2:.4f}")

# ============================================================
# Save Model
# ============================================================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest.pkl")

print("\nRandom Forest Model Saved Successfully!")

# ============================================================
# Prediction Graph
# ============================================================

os.makedirs("images", exist_ok=True)

plt.figure(figsize=(10,6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.title("Random Forest: Actual vs Predicted")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "images/random_forest_prediction.png",
    dpi=300
)

plt.show()

print("Prediction Graph Saved Successfully!")

# ============================================================
# Feature Importance
# ============================================================

feature_names = X_train.columns

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(10,6))

plt.bar(
    importance["Feature"],
    importance["Importance"]
)

plt.xticks(rotation=45)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig(
    "images/feature_importance.png",
    dpi=300
)

plt.show()

print("Feature Importance Graph Saved Successfully!")

print("\n" + "=" * 60)
print("RANDOM FOREST MODEL COMPLETED SUCCESSFULLY")
print("=" * 60)