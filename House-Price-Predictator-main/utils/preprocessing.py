# ============================================================
# House Price Predictor
# Part 4: Data Preprocessing
# ============================================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# Create Models Folder
# ============================================================

os.makedirs("models", exist_ok=True)

# ============================================================
# Load Dataset
# ============================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

df = pd.read_csv("dataset/houseprice.csv")

# The price is stored as formatted text (for example, "৳39,000,000").
df["Price_in_taka"] = (
    df["Price_in_taka"]
    .astype(str)
    .str.replace(r"[^\d]", "", regex=True)
    .replace("", pd.NA)
)
df["Price_in_taka"] = pd.to_numeric(df["Price_in_taka"], errors="coerce")
df = df.dropna(subset=["Price_in_taka"])

print("\nDataset Loaded Successfully!")

# ============================================================
# Display Dataset Information
# ============================================================

print("\nDataset Shape :", df.shape)

print("\nFirst 5 Rows")
print(df.head())

# ============================================================
# Feature Selection
# ============================================================

print("\nSelecting Features and Target...")

feature_columns = [
    "Bedrooms",
    "Bathrooms",
    "Floor_no",
    "Floor_area",
]

X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
y = df["Price_in_taka"]

valid_rows = X.notna().all(axis=1) & y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

print("\nFeatures (X)")
print(X.head())

print("\nTarget (y)")
print(y.head())

print("\nFeature Shape :", X.shape)
print("Target Shape  :", y.shape)

# ============================================================
# Train Test Split
# ============================================================

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTrain-Test Split Completed!")

print("\nTraining Data")

print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print("\nTesting Data")

print("X_test :", X_test.shape)
print("y_test :", y_test.shape)

# ============================================================
# Feature Scaling
# ============================================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("Feature Scaling Completed!")

# ============================================================
# Save Scaler
# ============================================================

joblib.dump(scaler, "models/scaler.pkl")

print("\nScaler Saved Successfully!")

# ============================================================
# Save Scaled Dataset
# ============================================================

os.makedirs("dataset", exist_ok=True)

pd.DataFrame(X_train_scaled).to_csv(
    "dataset/X_train_scaled.csv",
    index=False
)

pd.DataFrame(X_test_scaled).to_csv(
    "dataset/X_test_scaled.csv",
    index=False
)

y_train.to_csv(
    "dataset/y_train.csv",
    index=False
)

y_test.to_csv(
    "dataset/y_test.csv",
    index=False
)

print("Scaled Dataset Saved Successfully!")

# ============================================================
# Final Message
# ============================================================

print("\n" + "=" * 60)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nFiles Created Successfully:")

print("✔ models/scaler.pkl")
print("✔ dataset/X_train_scaled.csv")
print("✔ dataset/X_test_scaled.csv")
print("✔ dataset/y_train.csv")
print("✔ dataset/y_test.csv")

print("\nProject Ready For Model Training!")