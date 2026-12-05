# ============================================================
# House Price Predictor
# Part 9: Prediction System
# ============================================================

import joblib
import pandas as pd

# ============================================================
# Load Model & Scaler
# ============================================================

print("=" * 60)
print("Loading Model...")
print("=" * 60)

model = joblib.load("models/random_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

print("Model Loaded Successfully!")

# ============================================================
# User Input
# ============================================================

print("\nEnter House Information\n")

Bedrooms = float(input("Bedrooms: "))
Bathrooms = float(input("Bathrooms: "))
Floor_no = float(input("Floor Number: "))
Floor_area = float(input("Floor Area (sq ft): "))

# ============================================================
# Create DataFrame
# ============================================================

data = pd.DataFrame([[
    Bedrooms,
    Bathrooms,
    Floor_no,
    Floor_area
]], columns=[
    "Bedrooms",
    "Bathrooms",
    "Floor_no",
    "Floor_area"
])

# ============================================================
# Scaling
# ============================================================

scaled_data = scaler.transform(data)

# ============================================================
# Prediction
# ============================================================

prediction = model.predict(scaled_data)

print("\n" + "=" * 60)
print(f"Predicted House Price : {prediction[0]:.4f}")
print("=" * 60)