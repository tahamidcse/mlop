"""
California Housing — TensorFlow Pipeline
========================================
Follows the 18-task schedule: inspection → cleaning → EDA → scaling →
modeling (LinReg, DT, Ridge, XGB, LGBM, Ensemble) → evaluation → interpretation.
"""

# ============================================================
# 0. Imports & configuration
# ============================================================
import os, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

# Optional libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import tensorflow_decision_forests as tfdf
    HAS_TFDF = True
except ImportError:
    HAS_TFDF = False
    print("ℹ  tensorflow_decision_forests not installed — will use sklearn DecisionTree.")

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 1.1 Data inspection
# ============================================================
housing = fetch_california_housing(as_frame=True)
df = housing.frame.copy()
df.rename(columns={"MedHouseVal": "MedHouseVal"}, inplace=True)

print("=" * 60)
print("1.1 DATA INSPECTION")
print("=" * 60)
print(f"Shape           : {df.shape}")
print(f"Missing values  : {df.isna().sum().sum()}")
print(f"Dtypes          :\n{df.dtypes}")
print(f"\nDescriptive stats:\n{df.describe().T.round(2)}")


# ============================================================
# 1.2 Remove unwanted variables
# ============================================================
print("\n" + "=" * 60)
print("1.2 REMOVE UNWANTED VARIABLES")
print("=" * 60)
# California Housing is already clean; no Id, no constant columns.
# We only drop nothing here but document the check.
constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
print(f"Constant columns : {constant_cols or 'None'}")
df = df.drop(columns=constant_cols)


# ============================================================
# 1.3 Null / inappropriate values treatment
# ============================================================
print("\n" + "=" * 60)
print("1.3 NULL / INAPPROPRIATE VALUES")
print("=" * 60)
# The CA Housing dataset has capped values (e.g., AveOccup=1243.33, AveRooms=141).
# We clip extreme values using 99.5th percentile.
Q = df.quantile(0.995)
for col in ["AveRooms", "AveBedrms", "AveOccup", "Population"]:
    n_before = (df[col] > Q[col]).sum()
    df[col] = df[col].clip(upper=Q[col])
    print(f"  Clipped {n_before:>3} extreme values in {col} at {Q[col]:.2f}")


# ============================================================
# 1.4 Feature generation & transformation
# ============================================================
print("\n" + "=" * 60)
print("1.4 FEATURE GENERATION & TRANSFORMATION")
print("=" * 60)
df["RoomsPerHousehold"]   = df["AveRooms"]   / df["AveOccup"]
df["BedroomsRatio"]       = df["AveBedrms"]  / df["AveRooms"]
df["PopulationPerHH"]     = df["Population"] / df["AveOccup"]
print("Added: RoomsPerHousehold, BedroomsRatio, PopulationPerHH")

# Log-transform the target (reduces skew)
y_log = np.log1p(df["MedHouseVal"])
X     = df.drop(columns=["MedHouseVal"])
print(f"Target log-transformed: original skew={df['MedHouseVal'].skew():.2f} → log skew={y_log.skew():.2f}")


# ============================================================
# 1.5 Outlier treatment
# ============================================================
print("\n" + "=" * 60)
print("1.5 OUTLIER TREATMENT (IQR clipping)")
print("=" * 60)
for col in ["RoomsPerHousehold", "BedroomsRatio", "PopulationPerHH"]:
    q1, q3 = X[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    n_out = ((X[col] < lo) | (X[col] > hi)).sum()
    X[col] = X[col].clip(lo, hi)
    print(f"  {col:<22}: {n_out:>4} outliers clipped")


# ============================================================
# 2.1 Univariate analysis
# ============================================================
print("\n" + "=" * 60)
print("2.1 UNIVARIATE ANALYSIS")
print("=" * 60)
fig, axes = plt.subplots(3, 4, figsize=(16, 9))
axes = axes.ravel()
for i, col in enumerate(X.columns):
    axes[i].hist(X[col], bins=40, color="#2E86AB", edgecolor="black", alpha=0.8)
    axes[i].set_title(f"{col}\nskew={X[col].skew():.2f}", fontsize=9)
    axes[i].tick_params(labelsize=7)
axes[-1].hist(df["MedHouseVal"], bins=40, color="#C0392B", edgecolor="black", alpha=0.8)
axes[-1].set_title(f"MedHouseVal\nskew={df['MedHouseVal'].skew():.2f}", fontsize=9)
plt.suptitle("2.1 — Univariate distributions", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("01_univariate.png", dpi=150, bbox_inches="tight")
plt.close()


# ============================================================
# 2.2 Bivariate analysis (numerical)
# ============================================================
print("\n" + "=" * 60)
print("2.2 BIVARIATE ANALYSIS (NUMERICAL)")
print("=" * 60)
corr = df.corr(numeric_only=True)
print(corr["MedHouseVal"].sort_values(ascending=False).round(3))

plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, cbar_kws={"shrink": 0.75}, annot_kws={"size": 7})
plt.title("2.2 — Correlation heatmap", fontweight="bold")
plt.tight_layout()
plt.savefig("02_correlation.png", dpi=150, bbox_inches="tight")
plt.close()

# Scatter MedInc vs target
plt.figure(figsize=(7, 5))
plt.scatter(df["MedInc"], df["MedHouseVal"], alpha=0.2, s=6, color="#8E44AD")
plt.xlabel("Median Income"); plt.ylabel("Median House Value")
plt.title("2.2 — MedInc vs. MedHouseVal (strongest signal)", fontweight="bold")
plt.tight_layout()
plt.savefig("03_medinc_vs_price.png", dpi=150, bbox_inches="tight")
plt.close()


# ============================================================
# 2.3 Bivariate analysis (categorical) — adapted: binned MedInc
# ============================================================
print("\n" + "=" * 60)
print("2.3 BIVARIATE (CATEGORICAL) — binned MedInc vs target")
print("=" * 60)
df["IncBin"] = pd.qcut(df["MedInc"], q=5, labels=["Q1","Q2","Q3","Q4","Q5"])
print(df.groupby("IncBin")["MedHouseVal"].agg(["mean","median","count"]).round(3))

plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="IncBin", y="MedHouseVal", palette="viridis")
plt.title("2.3 — Median House Value by Income Quintile", fontweight="bold")
plt.tight_layout()
plt.savefig("04_income_quintile.png", dpi=150, bbox_inches="tight")
plt.close()


# ============================================================
# 3.1 Scaling of features
# ============================================================
print("\n" + "=" * 60)
print("3.1 FEATURE SCALING")
print("=" * 60)
num_cols = X.select_dtypes(include=np.number).columns.tolist()
preprocessor = ColumnTransformer([("num", StandardScaler(), num_cols)])

X_tr_full, X_te_full, y_tr_full, y_te_full = train_test_split(
    X, y_log, test_size=0.2, random_state=SEED
)
X_tr = preprocessor.fit_transform(X_tr_full)
X_te = preprocessor.transform(X_te_full)
print(f"Train : {X_tr.shape}   Test : {X_te.shape}")


# ============================================================
# Helper
# ============================================================
results = {}   # name -> {"rmse","mae","r2","pred"}

def evaluate(name, y_true, y_pred_log):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred_log))
    mae  = mean_absolute_error(y_true, y_pred_log)
    r2   = r2_score(y_true, y_pred_log)
    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2, "pred": y_pred_log}
    print(f"  {name:<22} RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")


def build_keras_model(input_dim, l2=0.0):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(1, kernel_regularizer=regularizers.l2(l2) if l2 else None),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


# ============================================================
# 4.1 Linear Regression (Keras)
# ============================================================
print("\n" + "=" * 60)
print("4.1 LINEAR REGRESSION (Keras Dense)")
print("=" * 60)
lin = build_keras_model(X_tr.shape[1], l2=0.0)
lin.fit(X_tr, y_tr_full, epochs=60, batch_size=64, verbose=0,
        validation_split=0.1,
        callbacks=[callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
evaluate("LinearRegression", y_te_full, lin.predict(X_te, verbose=0).ravel())


# ============================================================
# 4.2 Decision Tree (TF-DF preferred)
# ============================================================
print("\n" + "=" * 60)
print("4.2 DECISION TREE")
print("=" * 60)
if HAS_TFDF:
    # TF-DF Random Forest approximates a decision tree ensemble
    train_df = pd.DataFrame(X_tr, columns=num_cols)
    train_df["target"] = y_tr_full.values
    test_df  = pd.DataFrame(X_te, columns=num_cols)
    test_df["target"] = y_te_full.values
    dt_tf = tfdf.keras.RandomForestModel(num_trees=100, task=tfdf.keras.Task.REGRESSION)
    dt_tf.compile(metrics=["mse"])
    dt_tf.fit(tfdf.keras.pd_dataframe_to_tf_dataset(train_df, label="target"), verbose=0)
    pred_dt = dt_tf.predict(tfdf.keras.pd_dataframe_to_tf_dataset(test_df, label="target"), verbose=0).ravel()
    evaluate("DecisionTree(TF-DF)", y_te_full, pred_dt)
else:
    dt = DecisionTreeRegressor(max_depth=12, random_state=SEED)
    dt.fit(X_tr, y_tr_full)
    evaluate("DecisionTree(sklearn)", y_te_full, dt.predict(X_te))


# ============================================================
# 4.3 Ridge Regression (Keras + L2)
# ============================================================
print("\n" + "=" * 60)
print("4.3 RIDGE REGRESSION (Keras + L2)")
print("=" * 60)
ridge = build_keras_model(X_tr.shape[1], l2=1e-3)
ridge.fit(X_tr, y_tr_full, epochs=60, batch_size=64, verbose=0,
          validation_split=0.1,
          callbacks=[callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
evaluate("RidgeRegression", y_te_full, ridge.predict(X_te, verbose=0).ravel())


# ============================================================
# 4.4 XGBoost Regressor
# ============================================================
print("\n" + "=" * 60)
print("4.4 XGBOOST REGRESSOR")
print("=" * 60)
if HAS_XGB:
    xgb_model = xgb.XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
    )
    xgb_model.fit(X_tr, y_tr_full)
    evaluate("XGBoost", y_te_full, xgb_model.predict(X_te))
else:
    print("  ⚠ xgboost not installed — skipping (pip install xgboost)")


# ============================================================
# 4.5 LightGBM Regressor
# ============================================================
print("\n" + "=" * 60)
print("4.5 LIGHTGBM REGRESSOR")
print("=" * 60)
if HAS_LGB:
    lgb_model = lgb.LGBMRegressor(
        n_estimators=800, learning_rate=0.05, num_leaves=63,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    lgb_model.fit(X_tr, y_tr_full)
    evaluate("LightGBM", y_te_full, lgb_model.predict(X_te))
else:
    print("  ⚠ lightgbm not installed — skipping (pip install lightgbm)")


# ============================================================
# 4.6 Ensemble modeling (Keras stacking meta-learner)
# ============================================================
print("\n" + "=" * 60)
print("4.6 ENSEMBLE MODELING (Keras stacking)")
print("=" * 60)

# Collect base-model predictions on train/val
base_names = [n for n in results.keys()]
pred_tr_list = []
pred_te_list = []

# Linear
pred_tr_list.append(lin.predict(X_tr, verbose=0).ravel())
pred_te_list.append(results["LinearRegression"]["pred"])

# Ridge
pred_tr_list.append(ridge.predict(X_tr, verbose=0).ravel())
pred_te_list.append(results["RidgeRegression"]["pred"])

# Trees
if HAS_XGB:
    pred_tr_list.append(xgb_model.predict(X_tr))
    pred_te_list.append(results["XGBoost"]["pred"])
if HAS_LGB:
    pred_tr_list.append(lgb_model.predict(X_tr))
    pred_te_list.append(results["LightGBM"]["pred"])

# Stack as features
Z_tr = np.column_stack(pred_tr_list)
Z_te = np.column_stack(pred_te_list)

meta = keras.Sequential([
    layers.Input(shape=(Z_tr.shape[1],)),
    layers.Dense(8, activation="relu"),
    layers.Dense(1),
])
meta.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
meta.fit(Z_tr, y_tr_full, epochs=200, batch_size=64, verbose=0,
         validation_split=0.15,
         callbacks=[callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
evaluate("Ensemble(Keras-stack)", y_te_full, meta.predict(Z_te, verbose=0).ravel())


# ============================================================
# 5.1 Model comparisons
# ============================================================
print("\n" + "=" * 60)
print("5.1 MODEL COMPARISONS")
print("=" * 60)
comp_df = pd.DataFrame({k: {m: v for m, v in r.items() if m != "pred"} for k, r in results.items()}).T
comp_df = comp_df.sort_values("RMSE")
print(comp_df.round(4))
comp_df.to_csv("model_comparison.csv")

# Bar chart
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
    comp_df[metric].plot.barh(ax=ax, color="#2E86AB", edgecolor="black")
    ax.set_title(metric, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle=":", alpha=0.5)
plt.suptitle("5.1 — Model comparison", fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("05_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()


# ============================================================
# 5.2 Feature importance (permutation on best sklearn-like model)
# ============================================================
print("\n" + "=" * 60)
print("5.2 FEATURE IMPORTANCE")
print("=" * 60)
best_model_name = comp_df.index[0]
print(f"Best model: {best_model_name}")

if best_model_name in ("XGBoost", "LightGBM", "DecisionTree(sklearn)"):
    best_sk_model = {"XGBoost": xgb_model if HAS_XGB else None,
                     "LightGBM": lgb_model if HAS_LGB else None,
                     "DecisionTree(sklearn)": dt if not HAS_TFDF else None}[best_model_name]
    if best_sk_model is not None and hasattr(best_sk_model, "feature_importances_"):
        imp = pd.Series(best_sk_model.feature_importances_, index=num_cols).sort_values()
        plt.figure(figsize=(7, 5))
        imp.plot.barh(color="#8E44AD", edgecolor="black")
        plt.title(f"5.2 — Native feature importance ({best_model_name})", fontweight="bold")
        plt.tight_layout()
        plt.savefig("06_feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(imp.sort_values(ascending=False).round(4))


# ============================================================
# 5.3 Model interpretation (PDP + residuals)
# ============================================================
print("\n" + "=" * 60)
print("5.3 MODEL INTERPRETATION (PDP + residuals)")
print("=" * 60)

# PDP on the best tree model (if available)
if HAS_LGB or HAS_XGB:
    model_for_pdp = lgb_model if HAS_LGB else xgb_model
    X_pdp = pd.DataFrame(X_te, columns=num_cols)
    try:
        fig, ax = plt.subplots(figsize=(10, 4))
        PartialDependenceDisplay.from_estimator(
            model_for_pdp, X_pdp,
            features=["MedInc", "AveRooms", "HouseAge", "Latitude"],
            ax=ax, grid_resolution=25,
        )
        plt.suptitle("5.3 — Partial Dependence Plots", fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig("07_pdp.png", dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"  PDP skipped: {e}")

# Residuals of best model
best_pred = results[best_model_name]["pred"]
residuals = y_te_full.values - best_pred
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(best_pred, residuals, alpha=0.3, s=8, color="#C0392B")
axes[0].axhline(0, color="black", linestyle="--")
axes[0].set_xlabel("Predicted (log)"); axes[0].set_ylabel("Residual")
axes[0].set_title("Residual plot")
axes[1].hist(residuals, bins=50, color="#27AE60", edgecolor="black", alpha=0.8)
axes[1].set_title("Residual distribution")
plt.suptitle(f"5.3 — Residual analysis ({best_model_name})", fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("08_residuals.png", dpi=150, bbox_inches="tight")
plt.close()


# ============================================================
# Final summary
# ============================================================
print("\n" + "=" * 60)
print("FINAL SUMMARY — Best model:", best_model_name)
print("=" * 60)
print(comp_df.round(4).to_string())
print("\n✓ Artifacts saved:")
for f in ["01_univariate.png","02_correlation.png","03_medinc_vs_price.png",
          "04_income_quintile.png","05_model_comparison.png","06_feature_importance.png",
          "07_pdp.png","08_residuals.png","model_comparison.csv"]:
    if os.path.exists(f):
        print(f"   • {f}")
