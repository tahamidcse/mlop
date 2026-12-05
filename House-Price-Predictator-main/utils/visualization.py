import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ====================================================
# Create images folder
# ====================================================
os.makedirs("images", exist_ok=True)

# ====================================================
# Load Dataset
# ====================================================
df = pd.read_csv("dataset/houseprice.csv")

df["Price_in_taka"] = (
    df["Price_in_taka"]
    .astype(str)
    .str.replace(r"[^\d]", "", regex=True)
    .replace("", pd.NA)
)
df["Price_in_taka"] = pd.to_numeric(df["Price_in_taka"], errors="coerce")

print("=" * 60)
print("Bangladesh House Price Dataset Loaded Successfully")
print("=" * 60)

# ====================================================
# HISTOGRAM
# ====================================================
print("\nGenerating Histogram...")

axes = df.hist(
    figsize=(20, 14),
    bins=30,
    edgecolor="black",
    grid=False
)

plt.suptitle(
    "Bangladesh House Price Dataset - Feature Distribution",
    fontsize=22,
    fontweight="bold",
    y=1.02
)

plt.subplots_adjust(
    left=0.06,
    right=0.98,
    bottom=0.06,
    top=0.90,
    hspace=0.45,
    wspace=0.35
)

plt.savefig(
    "images/histogram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Histogram Saved Successfully!")

# ====================================================
# HEATMAP
# ====================================================
print("\nGenerating Correlation Heatmap...")

plt.figure(figsize=(12, 9))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5,
    fmt=".2f"
)

plt.title(
    "Correlation Heatmap",
    fontsize=20,
    fontweight="bold",
    pad=20
)

plt.tight_layout()

plt.savefig(
    "images/heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Heatmap Saved Successfully!")

# ====================================================
# BOX PLOT
# ====================================================
print("\nGenerating Box Plot...")

plt.figure(figsize=(16, 8))

df.boxplot()

plt.xticks(rotation=45)

plt.title(
    "Box Plot of Features",
    fontsize=20,
    fontweight="bold",
    pad=20
)

plt.tight_layout()

plt.savefig(
    "images/boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Box Plot Saved Successfully!")

# ====================================================
# SCATTER PLOT
# ====================================================
print("\nGenerating Scatter Plot...")

plt.figure(figsize=(10, 7))

plt.scatter(
    df["Floor_area"],
    df["Price_in_taka"],
    alpha=0.5
)

plt.xlabel(
    "Floor Area (sq ft)",
    fontsize=12
)

plt.ylabel(
    "House Price (Taka)",
    fontsize=12
)

plt.title(
    "Floor Area vs House Price",
    fontsize=20,
    fontweight="bold",
    pad=20
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "images/scatter.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Scatter Plot Saved Successfully!")

# ====================================================
# CORRELATION MATRIX
# ====================================================
print("\nCorrelation Matrix:\n")

print(df.corr())

print("\n" + "=" * 60)
print("All Graphs Generated Successfully!")
print("=" * 60)