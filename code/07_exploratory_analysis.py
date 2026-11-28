
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"
FIGURE_DIR = PROJECT_DIR / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(
    DATA_DIR / "master_dataset_model.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").reset_index(drop=True)

print("CREATING FIVE EDA CHARTS")
print("=" * 60)

# 1. Swiss 10Y yield level
plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["CH_10Y"])
plt.title("Swiss 10-Year Government Bond Yield")
plt.xlabel("Date")
plt.ylabel("Yield (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "01_swiss_10y_yield.png", dpi=300)
plt.close()
print("Chart 1 saved.")

# 2. Daily changes
plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["d_CH_10Y"], linewidth=0.6)
plt.axhline(0, linestyle="--", linewidth=1)
plt.title("Daily Changes in Swiss 10-Year Yield")
plt.xlabel("Date")
plt.ylabel("Change (basis points)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "02_swiss_10y_daily_changes.png", dpi=300)
plt.close()
print("Chart 2 saved.")

# 3. Distribution
plt.figure(figsize=(9, 5))
plt.hist(df["d_CH_10Y"], bins=60, edgecolor="black")
plt.axvline(df["d_CH_10Y"].mean(), linestyle="--", label="Mean")
plt.title("Distribution of Daily Changes in Swiss 10Y Yield")
plt.xlabel("Change (basis points)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "03_distribution_swiss_10y.png", dpi=300)
plt.close()
print("Chart 3 saved.")

# 4. Rolling volatility
df["rolling_volatility"] = df["d_CH_10Y"].rolling(20).std()

plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["rolling_volatility"])
plt.title("20-Day Rolling Volatility of Swiss 10Y Yield Changes")
plt.xlabel("Date")
plt.ylabel("Standard deviation (basis points)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "04_rolling_volatility.png", dpi=300)
plt.close()
print("Chart 4 saved.")

# 5. Correlation matrix
variables = [
    "d_CH_2Y", "d_CH_5Y", "d_CH_10Y",
    "d_DE_2Y", "d_DE_10Y",
    "d_US_2Y", "d_US_10Y",
    "d_VIX", "d_EUR_CHF",
    "d_CH_10Y_next"
]

corr = df[variables].corr()

print("\nCorrelations with d_CH_10Y_next:")
print(corr["Y_next"].sort_values(ascending=False).round(4))

plt.figure(figsize=(11, 8))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")

plt.xticks(range(len(variables)), variables, rotation=45, ha="right")
plt.yticks(range(len(variables)), variables)

plt.title("Correlation Matrix")

for i in range(len(variables)):
    for j in range(len(variables)):
        plt.text(
            j, i,
            f"{corr.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

plt.tight_layout()
plt.savefig(FIGURE_DIR / "05_correlation_matrix.png", dpi=300)
plt.close()
print("Chart 5 saved.")

# Save descriptive statistics
stats = df[variables].describe().T
stats["skewness"] = df[variables].skew()
stats["kurtosis"] = df[variables].kurtosis()
stats.to_csv(DATA_DIR / "descriptive_statistics.csv")

print("\nALL FIVE CHARTS CREATED SUCCESSFULLY.")
print("Folder:", FIGURE_DIR)
