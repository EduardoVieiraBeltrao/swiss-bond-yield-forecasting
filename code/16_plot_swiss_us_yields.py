
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"
RAW_DIR = BASE_DIR / "Raw"

OUTPUT_DIR = DATA_DIR / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# LOAD EXISTING DATA
# ============================================================

swiss = pd.read_csv(DATA_DIR / "swiss_yields_daily.csv")
us = pd.read_csv(DATA_DIR / "us_treasury_daily.csv")

swiss["date"] = pd.to_datetime(swiss["date"])
us["date"] = pd.to_datetime(us["date"])

# Inspect columns if needed
print("Swiss columns:", swiss.columns.tolist())
print("US columns:", us.columns.tolist())

# ============================================================
# MERGE DATA
# ============================================================

# Expected columns:
# Swiss: date, CH_2Y, CH_5Y, CH_10Y
# US: date, US_2Y, US_10Y

data = pd.merge(
    swiss[["date", "CH_2Y", "CH_10Y"]],
    us[["date", "US_2Y", "US_10Y"]],
    on="date",
    how="inner"
)

data = data.sort_values("date")

# Focus on the test period
data = data[
    (data["date"] >= "2022-01-01") &
    (data["date"] <= "2026-10-31")
].copy()

print("\nMerged observations:", len(data))
print("Period:", data["date"].min(), "to", data["date"].max())

# ============================================================
# PLOT 1: TWO-YEAR GOVERNMENT BOND YIELDS
# ============================================================

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    data["date"],
    data["CH_2Y"],
    label="Switzerland 2Y",
    linewidth=1.3
)

ax.plot(
    data["date"],
    data["US_2Y"],
    label="United States 2Y",
    linewidth=1.3
)

ax.set_title("Two-Year Government Bond Yields: Switzerland vs United States")
ax.set_xlabel("Date")
ax.set_ylabel("Yield (%)")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "09_swiss_us_2y_yields.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# PLOT 2: TEN-YEAR GOVERNMENT BOND YIELDS
# ============================================================

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    data["date"],
    data["CH_10Y"],
    label="Switzerland 10Y",
    linewidth=1.3
)

ax.plot(
    data["date"],
    data["US_10Y"],
    label="United States 10Y",
    linewidth=1.3
)

ax.set_title("Ten-Year Government Bond Yields: Switzerland vs United States")
ax.set_xlabel("Date")
ax.set_ylabel("Yield (%)")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "10_swiss_us_10y_yields.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# SAVE MERGED DATA
# ============================================================

data.to_csv(
    DATA_DIR / "swiss_us_yields_comparison.csv",
    index=False
)

print("\nPLOTS GENERATED SUCCESSFULLY")
print("09_swiss_us_2y_yields.png")
print("10_swiss_us_10y_yields.png")
print("\nSaved in:", OUTPUT_DIR)
