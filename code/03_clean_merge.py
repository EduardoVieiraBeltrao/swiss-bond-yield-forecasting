from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. DIRECTORIES
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"
PROCESSED_DIR = PROJECT_DIR / "Processed"

PROCESSED_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. SWISS YIELDS
# --------------------------------------------------

swiss_file = RAW_DIR / "snb-data-rendoblid-en-selection-20250901_1429.xlsx"

# Inspect the first sheet without assuming the header row
swiss_raw = pd.read_excel(swiss_file, header=None)

print("SWISS RAW DATA:")
print(swiss_raw.head(12))

# We will identify the actual header row after checking
# the output above.


# --------------------------------------------------
# 3. US YIELDS AND VIX
# --------------------------------------------------

def read_fred_file(filename, sheet_name, variable_name):

    file_path = RAW_DIR / filename

    df = pd.read_excel(file_path, sheet_name=sheet_name)

    print(f"\n{filename}")
    print(df.head())
    print("Columns:", df.columns.tolist())

    return df


us2y = read_fred_file(
    "US2Y.xlsx", "Daily", "US_2Y"
)

us10y = read_fred_file(
    "US10Y.xlsx", "Daily", "US_10Y"
)

vix = read_fred_file(
    "VIXCLS.xlsx", "Daily, Close", "VIX"
)


print("\nInitial inspection completed.")
