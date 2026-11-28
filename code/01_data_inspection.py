
from pathlib import Path
import pandas as pd

# INSPECT US DATA

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"

files = {
    "US 2-year": RAW_DIR / "US2Y.xlsx",
    "US 10-year": RAW_DIR / "US10Y.xlsx"
}

for name, file in files.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    # Show available sheets
    excel = pd.ExcelFile(file)
    print("Available sheets:", excel.sheet_names)

    # Read Daily sheet
    df = pd.read_excel(file, sheet_name="Daily", header=None)

    print("\nDimensions:", df.shape)
    print("\nFirst 15 rows:")
    print(df.head(15).to_string(index=False, header=False))


# INSPECT GERMAN DATA

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"

files = {
    "German 2-year": RAW_DIR / "DE2Y.xlsx",
    "German 10-year": RAW_DIR / "DE10y.xlsx"
}

for name, file in files.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    # Identify workbook sheets
    excel = pd.ExcelFile(file)
    print("Available sheets:", excel.sheet_names)

    # Inspect the first sheet
    df = pd.read_excel(file, sheet_name=0, header=None)

    print("\nDimensions:", df.shape)
    print("\nFirst 20 rows:")
    print(df.head(20).to_string(index=False, header=False))

# INSPECT VIX DATA

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"

file = RAW_DIR / "VIXCLS.xlsx"

# Inspect workbook
excel = pd.ExcelFile(file)

print("Available sheets:", excel.sheet_names)

for sheet in excel.sheet_names:

    print("\n" + "=" * 60)
    print("Sheet:", sheet)
    print("=" * 60)

    df = pd.read_excel(file, sheet_name=sheet, header=None)

    print("Dimensions:", df.shape)

    print("\nFirst 20 rows:")
    print(df.head(20).to_string(index=False, header=False))

    print("\nLast 5 rows:")
    print(df.tail().to_string(index=False, header=False))

# INSPECT EUR/CHF DATA


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"

file = RAW_DIR / "EUR CHF Time Series.xlsx"

excel = pd.ExcelFile(file)

print("Available sheets:", excel.sheet_names)

for sheet in excel.sheet_names:

    print("\n" + "=" * 60)
    print("Sheet:", sheet)
    print("=" * 60)

    df = pd.read_excel(file, sheet_name=sheet, header=None)

    print("Dimensions:", df.shape)

    print("\nFirst 20 rows:")
    print(df.head(20).to_string(index=False, header=False))

    print("\nLast 5 rows:")
    print(df.tail().to_string(index=False, header=False))
