
from pathlib import Path
import pandas as pd

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

INPUT_FILE = DATA_DIR / "master_dataset_model.csv"

# Sample split dates
TRAIN_END = "2017-12-31"
VALIDATION_END = "2021-12-31"


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["date"]
)

print("=" * 65)
print("CREATING TRAINING, VALIDATION AND TEST SAMPLES")
print("=" * 65)

print(f"\nOriginal dataset: {df.shape}")
print(f"First date: {df['date'].min().date()}")
print(f"Last date:  {df['date'].max().date()}")


# ============================================================
# 3. CHECK TARGET VARIABLE
# ============================================================

TARGET = "d_CH_10Y_next"

if TARGET not in df.columns:
    raise ValueError(
        f"Target variable '{TARGET}' not found. "
        "Check 13_create_variables.py."
    )

# The target is the next Swiss trading day's yield change.
# Therefore, target_date identifies when the predicted
# change actually occurs.

df["target_date"] = df["date"].shift(-1)

# Remove the final observation because it has no next-day target.
df = df.dropna(subset=[TARGET, "target_date"]).copy()

df["target_date"] = pd.to_datetime(df["target_date"])


# ============================================================
# 4. CREATE CHRONOLOGICAL SAMPLES
# ============================================================

train = df[
    df["target_date"] <= TRAIN_END
].copy()

validation = df[
    (df["target_date"] > TRAIN_END) &
    (df["target_date"] <= VALIDATION_END)
].copy()

test = df[
    df["target_date"] > VALIDATION_END
].copy()


# ============================================================
# 5. CHECK SAMPLE SIZES
# ============================================================

samples = {
    "Training": train,
    "Validation": validation,
    "Test": test
}

print("\nSAMPLE SUMMARY")
print("=" * 65)

for name, sample in samples.items():

    print(f"\n{name} sample")
    print("-" * 40)

    print(f"Observations: {len(sample)}")

    if len(sample) > 0:
        print(
            f"Forecast origin dates: "
            f"{sample['date'].min().date()} "
            f"to {sample['date'].max().date()}"
        )

        print(
            f"Target dates: "
            f"{sample['target_date'].min().date()} "
            f"to {sample['target_date'].max().date()}"
        )


# ============================================================
# 6. CHECK FOR MISSING VALUES
# ============================================================

print("\nMISSING VALUES")
print("=" * 65)

for name, sample in samples.items():

    missing = sample.isnull().sum().sum()

    print(f"{name}: {missing} missing values")


# ============================================================
# 7. SAVE SAMPLES
# ============================================================

train.to_csv(DATA_DIR / "train_sample.csv", index=False)

validation.to_csv(
    DATA_DIR / "validation_sample.csv",
    index=False
)

test.to_csv(DATA_DIR / "test_sample.csv", index=False)


# ============================================================
# 8. FINAL VALIDATION
# ============================================================

assert len(train) > 0, "Training sample is empty."
assert len(validation) > 0, "Validation sample is empty."
assert len(test) > 0, "Test sample is empty."

assert train["target_date"].max() < validation["target_date"].min()
assert validation["target_date"].max() < test["target_date"].min()

print("\n" + "=" * 65)
print("SAMPLES CREATED SUCCESSFULLY")
print("=" * 65)

print("\nFiles saved in the processed folder:")
print("- train_sample.csv")
print("- validation_sample.csv")
print("- test_sample.csv")

print("\nAll samples are chronologically separated.")
print("The target variable is:", TARGET)
