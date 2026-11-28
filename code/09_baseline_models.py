
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

TRAIN_FILE = DATA_DIR / "train_sample.csv"
VALIDATION_FILE = DATA_DIR / "validation_sample.csv"

TARGET = "d_CH_10Y_next"

# Variables used in the multivariate OLS model
OLS_FEATURES = [
    "d_CH_2Y",
    "d_CH_5Y",
    "d_CH_10Y",
    "d_DE_2Y",
    "d_DE_10Y",
    "d_US_2Y",
    "d_US_10Y",
    "d_VIX",
    "d_EUR_CHF"
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("BASELINE FORECASTING MODELS")
print("=" * 65)

train = pd.read_csv(TRAIN_FILE, parse_dates=["date"])
validation = pd.read_csv(VALIDATION_FILE, parse_dates=["date"])

train = train.sort_values("date").reset_index(drop=True)
validation = validation.sort_values("date").reset_index(drop=True)

print("\nDATA LOADED")
print("-" * 65)
print(f"Training observations:   {len(train)}")
print(f"Validation observations: {len(validation)}")

# Check required columns
required_columns = ["date", TARGET, "d_CH_10Y"] + OLS_FEATURES

for column in required_columns:
    if column not in train.columns:
        raise ValueError(f"Missing column in training data: {column}")

    if column not in validation.columns:
        raise ValueError(f"Missing column in validation data: {column}")


# ============================================================
# 3. CREATE AR(5) LAGS
# ============================================================

# Combine training and validation data temporarily.
# This allows the first validation observations to use
# the previous five available Swiss yield changes.

combined = pd.concat(
    [train, validation],
    ignore_index=True
).sort_values("date").reset_index(drop=True)

# The current change is lag 1 relative to tomorrow's target.
for lag in range(1, 6):
    if lag == 1:
        combined[f"CH_10Y_lag{lag}"] = combined["d_CH_10Y"]
    else:
        combined[f"CH_10Y_lag{lag}"] = (
            combined["d_CH_10Y"].shift(lag - 1)
        )

LAG_FEATURES = [
    f"CH_10Y_lag{i}" for i in range(1, 6)
]

# Recover the training and validation observations
train_ar5 = combined[
    combined["date"].isin(train["date"])
].copy()

validation_ar5 = combined[
    combined["date"].isin(validation["date"])
].copy()

# Remove initial training observations without five lags
train_ar5 = train_ar5.dropna(
    subset=LAG_FEATURES + [TARGET]
)

# Validation should have all five lags because it follows training
validation_ar5 = validation_ar5.dropna(
    subset=LAG_FEATURES + [TARGET]
)

print("\nAR(5) LAGS CREATED")
print("-" * 65)
print(f"Training observations available:   {len(train_ar5)}")
print(f"Validation observations available: {len(validation_ar5)}")


# ============================================================
# 4. DEFINE EVALUATION FUNCTION
# ============================================================

results = []
predictions = []


def evaluate_model(
    model_name,
    actual,
    predicted,
    forecast_dates
):
    """
    Calculate forecast performance and store predictions.
    """

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)

    results.append({
        "Model": model_name,
        "RMSE": rmse,
        "MAE": mae
    })

    prediction_df = pd.DataFrame({
        "date": forecast_dates,
        "actual": actual,
        "predicted": predicted,
        "model": model_name
    })

    predictions.append(prediction_df)

    print(f"\n{model_name}")
    print("-" * 45)
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")


# Actual validation targets
y_train = train[TARGET]
y_validation = validation[TARGET]


# ============================================================
# 5. MODEL 1: ZERO-CHANGE BENCHMARK
# ============================================================

# Predict that tomorrow's yield change will be zero.

zero_predictions = np.zeros(len(validation))

evaluate_model(
    model_name="Zero-change",
    actual=y_validation,
    predicted=zero_predictions,
    forecast_dates=validation["date"]
)


# ============================================================
# 6. MODEL 2: AR(1)
# ============================================================

# Predict tomorrow's change using today's Swiss 10Y change.

ar1 = LinearRegression()

ar1.fit(
    train[["d_CH_10Y"]],
    y_train
)

ar1_predictions = ar1.predict(
    validation[["d_CH_10Y"]]
)

evaluate_model(
    model_name="AR(1)",
    actual=y_validation,
    predicted=ar1_predictions,
    forecast_dates=validation["date"]
)


# ============================================================
# 7. MODEL 3: AR(5)
# ============================================================

# Predict tomorrow's change using the five most recent
# Swiss 10Y daily changes.

ar5 = LinearRegression()

ar5.fit(
    train_ar5[LAG_FEATURES],
    train_ar5[TARGET]
)

ar5_predictions = ar5.predict(
    validation_ar5[LAG_FEATURES]
)

evaluate_model(
    model_name="AR(5)",
    actual=validation_ar5[TARGET],
    predicted=ar5_predictions,
    forecast_dates=validation_ar5["date"]
)


# ============================================================
# 8. MODEL 4: MULTIVARIATE OLS
# ============================================================

# Use domestic and international financial variables
# observed at the forecast origin date.

ols = LinearRegression()

ols.fit(
    train[OLS_FEATURES],
    y_train
)

ols_predictions = ols.predict(
    validation[OLS_FEATURES]
)

evaluate_model(
    model_name="OLS",
    actual=y_validation,
    predicted=ols_predictions,
    forecast_dates=validation["date"]
)


# ============================================================
# 9. COMPARE MODEL PERFORMANCE
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\n" + "=" * 65)
print("VALIDATION PERFORMANCE COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))


# ============================================================
# 10. SAVE MODEL RESULTS
# ============================================================

# Save performance metrics
results_df.to_csv(
    DATA_DIR / "baseline_model_results.csv",
    index=False
)

# Save all validation predictions
predictions_df = pd.concat(
    predictions,
    ignore_index=True
)

predictions_df.to_csv(
    DATA_DIR / "baseline_model_predictions.csv",
    index=False
)


# ============================================================
# 11. SAVE MODEL COEFFICIENTS
# ============================================================

coefficients = []

# AR(1)
coefficients.append({
    "Model": "AR(1)",
    "Variable": "d_CH_10Y",
    "Coefficient": ar1.coef_[0]
})

# AR(5)
for variable, coefficient in zip(
    LAG_FEATURES,
    ar5.coef_
):
    coefficients.append({
        "Model": "AR(5)",
        "Variable": variable,
        "Coefficient": coefficient
    })

# OLS
for variable, coefficient in zip(
    OLS_FEATURES,
    ols.coef_
):
    coefficients.append({
        "Model": "OLS",
        "Variable": variable,
        "Coefficient": coefficient
    })

coefficients_df = pd.DataFrame(coefficients)

coefficients_df.to_csv(
    DATA_DIR / "baseline_model_coefficients.csv",
    index=False
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("BASELINE MODELS COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nFiles saved in the processed folder:")
print("- baseline_model_results.csv")
print("- baseline_model_predictions.csv")
print("- baseline_model_coefficients.csv")

print("\nBest model according to validation RMSE:")
print(results_df.iloc[0]["Model"])

print("\nRemember: the test sample has NOT been used.")
print("=" * 65)
