
from pathlib import Path

import warnings
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

TRAIN_FILE = DATA_DIR / "train_sample.csv"
VALIDATION_FILE = DATA_DIR / "validation_sample.csv"
BASELINE_FILE = DATA_DIR / "baseline_model_results.csv"

TARGET = "d_CH_10Y_next"

FEATURES = [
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

# Candidate regularization strengths
ALPHAS = [
    0.0001,
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("RIDGE AND LASSO REGRESSION")
print("=" * 65)

train = pd.read_csv(
    TRAIN_FILE,
    parse_dates=["date"]
)

validation = pd.read_csv(
    VALIDATION_FILE,
    parse_dates=["date"]
)

train = train.sort_values("date").reset_index(drop=True)
validation = validation.sort_values("date").reset_index(drop=True)

print("\nDATA LOADED")
print("-" * 65)
print(f"Training observations:   {len(train)}")
print(f"Validation observations: {len(validation)}")

# Check required columns
for column in FEATURES + [TARGET]:
    if column not in train.columns:
        raise ValueError(f"Missing column in training data: {column}")

    if column not in validation.columns:
        raise ValueError(f"Missing column in validation data: {column}")

# Check missing values
if train[FEATURES + [TARGET]].isnull().any().any():
    raise ValueError("Missing values found in training data.")

if validation[FEATURES + [TARGET]].isnull().any().any():
    raise ValueError("Missing values found in validation data.")


# ============================================================
# 3. PREPARE FEATURES AND TARGET
# ============================================================

X_train = train[FEATURES]
X_validation = validation[FEATURES]

y_train = train[TARGET]
y_validation = validation[TARGET]

# Standardize using TRAINING data only.
# This prevents information from the validation sample
# from influencing the scaling parameters.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_validation_scaled = scaler.transform(X_validation)

print("\nSTANDARDIZATION COMPLETED")
print("-" * 65)
print("Predictors standardized using training-sample statistics.")


# ============================================================
# 4. DEFINE EVALUATION FUNCTION
# ============================================================

def calculate_metrics(actual, predicted):

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    return rmse, mae


# ============================================================
# 5. RIDGE REGRESSION: ALPHA SELECTION
# ============================================================

print("\n" + "=" * 65)
print("RIDGE REGRESSION")
print("=" * 65)

ridge_results = []

best_ridge = None
best_ridge_alpha = None
best_ridge_rmse = float("inf")
best_ridge_predictions = None

for alpha in ALPHAS:

    model = Ridge(alpha=alpha)

    model.fit(
        X_train_scaled,
        y_train
    )

    predictions = model.predict(
        X_validation_scaled
    )

    rmse, mae = calculate_metrics(
        y_validation,
        predictions
    )

    ridge_results.append({
        "Model": "Ridge",
        "Alpha": alpha,
        "RMSE": rmse,
        "MAE": mae
    })

    print(
        f"Alpha: {alpha:<10} "
        f"RMSE: {rmse:.6f} "
        f"MAE: {mae:.6f}"
    )

    if rmse < best_ridge_rmse:

        best_ridge_rmse = rmse
        best_ridge_alpha = alpha
        best_ridge = model
        best_ridge_predictions = predictions


# ============================================================
# 6. LASSO REGRESSION: ALPHA SELECTION
# ============================================================

print("\n" + "=" * 65)
print("LASSO REGRESSION")
print("=" * 65)

lasso_results = []

best_lasso = None
best_lasso_alpha = None
best_lasso_rmse = float("inf")
best_lasso_predictions = None

# Lasso may need more iterations to converge.
# We display convergence warnings if they occur.

for alpha in ALPHAS:

    model = Lasso(
        alpha=alpha,
        max_iter=100000,
        tol=0.0001
    )

    with warnings.catch_warnings(record=True) as caught_warnings:

        warnings.simplefilter("always", ConvergenceWarning)

        model.fit(
            X_train_scaled,
            y_train
        )

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught_warnings
    )

    predictions = model.predict(
        X_validation_scaled
    )

    rmse, mae = calculate_metrics(
        y_validation,
        predictions
    )

    lasso_results.append({
        "Model": "Lasso",
        "Alpha": alpha,
        "RMSE": rmse,
        "MAE": mae,
        "Convergence_warning": convergence_warning
    })

    warning_text = " WARNING: check convergence" if convergence_warning else ""

    print(
        f"Alpha: {alpha:<10} "
        f"RMSE: {rmse:.6f} "
        f"MAE: {mae:.6f}"
        f"{warning_text}"
    )

    if not convergence_warning and rmse < best_lasso_rmse:

        best_lasso_rmse = rmse
        best_lasso_alpha = alpha
        best_lasso = model
        best_lasso_predictions = predictions


if best_lasso is None:
    raise RuntimeError(
        "No Lasso model converged successfully. "
        "Check the convergence warnings."
    )


# ============================================================
# 7. DISPLAY BEST MODELS
# ============================================================

print("\n" + "=" * 65)
print("BEST RIDGE AND LASSO MODELS")
print("=" * 65)

print(f"\nBest Ridge alpha: {best_ridge_alpha}")
print(f"Ridge RMSE: {best_ridge_rmse:.6f}")

print(f"\nBest Lasso alpha: {best_lasso_alpha}")
print(f"Lasso RMSE: {best_lasso_rmse:.6f}")


# ============================================================
# 8. SAVE HYPERPARAMETER RESULTS
# ============================================================

tuning_results = pd.DataFrame(
    ridge_results + lasso_results
)

tuning_results.to_csv(
    DATA_DIR / "ridge_lasso_tuning_results.csv",
    index=False
)


# ============================================================
# 9. COMPARE WITH BASELINE MODELS
# ============================================================

selected_results = pd.DataFrame([
    {
        "Model": "Ridge",
        "RMSE": best_ridge_rmse,
        "MAE": calculate_metrics(
            y_validation,
            best_ridge_predictions
        )[1]
    },
    {
        "Model": "Lasso",
        "RMSE": best_lasso_rmse,
        "MAE": calculate_metrics(
            y_validation,
            best_lasso_predictions
        )[1]
    }
])

if BASELINE_FILE.exists():

    baseline_results = pd.read_csv(BASELINE_FILE)

    comparison = pd.concat(
        [baseline_results, selected_results],
        ignore_index=True
    )

else:

    comparison = selected_results

comparison = comparison.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\n" + "=" * 65)
print("VALIDATION PERFORMANCE COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

comparison.to_csv(
    DATA_DIR / "ridge_lasso_comparison.csv",
    index=False
)


# ============================================================
# 10. SAVE VALIDATION PREDICTIONS
# ============================================================

ridge_predictions_df = pd.DataFrame({
    "date": validation["date"],
    "actual": y_validation,
    "predicted": best_ridge_predictions,
    "model": "Ridge"
})

lasso_predictions_df = pd.DataFrame({
    "date": validation["date"],
    "actual": y_validation,
    "predicted": best_lasso_predictions,
    "model": "Lasso"
})

all_predictions = pd.concat(
    [
        ridge_predictions_df,
        lasso_predictions_df
    ],
    ignore_index=True
)

all_predictions.to_csv(
    DATA_DIR / "ridge_lasso_predictions.csv",
    index=False
)


# ============================================================
# 11. SAVE MODEL COEFFICIENTS
# ============================================================

coefficient_rows = []

for variable, coefficient in zip(
    FEATURES,
    best_ridge.coef_
):

    coefficient_rows.append({
        "Model": "Ridge",
        "Alpha": best_ridge_alpha,
        "Variable": variable,
        "Coefficient": coefficient
    })


for variable, coefficient in zip(
    FEATURES,
    best_lasso.coef_
):

    coefficient_rows.append({
        "Model": "Lasso",
        "Alpha": best_lasso_alpha,
        "Variable": variable,
        "Coefficient": coefficient
    })


coefficients_df = pd.DataFrame(
    coefficient_rows
)

coefficients_df.to_csv(
    DATA_DIR / "ridge_lasso_coefficients.csv",
    index=False
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("RIDGE AND LASSO COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nFiles saved in the processed folder:")
print("- ridge_lasso_tuning_results.csv")
print("- ridge_lasso_comparison.csv")
print("- ridge_lasso_predictions.csv")
print("- ridge_lasso_coefficients.csv")

print("\nSelected hyperparameters:")
print(f"Ridge alpha: {best_ridge_alpha}")
print(f"Lasso alpha: {best_lasso_alpha}")

print("\nBest model according to validation RMSE:")
print(comparison.iloc[0]["Model"])

print("\nThe test sample has NOT been used.")
print("=" * 65)
