
# ============================================================
# 19_elastic_net.py
#
# Elastic Net model for forecasting daily changes in
# Swiss 10-year government bond yields.
#
# Hyperparameters are selected using validation RMSE.
# The test sample remains untouched.
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"

TRAIN_FILE = DATA_DIR / "train_sample.csv"
VALIDATION_FILE = DATA_DIR / "validation_sample.csv"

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

# Hyperparameter grid
ALPHAS = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]

L1_RATIOS = [0.1, 0.25, 0.5, 0.75, 0.9]

MAX_ITER = 100000


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLOADING DATA")
print("=" * 65)

train = pd.read_csv(TRAIN_FILE, parse_dates=["date"])
validation = pd.read_csv(VALIDATION_FILE, parse_dates=["date"])

print("Training observations:", len(train))
print("Validation observations:", len(validation))


# ============================================================
# 3. PREPARE FEATURES AND TARGET
# ============================================================

X_train = train[FEATURES].copy()
y_train = train[TARGET].copy()

X_validation = validation[FEATURES].copy()
y_validation = validation[TARGET].copy()

# Check for missing values
if X_train.isnull().any().any() or X_validation.isnull().any().any():
    raise ValueError("Missing values detected in predictor variables.")

if y_train.isnull().any() or y_validation.isnull().any():
    raise ValueError("Missing values detected in target variable.")


# ============================================================
# 4. STANDARDISE PREDICTORS
# ============================================================

print("\nSTANDARDISING PREDICTORS")
print("=" * 65)

# Fit scaler ONLY on training data.
# Validation data is transformed using training statistics.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_validation_scaled = scaler.transform(X_validation)

print("Standardisation completed.")
print("Scaler fitted on training data only.")


# ============================================================
# 5. HYPERPARAMETER TUNING
# ============================================================

print("\nELASTIC NET HYPERPARAMETER TUNING")
print("=" * 65)

tuning_results = []

best_rmse = float("inf")
best_model = None
best_alpha = None
best_l1_ratio = None

total_combinations = len(ALPHAS) * len(L1_RATIOS)
combination_number = 0

for alpha in ALPHAS:

    for l1_ratio in L1_RATIOS:

        combination_number += 1

        model = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=MAX_ITER,
            tol=1e-4,
            random_state=42
        )

        # Estimate model using training data
        model.fit(X_train_scaled, y_train)

        # Predict validation observations
        predictions = model.predict(X_validation_scaled)

        # Calculate validation metrics
        rmse = np.sqrt(mean_squared_error(y_validation, predictions))
        mae = mean_absolute_error(y_validation, predictions)

        tuning_results.append({
            "alpha": alpha,
            "l1_ratio": l1_ratio,
            "RMSE": rmse,
            "MAE": mae,
            "nonzero_coefficients": int(np.sum(model.coef_ != 0))
        })

        print(
            f"[{combination_number}/{total_combinations}] "
            f"Alpha: {alpha:<6} "
            f"L1 ratio: {l1_ratio:<5} "
            f"RMSE: {rmse:.6f} "
            f"MAE: {mae:.6f}"
        )

        # Select the model with the lowest validation RMSE
        if rmse < best_rmse:

            best_rmse = rmse
            best_model = model
            best_alpha = alpha
            best_l1_ratio = l1_ratio


# ============================================================
# 6. SAVE TUNING RESULTS
# ============================================================

tuning_df = pd.DataFrame(tuning_results)

tuning_df = tuning_df.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

tuning_df.to_csv(
    DATA_DIR / "elastic_net_tuning_results.csv",
    index=False
)


# ============================================================
# 7. DISPLAY BEST MODEL
# ============================================================

print("\nBEST ELASTIC NET MODEL")
print("=" * 65)

print("Best alpha:", best_alpha)
print("Best l1_ratio:", best_l1_ratio)
print("Validation RMSE:", round(best_rmse, 6))

best_mae = mean_absolute_error(
    y_validation,
    best_model.predict(X_validation_scaled)
)

print("Validation MAE:", round(best_mae, 6))

print(
    "Non-zero coefficients:",
    int(np.sum(best_model.coef_ != 0)),
    "out of",
    len(FEATURES)
)


# ============================================================
# 8. SAVE VALIDATION PREDICTIONS
# ============================================================

validation_predictions = best_model.predict(X_validation_scaled)

predictions_df = pd.DataFrame({
    "date": validation["date"],
    "actual": y_validation,
    "predicted": validation_predictions,
    "error": y_validation.to_numpy() - validation_predictions
})

predictions_df.to_csv(
    DATA_DIR / "elastic_net_predictions.csv",
    index=False
)


# ============================================================
# 9. SAVE MODEL COEFFICIENTS
# ============================================================

# Coefficients from the standardised model
standardised_coefficients = best_model.coef_

# Convert coefficients back to the original predictor units
original_coefficients = (
    standardised_coefficients / scaler.scale_
)

# Convert intercept to original predictor units
original_intercept = (
    best_model.intercept_
    - np.sum(
        standardised_coefficients
        * scaler.mean_
        / scaler.scale_
    )
)

coefficients_df = pd.DataFrame({
    "Variable": FEATURES,
    "Standardised_Coefficient": standardised_coefficients,
    "Original_Units_Coefficient": original_coefficients,
    "Absolute_Standardised_Coefficient": np.abs(
        standardised_coefficients
    )
})

coefficients_df = coefficients_df.sort_values(
    by="Absolute_Standardised_Coefficient",
    ascending=False
)

coefficients_df.to_csv(
    DATA_DIR / "elastic_net_coefficients.csv",
    index=False
)

print("\nORIGINAL-UNIT INTERCEPT:", original_intercept)


# ============================================================
# 10. UPDATE ALL-MODELS COMPARISON
# ============================================================

comparison_file = DATA_DIR / "all_models_comparison.csv"

elastic_net_result = pd.DataFrame([{
    "Model": "Elastic Net",
    "RMSE": best_rmse,
    "MAE": best_mae
}])

if comparison_file.exists():

    comparison = pd.read_csv(comparison_file)

    # Remove an earlier Elastic Net result, if one exists
    comparison = comparison[
        comparison["Model"] != "Elastic Net"
    ]

    comparison = pd.concat(
        [comparison, elastic_net_result],
        ignore_index=True
    )

else:

    comparison = elastic_net_result.copy()

comparison = comparison.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

comparison.to_csv(
    comparison_file,
    index=False
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\nELASTIC NET ESTIMATION COMPLETED")
print("=" * 65)

print("\nSelected hyperparameters:")
print("Alpha:", best_alpha)
print("L1 ratio:", best_l1_ratio)

print("\nValidation performance:")
print("RMSE:", round(best_rmse, 6))
print("MAE:", round(best_mae, 6))

print("\nUpdated model comparison:")
print(comparison.to_string(index=False))

print("\nFiles saved:")
print("- elastic_net_tuning_results.csv")
print("- elastic_net_predictions.csv")
print("- elastic_net_coefficients.csv")
print("- all_models_comparison.csv")

print("\nThe test sample has NOT been used.")
print("=" * 65)
