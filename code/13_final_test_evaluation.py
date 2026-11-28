
# ============================================================
# 20_final_test_evaluation.py
#
# FINAL OUT-OF-SAMPLE EVALUATION
#
# Models:
#   1. Zero-change benchmark
#   2. AR(1)
#   3. AR(5)
#   4. OLS
#   5. Ridge
#   6. Lasso
#   7. Random Forest
#   8. Elastic Net
#
# Models are fitted on training + validation data.
# The test sample is used ONLY for final predictions.
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"

TRAIN_FILE = DATA_DIR / "train_sample.csv"
VALIDATION_FILE = DATA_DIR / "validation_sample.csv"
TEST_FILE = DATA_DIR / "test_sample.csv"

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

# Selected hyperparameters from validation
RIDGE_ALPHA = 0.0001
LASSO_ALPHA = 0.1

ELASTIC_NET_ALPHA = 0.1
ELASTIC_NET_L1_RATIO = 0.9

RF_PARAMETERS = {
    "n_estimators": 500,
    "max_depth": 5,
    "min_samples_leaf": 5,
    "max_features": 1.0,
    "random_state": 42,
    "n_jobs": -1
}


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLOADING DATA")
print("=" * 70)

train = pd.read_csv(TRAIN_FILE, parse_dates=["date"])
validation = pd.read_csv(VALIDATION_FILE, parse_dates=["date"])
test = pd.read_csv(TEST_FILE, parse_dates=["date"])

print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Test observations:", len(test))

# Combine training and validation for final estimation
train_validation = pd.concat(
    [train, validation],
    ignore_index=True
)

train_validation = train_validation.sort_values(
    "date"
).reset_index(drop=True)

test = test.sort_values("date").reset_index(drop=True)

print("\nCombined training + validation observations:",
      len(train_validation))


# ============================================================
# 3. DATA CHECKS
# ============================================================

print("\nCHECKING DATA")
print("=" * 70)

required_columns = ["date", TARGET] + FEATURES

for name, dataset in [
    ("Training + validation", train_validation),
    ("Test", test)
]:

    missing_columns = [
        col for col in required_columns
        if col not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing columns: {missing_columns}"
        )

    if dataset[required_columns].isnull().any().any():
        raise ValueError(
            f"Missing values detected in {name} dataset."
        )

if train_validation["date"].max() >= test["date"].min():
    raise ValueError(
        "Training/validation and test dates overlap or are incorrectly ordered."
    )

print("No missing values detected.")
print("Training/validation and test periods are separate.")

print(
    "Training + validation period:",
    train_validation["date"].min().date(),
    "to",
    train_validation["date"].max().date()
)

print(
    "Test period:",
    test["date"].min().date(),
    "to",
    test["date"].max().date()
)


# ============================================================
# 4. PREPARE STANDARD PREDICTORS
# ============================================================

print("\nPREPARING PREDICTORS")
print("=" * 70)

X_train = train_validation[FEATURES].copy()
y_train = train_validation[TARGET].copy()

X_test = test[FEATURES].copy()
y_test = test[TARGET].copy()

# Standardise using training + validation data only
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Predictors prepared.")
print("Scaler fitted on training + validation only.")


# ============================================================
# 5. INITIALISE RESULTS
# ============================================================

predictions = pd.DataFrame({
    "forecast_origin_date": test["date"],
    "actual": y_test.to_numpy()
})

results = []


def evaluate_model(model_name, actual, predicted):

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    results.append({
        "Model": model_name,
        "RMSE": rmse,
        "MAE": mae
    })

    print(
        f"{model_name:<20}"
        f"RMSE: {rmse:.6f}    "
        f"MAE: {mae:.6f}"
    )


# ============================================================
# 6. ZERO-CHANGE BENCHMARK
# ============================================================

print("\nESTIMATING BENCHMARK MODELS")
print("=" * 70)

zero_predictions = np.zeros(len(test))

predictions["Zero-change"] = zero_predictions

evaluate_model(
    "Zero-change",
    y_test,
    zero_predictions
)


# ============================================================
# 7. AR(1)
# ============================================================

ar1 = LinearRegression()

ar1.fit(
    train_validation[["d_CH_10Y"]],
    y_train
)

ar1_predictions = ar1.predict(
    test[["d_CH_10Y"]]
)

predictions["AR(1)"] = ar1_predictions

evaluate_model(
    "AR(1)",
    y_test,
    ar1_predictions
)


# ============================================================
# 8. AR(5)
# ============================================================

# Build lagged variables using the complete chronological
# sequence of forecast origins.
#
# The test observations' lagged predictors are constructed
# from previous observations, including the final observations
# of the training + validation period.
#
# No future target information is used.

print("\nCONSTRUCTING AR(5) VARIABLES")
print("=" * 70)

history = pd.concat(
    [train_validation, test],
    ignore_index=True
).sort_values("date").reset_index(drop=True)

AR5_FEATURES = ["d_CH_10Y"]

for lag in range(1, 5):

    lag_name = f"d_CH_10Y_lag{lag}"

    history[lag_name] = (
        history["d_CH_10Y"].shift(lag)
    )

    AR5_FEATURES.append(lag_name)

# Identify training and test observations
ar5_train = history[
    history["date"].isin(train_validation["date"])
].copy()

ar5_test = history[
    history["date"].isin(test["date"])
].copy()

# Remove observations without sufficient lag history
ar5_train = ar5_train.dropna(
    subset=AR5_FEATURES + [TARGET]
)

ar5_test = ar5_test.dropna(
    subset=AR5_FEATURES
)

if len(ar5_test) != len(test):
    raise ValueError(
        "AR(5) test observations do not match the original test sample."
    )

ar5_model = LinearRegression()

ar5_model.fit(
    ar5_train[AR5_FEATURES],
    ar5_train[TARGET]
)

ar5_predictions = ar5_model.predict(
    ar5_test[AR5_FEATURES]
)

predictions["AR(5)"] = ar5_predictions

evaluate_model(
    "AR(5)",
    y_test,
    ar5_predictions
)

print("AR(5) training observations:", len(ar5_train))
print("AR(5) test observations:", len(ar5_test))


# ============================================================
# 9. OLS
# ============================================================

print("\nESTIMATING OLS")
print("=" * 70)

ols = LinearRegression()

ols.fit(
    X_train,
    y_train
)

ols_predictions = ols.predict(X_test)

predictions["OLS"] = ols_predictions

evaluate_model(
    "OLS",
    y_test,
    ols_predictions
)


# ============================================================
# 10. RIDGE
# ============================================================

print("\nESTIMATING RIDGE")
print("=" * 70)

ridge = Ridge(
    alpha=RIDGE_ALPHA
)

ridge.fit(
    X_train_scaled,
    y_train
)

ridge_predictions = ridge.predict(X_test_scaled)

predictions["Ridge"] = ridge_predictions

evaluate_model(
    "Ridge",
    y_test,
    ridge_predictions
)


# ============================================================
# 11. LASSO
# ============================================================

print("\nESTIMATING LASSO")
print("=" * 70)

lasso = Lasso(
    alpha=LASSO_ALPHA,
    max_iter=100000,
    tol=1e-4
)

lasso.fit(
    X_train_scaled,
    y_train
)

lasso_predictions = lasso.predict(X_test_scaled)

predictions["Lasso"] = lasso_predictions

evaluate_model(
    "Lasso",
    y_test,
    lasso_predictions
)


# ============================================================
# 12. RANDOM FOREST
# ============================================================

print("\nESTIMATING RANDOM FOREST")
print("=" * 70)

random_forest = RandomForestRegressor(
    **RF_PARAMETERS
)

random_forest.fit(
    X_train,
    y_train
)

rf_predictions = random_forest.predict(X_test)

predictions["Random Forest"] = rf_predictions

evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)


# ============================================================
# 13. ELASTIC NET
# ============================================================

print("\nESTIMATING ELASTIC NET")
print("=" * 70)

elastic_net = ElasticNet(
    alpha=ELASTIC_NET_ALPHA,
    l1_ratio=ELASTIC_NET_L1_RATIO,
    max_iter=100000,
    tol=1e-4,
    random_state=42
)

elastic_net.fit(
    X_train_scaled,
    y_train
)

elastic_net_predictions = elastic_net.predict(
    X_test_scaled
)

predictions["Elastic Net"] = elastic_net_predictions

evaluate_model(
    "Elastic Net",
    y_test,
    elastic_net_predictions
)


# ============================================================
# 14. FINAL MODEL COMPARISON
# ============================================================

print("\nFINAL TEST RESULTS")
print("=" * 70)

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

comparison["RMSE improvement vs AR(1) (%)"] = (
    1 - comparison["RMSE"] /
    comparison.loc[
        comparison["Model"] == "AR(1)", "RMSE"
    ].iloc[0]
) * 100

comparison["RMSE improvement vs Zero-change (%)"] = (
    1 - comparison["RMSE"] /
    comparison.loc[
        comparison["Model"] == "Zero-change", "RMSE"
    ].iloc[0]
) * 100

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# 15. SAVE FINAL PREDICTIONS
# ============================================================

predictions.to_csv(
    DATA_DIR / "final_test_predictions.csv",
    index=False
)

print("\nFinal test predictions saved.")


# ============================================================
# 16. SAVE FINAL COMPARISON
# ============================================================

comparison.to_csv(
    DATA_DIR / "final_test_model_comparison.csv",
    index=False
)

print("Final model comparison saved.")


# ============================================================
# 17. SAVE FINAL MODEL COEFFICIENTS
# ============================================================

coefficient_results = []

# OLS coefficients
for variable, coefficient in zip(FEATURES, ols.coef_):

    coefficient_results.append({
        "Model": "OLS",
        "Variable": variable,
        "Coefficient": coefficient
    })

# Ridge coefficients converted to original units
ridge_original_coef = ridge.coef_ / scaler.scale_

for variable, coefficient in zip(
    FEATURES,
    ridge_original_coef
):

    coefficient_results.append({
        "Model": "Ridge",
        "Variable": variable,
        "Coefficient": coefficient
    })

# Lasso coefficients converted to original units
lasso_original_coef = lasso.coef_ / scaler.scale_

for variable, coefficient in zip(
    FEATURES,
    lasso_original_coef
):

    coefficient_results.append({
        "Model": "Lasso",
        "Variable": variable,
        "Coefficient": coefficient
    })

# Elastic Net coefficients converted to original units
elastic_original_coef = (
    elastic_net.coef_ / scaler.scale_
)

for variable, coefficient in zip(
    FEATURES,
    elastic_original_coef
):

    coefficient_results.append({
        "Model": "Elastic Net",
        "Variable": variable,
        "Coefficient": coefficient
    })

coefficient_df = pd.DataFrame(coefficient_results)

coefficient_df.to_csv(
    DATA_DIR / "final_test_model_coefficients.csv",
    index=False
)


# ============================================================
# 18. SAVE RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

rf_importance = pd.DataFrame({
    "Variable": FEATURES,
    "Importance": random_forest.feature_importances_
})

rf_importance = rf_importance.sort_values(
    by="Importance",
    ascending=False
)

rf_importance.to_csv(
    DATA_DIR / "final_test_rf_feature_importance.csv",
    index=False
)


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

best_model_name = comparison.iloc[0]["Model"]
best_rmse = comparison.iloc[0]["RMSE"]
best_mae = comparison.iloc[0]["MAE"]

print("\nFINAL EVALUATION COMPLETED")
print("=" * 70)

print("Best model:", best_model_name)
print("Test RMSE:", round(best_rmse, 6))
print("Test MAE:", round(best_mae, 6))

print("\nFiles saved:")
print("- final_test_predictions.csv")
print("- final_test_model_comparison.csv")
print("- final_test_model_coefficients.csv")
print("- final_test_rf_feature_importance.csv")

print("\nAll models were estimated without using test targets.")
print("The test sample was used only for final evaluation.")

print("=" * 70)
