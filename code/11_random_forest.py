
from pathlib import Path
import itertools

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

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

# Hyperparameter combinations to test
N_ESTIMATORS = [300, 500]
MAX_DEPTHS = [5, 10, None]
MIN_SAMPLES_LEAF = [5, 10, 20]
MAX_FEATURES = [1.0, "sqrt"]

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("RANDOM FOREST REGRESSION")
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
        raise ValueError(
            f"Missing column in training data: {column}"
        )

    if column not in validation.columns:
        raise ValueError(
            f"Missing column in validation data: {column}"
        )

# Check missing values
if train[FEATURES + [TARGET]].isnull().any().any():
    raise ValueError("Missing values found in training data.")

if validation[FEATURES + [TARGET]].isnull().any().any():
    raise ValueError("Missing values found in validation data.")


# ============================================================
# 3. PREPARE FEATURES AND TARGET
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_validation = validation[FEATURES]
y_validation = validation[TARGET]

print("\nFEATURES PREPARED")
print("-" * 65)
print(f"Number of predictors: {len(FEATURES)}")
print("Standardization: not required for Random Forest.")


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
# 5. HYPERPARAMETER SEARCH
# ============================================================

print("\n" + "=" * 65)
print("RANDOM FOREST HYPERPARAMETER SEARCH")
print("=" * 65)

parameter_combinations = list(
    itertools.product(
        N_ESTIMATORS,
        MAX_DEPTHS,
        MIN_SAMPLES_LEAF,
        MAX_FEATURES
    )
)

print(
    f"\nTotal configurations to test: "
    f"{len(parameter_combinations)}"
)

results = []

best_model = None
best_params = None
best_predictions = None
best_rmse = float("inf")

for iteration, parameters in enumerate(
    parameter_combinations,
    start=1
):

    n_estimators, max_depth, min_samples_leaf, max_features = parameters

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # Estimate model using training sample only
    model.fit(
        X_train,
        y_train
    )

    # Forecast validation sample
    predictions = model.predict(
        X_validation
    )

    rmse, mae = calculate_metrics(
        y_validation,
        predictions
    )

    results.append({
        "Model": "Random Forest",
        "n_estimators": n_estimators,
        "max_depth": (
            "None" if max_depth is None else max_depth
        ),
        "min_samples_leaf": min_samples_leaf,
        "max_features": str(max_features),
        "RMSE": rmse,
        "MAE": mae
    })

    print(
        f"[{iteration:02d}/{len(parameter_combinations)}] "
        f"Trees: {n_estimators:<3} | "
        f"Depth: {str(max_depth):<4} | "
        f"Min leaf: {min_samples_leaf:<2} | "
        f"Max features: {str(max_features):<5} | "
        f"RMSE: {rmse:.6f} | "
        f"MAE: {mae:.6f}"
    )

    # Select best configuration using validation RMSE
    if rmse < best_rmse:

        best_rmse = rmse
        best_model = model
        best_predictions = predictions

        best_params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features
        }


# ============================================================
# 6. DISPLAY BEST RANDOM FOREST
# ============================================================

print("\n" + "=" * 65)
print("BEST RANDOM FOREST CONFIGURATION")
print("=" * 65)

print(f"Number of trees: {best_params['n_estimators']}")
print(f"Maximum depth: {best_params['max_depth']}")
print(f"Minimum samples per leaf: {best_params['min_samples_leaf']}")
print(f"Maximum features: {best_params['max_features']}")

best_rmse, best_mae = calculate_metrics(
    y_validation,
    best_predictions
)

print(f"\nValidation RMSE: {best_rmse:.6f}")
print(f"Validation MAE:  {best_mae:.6f}")


# ============================================================
# 7. SAVE HYPERPARAMETER RESULTS
# ============================================================

tuning_results = pd.DataFrame(results)

tuning_results = tuning_results.sort_values(
    "RMSE"
).reset_index(drop=True)

tuning_results.to_csv(
    DATA_DIR / "random_forest_tuning_results.csv",
    index=False
)


# ============================================================
# 8. SAVE BEST MODEL PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "date": validation["date"],
    "actual": y_validation,
    "predicted": best_predictions,
    "model": "Random Forest"
})

predictions_df.to_csv(
    DATA_DIR / "random_forest_predictions.csv",
    index=False
)


# ============================================================
# 9. FEATURE IMPORTANCE
# ============================================================

importance_df = pd.DataFrame({
    "Variable": FEATURES,
    "Importance": best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 65)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 65)

print(
    importance_df.to_string(index=False)
)

importance_df.to_csv(
    DATA_DIR / "random_forest_feature_importance.csv",
    index=False
)


# ============================================================
# 10. COMPARE WITH PREVIOUS MODELS
# ============================================================

print("\n" + "=" * 65)
print("COMPARISON WITH PREVIOUS MODELS")
print("=" * 65)

comparison_files = [
    DATA_DIR / "baseline_model_results.csv",
    DATA_DIR / "ridge_lasso_comparison.csv"
]

comparison_frames = []

for file in comparison_files:

    if file.exists():

        df = pd.read_csv(file)

        # Keep only model names, RMSE and MAE
        df = df[["Model", "RMSE", "MAE"]]

        comparison_frames.append(df)

# Add best Random Forest result
rf_result = pd.DataFrame([{
    "Model": "Random Forest",
    "RMSE": best_rmse,
    "MAE": best_mae
}])

comparison_frames.append(rf_result)

comparison = pd.concat(
    comparison_frames,
    ignore_index=True
)

# Remove duplicated models, keeping the latest occurrence
comparison = comparison.drop_duplicates(
    subset=["Model"],
    keep="last"
)

comparison = comparison.sort_values(
    "RMSE"
).reset_index(drop=True)

print(
    comparison.to_string(index=False)
)

comparison.to_csv(
    DATA_DIR / "all_models_comparison.csv",
    index=False
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("RANDOM FOREST COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nFiles saved in the processed folder:")
print("- random_forest_tuning_results.csv")
print("- random_forest_predictions.csv")
print("- random_forest_feature_importance.csv")
print("- all_models_comparison.csv")

print("\nBest Random Forest RMSE:")
print(f"{best_rmse:.6f}")

print("\nBest Random Forest MAE:")
print(f"{best_mae:.6f}")

print("\nBest model across all models:")
print(comparison.iloc[0]["Model"])

print("\nThe test sample has NOT been used.")
print("=" * 65)
