
# ============================================================
# 21_robustness_checks.py
#
# ROBUSTNESS CHECKS FOR SWISS 10Y YIELD FORECASTING
#
# 1. Subperiod performance (2022-2026)
# 2. Diebold-Mariano forecast comparison tests
# 3. OLS feature ablation: excluding US 10Y yield changes
#
# Test data is used only for evaluation.
# No hyperparameters are retuned.
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import t as student_t

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"

TRAIN_FILE = DATA_DIR / "train_sample.csv"
VALIDATION_FILE = DATA_DIR / "validation_sample.csv"
TEST_FILE = DATA_DIR / "test_sample.csv"

PREDICTIONS_FILE = DATA_DIR / "final_test_predictions.csv"
MASTER_FILE = DATA_DIR / "master_dataset_model.csv"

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

# Diebold-Mariano HAC bandwidth.
# Five observations approximately correspond to one trading week.
HAC_LAG = 5

# Forecast horizon: one next-observation forecast
FORECAST_HORIZON = 1


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLOADING DATA")
print("=" * 70)

train = pd.read_csv(TRAIN_FILE, parse_dates=["date"])
validation = pd.read_csv(VALIDATION_FILE, parse_dates=["date"])
test = pd.read_csv(TEST_FILE, parse_dates=["date"])

predictions = pd.read_csv(
    PREDICTIONS_FILE,
    parse_dates=["forecast_origin_date"]
)

train_validation = pd.concat(
    [train, validation],
    ignore_index=True
).sort_values("date").reset_index(drop=True)

test = test.sort_values("date").reset_index(drop=True)

print("Training + validation:", len(train_validation))
print("Test observations:", len(test))
print("Prediction observations:", len(predictions))


# ============================================================
# 3. CHECK DATA CONSISTENCY
# ============================================================

print("\nCHECKING DATA")
print("=" * 70)

if len(test) != len(predictions):
    raise ValueError(
        "Test sample and prediction file have different lengths."
    )

if not np.allclose(
    test[TARGET].to_numpy(),
    predictions["actual"].to_numpy()
):
    raise ValueError(
        "Actual values in prediction file do not match test sample."
    )

if not np.array_equal(
    test["date"].to_numpy(),
    predictions["forecast_origin_date"].to_numpy()
):
    raise ValueError(
        "Forecast dates in prediction file do not match test sample."
    )

if predictions.isnull().any().any():
    raise ValueError("Missing values detected in prediction file.")

print("Test observations and saved predictions match.")


# ============================================================
# 4. ASSIGN FORECAST TARGET DATES
# ============================================================

print("\nIDENTIFYING TARGET DATES")
print("=" * 70)

# The saved date is the forecast origin.
# The target is the next Swiss trading observation.
#
# Use the master dataset to identify the exact next observation,
# rather than assuming that the next calendar/business day is
# always a Swiss trading day.

if MASTER_FILE.exists():

    master = pd.read_csv(
        MASTER_FILE,
        parse_dates=["date"]
    )

    master = master.sort_values("date").reset_index(drop=True)

    master["target_date"] = master["date"].shift(-1)

    date_mapping = master[
        ["date", "target_date"]
    ].dropna()

    predictions = predictions.merge(
        date_mapping,
        left_on="forecast_origin_date",
        right_on="date",
        how="left"
    )

    predictions = predictions.drop(columns=["date"])

    if predictions["target_date"].isnull().any():
        raise ValueError(
            "Some forecast origins could not be mapped to target dates."
        )

    predictions["target_year"] = (
        predictions["target_date"].dt.year
    )

    print("Target dates successfully mapped using master dataset.")

else:

    # Fallback: group by forecast-origin year.
    # The first forecast may belong to the following target year.
    predictions["target_year"] = (
        predictions["forecast_origin_date"].dt.year
    )

    print(
        "WARNING: master dataset not found. "
        "Using forecast-origin year instead of target year."
    )


# ============================================================
# 5. DEFINE METRICS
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
# 6. SUBPERIOD PERFORMANCE
# ============================================================

print("\nROBUSTNESS CHECK 1: SUBPERIOD PERFORMANCE")
print("=" * 70)

MODEL_COLUMNS = [
    "Zero-change",
    "AR(1)",
    "AR(5)",
    "OLS",
    "Ridge",
    "Lasso",
    "Random Forest",
    "Elastic Net"
]

subperiod_results = []

for year in sorted(predictions["target_year"].unique()):

    year_data = predictions[
        predictions["target_year"] == year
    ].copy()

    actual = year_data["actual"]

    print(f"\nYEAR: {year} | Observations: {len(year_data)}")

    for model_name in MODEL_COLUMNS:

        rmse, mae = calculate_metrics(
            actual,
            year_data[model_name]
        )

        subperiod_results.append({
            "Year": year,
            "Observations": len(year_data),
            "Model": model_name,
            "RMSE": rmse,
            "MAE": mae
        })

        print(
            f"{model_name:<20}"
            f"RMSE: {rmse:.6f}    "
            f"MAE: {mae:.6f}"
        )


subperiod_df = pd.DataFrame(subperiod_results)

subperiod_df.to_csv(
    DATA_DIR / "robustness_subperiod_results.csv",
    index=False
)

# Pivot table for easier comparison
subperiod_rmse = subperiod_df.pivot(
    index="Year",
    columns="Model",
    values="RMSE"
)

subperiod_mae = subperiod_df.pivot(
    index="Year",
    columns="Model",
    values="MAE"
)

subperiod_rmse.to_csv(
    DATA_DIR / "robustness_subperiod_rmse.csv"
)

subperiod_mae.to_csv(
    DATA_DIR / "robustness_subperiod_mae.csv"
)


# ============================================================
# 7. DIEBOLD-MARIANO TEST
# ============================================================

print("\nROBUSTNESS CHECK 2: DIEBOLD-MARIANO TESTS")
print("=" * 70)

def diebold_mariano_test(
    actual,
    forecast_model,
    forecast_benchmark,
    hac_lag=5,
    horizon=1
):
    """
    Diebold-Mariano test using squared-error loss.

    Loss differential:
        d_t = e_model^2 - e_benchmark^2

    Negative mean differential:
        Model has lower average squared forecast error.

    HAC variance:
        Newey-West estimator with Bartlett weights.

    Small-sample adjustment:
        Harvey-Leybourne-Newbold correction.
    """

    actual = np.asarray(actual, dtype=float)

    forecast_model = np.asarray(
        forecast_model,
        dtype=float
    )

    forecast_benchmark = np.asarray(
        forecast_benchmark,
        dtype=float
    )

    error_model = actual - forecast_model
    error_benchmark = actual - forecast_benchmark

    loss_model = error_model ** 2
    loss_benchmark = error_benchmark ** 2

    # Positive values favour the benchmark.
    # Negative values favour the model.
    differential = loss_model - loss_benchmark

    n = len(differential)

    if n <= hac_lag + 1:
        raise ValueError(
            "Insufficient observations for selected HAC lag."
        )

    mean_differential = np.mean(differential)

    demeaned = differential - mean_differential

    # Newey-West long-run variance
    gamma_0 = np.sum(demeaned ** 2) / n

    long_run_variance = gamma_0

    for lag in range(1, hac_lag + 1):

        gamma_lag = np.sum(
            demeaned[lag:] * demeaned[:-lag]
        ) / n

        weight = 1 - lag / (hac_lag + 1)

        long_run_variance += (
            2 * weight * gamma_lag
        )

    if long_run_variance <= 0:
        raise ValueError(
            "Non-positive HAC variance encountered."
        )

    standard_error = np.sqrt(
        long_run_variance / n
    )

    dm_statistic = (
        mean_differential / standard_error
    )

    # Harvey-Leybourne-Newbold small-sample correction
    correction = np.sqrt(
        (
            n + 1 - 2 * horizon
            + horizon * (horizon - 1) / n
        ) / n
    )

    corrected_statistic = (
        dm_statistic * correction
    )

    degrees_freedom = n - 1

    p_value = 2 * student_t.sf(
        abs(corrected_statistic),
        df=degrees_freedom
    )

    return {
        "Observations": n,
        "Mean_Loss_Differential": mean_differential,
        "DM_Statistic": corrected_statistic,
        "P_Value": p_value,
        "HAC_Lag": hac_lag
    }


# Compare OLS with the main alternatives
BENCHMARK_MODELS = [
    "AR(1)",
    "AR(5)",
    "Zero-change",
    "Ridge",
    "Lasso",
    "Elastic Net",
    "Random Forest"
]

dm_results = []

actual = predictions["actual"].to_numpy()
ols_forecast = predictions["OLS"].to_numpy()

for benchmark_name in BENCHMARK_MODELS:

    benchmark_forecast = predictions[
        benchmark_name
    ].to_numpy()

    result = diebold_mariano_test(
        actual=actual,
        forecast_model=ols_forecast,
        forecast_benchmark=benchmark_forecast,
        hac_lag=HAC_LAG,
        horizon=FORECAST_HORIZON
    )

    dm_results.append({
        "Model": "OLS",
        "Benchmark": benchmark_name,
        **result
    })

    if result["Mean_Loss_Differential"] < 0:
        direction = "OLS has lower squared error"
    else:
        direction = "Benchmark has lower squared error"

    print(f"\nOLS vs {benchmark_name}")
    print("Mean loss differential:",
          round(result["Mean_Loss_Differential"], 6))
    print("DM statistic:",
          round(result["DM_Statistic"], 4))
    print("P-value:",
          round(result["P_Value"], 6))
    print("Interpretation:", direction)


dm_df = pd.DataFrame(dm_results)

dm_df.to_csv(
    DATA_DIR / "robustness_diebold_mariano.csv",
    index=False
)


# ============================================================
# 8. FEATURE ABLATION: EXCLUDING US 10Y
# ============================================================

print("\nROBUSTNESS CHECK 3: FEATURE ABLATION")
print("=" * 70)

# Full OLS specification
full_ols = LinearRegression()

full_ols.fit(
    train_validation[FEATURES],
    train_validation[TARGET]
)

full_ols_predictions = full_ols.predict(
    test[FEATURES]
)

full_rmse, full_mae = calculate_metrics(
    test[TARGET],
    full_ols_predictions
)

# Reduced OLS specification without US 10Y
ABLATION_FEATURES = [
    variable for variable in FEATURES
    if variable != "d_US_10Y"
]

reduced_ols = LinearRegression()

reduced_ols.fit(
    train_validation[ABLATION_FEATURES],
    train_validation[TARGET]
)

reduced_ols_predictions = reduced_ols.predict(
    test[ABLATION_FEATURES]
)

reduced_rmse, reduced_mae = calculate_metrics(
    test[TARGET],
    reduced_ols_predictions
)

# Save ablation predictions
ablation_predictions = pd.DataFrame({
    "forecast_origin_date": test["date"],
    "actual": test[TARGET],
    "Full_OLS": full_ols_predictions,
    "OLS_without_US10Y": reduced_ols_predictions
})

ablation_predictions.to_csv(
    DATA_DIR / "robustness_ablation_predictions.csv",
    index=False
)

# Calculate percentage changes
rmse_change = (
    (reduced_rmse / full_rmse) - 1
) * 100

mae_change = (
    (reduced_mae / full_mae) - 1
) * 100

ablation_results = pd.DataFrame([
    {
        "Specification": "Full OLS",
        "Number_of_Predictors": len(FEATURES),
        "RMSE": full_rmse,
        "MAE": full_mae
    },
    {
        "Specification": "OLS without US 10Y",
        "Number_of_Predictors": len(ABLATION_FEATURES),
        "RMSE": reduced_rmse,
        "MAE": reduced_mae
    }
])

ablation_results.to_csv(
    DATA_DIR / "robustness_ablation_results.csv",
    index=False
)

print("\nFULL OLS")
print("RMSE:", round(full_rmse, 6))
print("MAE:", round(full_mae, 6))

print("\nOLS WITHOUT US 10Y")
print("RMSE:", round(reduced_rmse, 6))
print("MAE:", round(reduced_mae, 6))

print("\nEffect of removing US 10Y:")
print("RMSE change (%):", round(rmse_change, 4))
print("MAE change (%):", round(mae_change, 4))

if rmse_change > 0:
    print(
        "Removing US 10Y worsens forecasting performance."
    )
elif rmse_change < 0:
    print(
        "Removing US 10Y improves forecasting performance."
    )
else:
    print(
        "Removing US 10Y does not change RMSE."
    )


# ============================================================
# 9. FINAL ROBUSTNESS SUMMARY
# ============================================================

print("\nROBUSTNESS CHECKS COMPLETED")
print("=" * 70)

print("\n1. SUBPERIOD RESULTS")
print(
    subperiod_rmse.to_string(
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n2. DIEBOLD-MARIANO TESTS")
print(
    dm_df[
        [
            "Benchmark",
            "Mean_Loss_Differential",
            "DM_Statistic",
            "P_Value"
        ]
    ].to_string(index=False)
)

print("\n3. FEATURE ABLATION")
print(
    ablation_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nFiles saved:")
print("- robustness_subperiod_results.csv")
print("- robustness_subperiod_rmse.csv")
print("- robustness_subperiod_mae.csv")
print("- robustness_diebold_mariano.csv")
print("- robustness_ablation_results.csv")
print("- robustness_ablation_predictions.csv")

print("\nNo hyperparameters were retuned.")
print("The test period was used only for robustness evaluation.")

print("=" * 70)


# Granger Causality Test for CH10Y

import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

# Load dataset using its full path
df = pd.read_csv(
    r"C:\Users\EduardoBeltrão\Downloads\Project ADA\Processed\master_dataset_model.csv"
)

print("Dataset loaded successfully:", df.shape)

# Dependent variable
target = "d_CH_10Y"

# Explanatory variables
causal_variables = [
    "d_DE_2Y",
    "d_DE_10Y",
    "d_EUR_CHF",
    "d_US_10Y",
    "d_US_2Y",
    "d_VIX"
]

# Store results
granger_results = []

print("\nGRANGER CAUSALITY TESTS")
print("Explanatory variables -> Swiss 10Y yield changes")
print("=" * 75)

for variable in causal_variables:

    gc_data = df[[target, variable]].dropna()

    results = grangercausalitytests(
        gc_data[[target, variable]],
        maxlag=5,
     
    )

    print(f"\n{variable} -> {target}")
    print("-" * 55)

    for lag, result in results.items():

        f_stat = result[0]["ssr_ftest"][0]
        p_value = result[0]["ssr_ftest"][1]

        significance = (
            "***" if p_value < 0.01 else
            "**" if p_value < 0.05 else
            "*" if p_value < 0.10 else ""
        )

        print(
            f"Lag {lag}: F-statistic = {f_stat:.4f}, "
            f"p-value = {p_value:.4f} {significance}"
        )

        granger_results.append({
            "Variable": variable,
            "Lag": lag,
            "F-statistic": f_stat,
            "p-value": p_value
        })

# Create results table
granger_table = pd.DataFrame(granger_results)

print("\nFINAL RESULTS TABLE")
print(granger_table.round(4).to_string(index=False))

# Save results in the Processed folder
granger_table.to_csv(
    r"C:\Users\EduardoBeltrão\Downloads\Project ADA\Processed\granger_causality_results.csv",
    index=False
)

print("\nResults saved successfully.")
print("*** p < 0.01 | ** p < 0.05 | * p < 0.10")
