
# ============================================================
# 22_ols_diagnostics_and_plots.py
#
# OLS FORECAST VISUALISATION AND RESIDUAL DIAGNOSTICS
#
# 1. Actual vs predicted time series
# 2. Actual vs predicted scatter plot
# 3. Residual time series
# 4. Residual distribution and Q-Q plot
# 5. Residual autocorrelation
# 6. OLS coefficient interpretation
# 7. Residual diagnostic tests
# 8. Extreme forecast error analysis
#
# All diagnostics use the final TEST sample.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path("processed") / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

from pathlib import Path
from scipy import stats

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_breuschpagan,
    het_white
)
from statsmodels.stats.stattools import jarque_bera


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"

OUTPUT_DIR = Path("processed") / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "train_sample.csv"
VALIDATION_FILE = DATA_DIR / "validation_sample.csv"
TEST_FILE = DATA_DIR / "test_sample.csv"

PREDICTIONS_FILE = DATA_DIR / "final_test_predictions.csv"
MASTER_FILE = DATA_DIR / "master_dataset_model.csv"
COEFFICIENTS_FILE = DATA_DIR / "final_test_model_coefficients.csv"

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

# Output directory for plots
PLOT_DIR = DATA_DIR / "plots"
PLOT_DIR.mkdir(exist_ok=True)

OUTPUT_DIR = Path("processed") / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11
})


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

coefficients = pd.read_csv(COEFFICIENTS_FILE)

train_validation = pd.concat(
    [train, validation],
    ignore_index=True
).sort_values("date").reset_index(drop=True)

test = test.sort_values("date").reset_index(drop=True)

print("Training + validation:", len(train_validation))
print("Test observations:", len(test))


# ============================================================
# 3. PREPARE ACTUAL AND PREDICTED VALUES
# ============================================================

print("\nPREPARING FORECAST DATA")
print("=" * 70)

if len(test) != len(predictions):
    raise ValueError("Test and prediction samples have different lengths.")

if not np.allclose(
    test[TARGET].to_numpy(),
    predictions["actual"].to_numpy()
):
    raise ValueError("Actual values do not match the test sample.")

if not np.array_equal(
    test["date"].to_numpy(),
    predictions["forecast_origin_date"].to_numpy()
):
    raise ValueError("Forecast dates do not match the test sample.")

# Use actual next Swiss trading dates for the x-axis
if MASTER_FILE.exists():

    master = pd.read_csv(
        MASTER_FILE,
        parse_dates=["date"]
    ).sort_values("date").reset_index(drop=True)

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
        raise ValueError("Some target dates could not be identified.")

else:
    raise FileNotFoundError(
        "master_dataset_model.csv is required to identify target dates."
    )

predictions = predictions.sort_values(
    "target_date"
).reset_index(drop=True)

actual = predictions["actual"].to_numpy()
predicted = predictions["OLS"].to_numpy()

dates = predictions["target_date"]

# Forecast errors: actual minus predicted
residuals = actual - predicted

# Overall forecast evaluation metrics
rmse = np.sqrt(mean_squared_error(actual, predicted))
mae = mean_absolute_error(actual, predicted)

print("Forecast data prepared.")
print("First target date:", dates.min().date())
print("Last target date:", dates.max().date())


# ============================================================
# 4. REFIT OLS ON TRAINING + VALIDATION
# ============================================================

print("\nESTIMATING OLS")
print("=" * 70)

ols = LinearRegression()

ols.fit(
    train_validation[FEATURES],
    train_validation[TARGET]
)

reconstructed_predictions = ols.predict(
    test[FEATURES]
)

# Verify consistency with saved forecasts
if not np.allclose(
    reconstructed_predictions,
    predictions["OLS"].to_numpy(),
    atol=1e-8
):
    raise ValueError(
        "Reconstructed OLS forecasts do not match saved forecasts."
    )

print("OLS model successfully reconstructed.")
print("Intercept:", ols.intercept_)

# Residuals are already calculated from the saved forecasts.
# This ensures consistency with the final evaluation.


# ============================================================
# 5. PLOT 1: ACTUAL VS PREDICTED TIME SERIES
# ============================================================
import matplotlib.dates as mdates

print("\nGENERATING PLOT 1: ACTUAL VS PREDICTED")
print("=" * 70)

fig, ax = plt.subplots(figsize=(6.3, 3.5))

# Highlight March 2023: Credit Suisse episode
ax.axvspan(
    pd.Timestamp("2023-03-01"),
    pd.Timestamp("2023-04-01"),
    color="tab:red",
    alpha=0.12,
    lw=0,
    label="Credit Suisse episode",
    zorder=0
)

# Actual values: darker grey background line
ax.plot(
    dates,
    actual,
    label="Actual",
    color="0.6",
    linewidth=0.6,
    alpha=0.9,
    zorder=1
)

# Predicted values: prominent blue foreground line
ax.plot(
    dates,
    predicted,
    label="OLS predicted",
    color="royalblue",
    linewidth=0.8,
    alpha=0.95,
    zorder=2
)

# Zero reference line
ax.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=0.6,
    alpha=0.5,
    zorder=0
)

# Labels and formatting
ax.set_title(
    "Actual vs Predicted Swiss 10-Year Yield Changes",
    fontsize=9
)

ax.set_xlabel("Target date", fontsize=8)
ax.set_ylabel("Yield change (basis points)", fontsize=8)

# Yearly date ticks
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

ax.tick_params(axis="both", labelsize=8)

# Symmetric y-axis
ax.set_ylim(-30, 30)

# Grid and legend
ax.grid(True, alpha=0.2, linewidth=0.4)

ax.legend(
    fontsize=7,
    frameon=False,
    loc="upper right"
)

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "01_actual_vs_predicted_timeseries.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 2. ACTUAL VS PREDICTED SCATTER PLOT
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from sklearn.metrics import mean_squared_error

actual = np.asarray(actual).flatten()
predicted = np.asarray(predicted).flatten()

# Forecast evaluation metrics
n = len(actual)

rmse_ols = np.sqrt(mean_squared_error(actual, predicted))
rmse_zero = np.sqrt(mean_squared_error(actual, np.zeros(n)))

oos_r2 = 1 - (
    np.sum((actual - predicted) ** 2) /
    np.sum(actual ** 2)
)

correlation = np.corrcoef(actual, predicted)[0, 1]

# Mincer-Zarnowitz regression:
# Actual = alpha + beta * Predicted
mz = linregress(predicted, actual)

intercept = mz.intercept
slope = mz.slope

# Plot
fig, ax = plt.subplots(figsize=(9, 7))

ax.scatter(
    predicted,
    actual,
    alpha=0.35,
    s=18,
    label="Forecast observations"
)

# Set common limits for both reference lines
lower = min(actual.min(), predicted.min())
upper = max(actual.max(), predicted.max())

x_line = np.linspace(lower, upper, 200)

# 45-degree line: perfect forecasts
ax.plot(
    x_line,
    x_line,
    linestyle="--",
    linewidth=1.5,
    label="45-degree line (perfect forecasts)"
)

# Mincer-Zarnowitz fitted regression line
ax.plot(
    x_line,
    intercept + slope * x_line,
    linewidth=2,
    label="Mincer-Zarnowitz fitted line"
)

# Statistics box
stats_text = (
    f"N = {n:,}\n"
    f"OLS RMSE = {rmse_ols:.3f} bp\n"
    f"Zero-change RMSE = {rmse_zero:.3f} bp\n"
    f"Out-of-sample R² = {oos_r2:.3f}\n"
    f"Correlation = {correlation:.3f}\n"
    f"MZ intercept = {intercept:.3f}\n"
    f"MZ slope = {slope:.3f}"
)

ax.text(
    0.03,
    0.97,
    stats_text,
    transform=ax.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        alpha=0.9
    )
)

ax.set_xlabel("Predicted Swiss 10Y yield change (bp)")
ax.set_ylabel("Actual Swiss 10Y yield change (bp)")
ax.set_title("Actual vs Predicted Swiss 10Y Yield Changes")

ax.legend(loc="lower right")
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "02_actual_vs_predicted_scatter.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)



# ============================================================
# 7. PLOT 3: RESIDUAL TIME SERIES
# ============================================================

# ============================================================
# IMPROVED RESIDUAL TIME SERIES
# ============================================================

residual_df = pd.DataFrame({
    "date": pd.to_datetime(dates),
    "residual": residuals
})

# Rolling 60-observation standard deviation
rolling_sd = (
    residual_df["residual"]
    .rolling(window=60, min_periods=20)
    .std()
)

fig, ax = plt.subplots(figsize=(14, 5.5))

ax.plot(
    residual_df["date"],
    residual_df["residual"],
    linewidth=0.8,
    alpha=0.65,
    label="Forecast residuals"
)

# Zero reference line
ax.axhline(
    0,
    linestyle="--",
    linewidth=1.2,
    label="Zero error"
)

# Rolling +/- 2 standard deviation bands
ax.plot(
    residual_df["date"],
    2 * rolling_sd,
    linestyle=":",
    linewidth=1.3,
    label="Rolling +2 SD"
)

ax.plot(
    residual_df["date"],
    -2 * rolling_sd,
    linestyle=":",
    linewidth=1.3,
    label="Rolling -2 SD"
)

# Set x-axis to the actual test sample
ax.set_xlim(
    residual_df["date"].min(),
    residual_df["date"].max()
)

ax.set_xlabel("Date", fontsize = 12)
ax.set_ylabel("Forecast residual (bp)", fontsize = 12)
ax.set_title("OLS Out-of-Sample Forecast Residuals", fontsize=15)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "03_residual_timeseries.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 8. PLOT 4: RESIDUAL DISTRIBUTION
# ============================================================

print("GENERATING PLOT 4: RESIDUAL DISTRIBUTION")

fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    residuals,
    bins=50,
    density=True,
    alpha=0.7,
    edgecolor="black"
)

# Normal distribution with same mean and standard deviation
x_values = np.linspace(
    residuals.min(),
    residuals.max(),
    300
)

normal_density = stats.norm.pdf(
    x_values,
    loc=np.mean(residuals),
    scale=np.std(residuals, ddof=1)
)

ax.plot(
    x_values,
    normal_density,
    linewidth=2,
    label="Normal distribution"
)

ax.set_title("Distribution of OLS Forecast Residuals")

ax.set_xlabel("Residual (basis points)")
ax.set_ylabel("Density")

ax.legend()
fig.tight_layout()

fig.savefig(
    PLOT_DIR / "04_residual_distribution.png"
)

plt.close(fig)


# ============================================================
# 9. PLOT 5: Q-Q PLOT
# ============================================================

print("GENERATING PLOT 5: Q-Q PLOT")

fig, ax = plt.subplots(figsize=(8, 8))

stats.probplot(
    residuals,
    dist="norm",
    plot=ax
)

ax.set_title("Normal Q-Q Plot of OLS Forecast Residuals")
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("Observed residual quantiles")

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "05_residual_qq_plot.png"
)

plt.close(fig)


# ============================================================
# 10. PLOT 6: RESIDUAL AUTOCORRELATION
# ============================================================

print("GENERATING PLOT 6: RESIDUAL AUTOCORRELATION")

fig, ax = plt.subplots(figsize=(12, 5))

sm.graphics.tsa.plot_acf(
    residuals,
    lags=30,
    alpha=0.05,
    ax=ax
)

ax.set_title("Autocorrelation of OLS Forecast Residuals")
ax.set_xlabel("Lag")
ax.set_ylabel("Autocorrelation")

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "06_residual_autocorrelation.png"
)

plt.close(fig)


# ============================================================
# 11. PLOT 7: OLS COEFFICIENTS
# ============================================================

print("GENERATING PLOT 7: OLS COEFFICIENTS")

ols_coefficients = coefficients[
    coefficients["Model"] == "OLS"
].copy()

if len(ols_coefficients) != len(FEATURES):
    raise ValueError(
        "OLS coefficient file does not contain all nine predictors."
    )

ols_coefficients = ols_coefficients.sort_values(
    "Coefficient"
)

# Standardised coefficient:
# coefficient multiplied by predictor standard deviation.
# This expresses the change in target basis points associated
# with a one-standard-deviation increase in the predictor.

feature_std = train_validation[FEATURES].std()

ols_coefficients["Standardised_Coefficient"] = (
    ols_coefficients["Coefficient"]
    * ols_coefficients["Variable"].map(feature_std)
)

ols_coefficients = ols_coefficients.sort_values(
    "Standardised_Coefficient"
)

fig, ax = plt.subplots(figsize=(10, 7))

bars = ax.barh(
    ols_coefficients["Variable"],
    ols_coefficients["Standardised_Coefficient"]
)

# Highlight US 10Y coefficient
for bar, variable in zip(
    bars,
    ols_coefficients["Variable"]
):
    if variable == "d_US_10Y":
        bar.set_color("darkorange")

ax.axvline(
    0,
    linestyle="--",
    linewidth=1
)

ax.set_title(
    "OLS Standardised Coefficients"
)

ax.set_xlabel(
    "Effect on predicted yield change (basis points)\n"
    "for a one-standard-deviation increase in predictor"
)

ax.set_ylabel("Predictor")

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "07_ols_standardised_coefficients.png"
)

plt.close(fig)


# ============================================================
# 12. SAVE COEFFICIENT INTERPRETATION TABLE
# ============================================================

coefficient_table = ols_coefficients[
    [
        "Variable",
        "Coefficient",
        "Standardised_Coefficient"
    ]
].copy()

coefficient_table = coefficient_table.sort_values(
    "Standardised_Coefficient",
    key=abs,
    ascending=False
)

coefficient_table.to_csv(
    DATA_DIR / "ols_coefficient_interpretation.csv",
    index=False
)

print("\nOLS COEFFICIENTS")
print("=" * 70)

print(
    coefficient_table.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# 13. RESIDUAL AUTOCORRELATION TEST
# ============================================================

print("\nRESIDUAL AUTOCORRELATION TEST")
print("=" * 70)

ljung_box = acorr_ljungbox(
    residuals,
    lags=[5, 10, 20, 30],
    return_df=True
)

print(ljung_box)

ljung_box.to_csv(
    DATA_DIR / "ols_ljung_box_test.csv"
)


# ============================================================
# 14. HETEROSKEDASTICITY TESTS
# ============================================================

print("\nHETEROSKEDASTICITY TESTS")
print("=" * 70)

# Breusch-Pagan and White tests use the test-period predictors.
# They examine whether forecast residual variance is associated
# with the included predictors.

test_exog = sm.add_constant(
    test[FEATURES],
    has_constant="add"
)

bp_result = het_breuschpagan(
    residuals,
    test_exog
)

white_result = het_white(
    residuals,
    test_exog
)

hetero_results = pd.DataFrame([
    {
        "Test": "Breusch-Pagan",
        "LM statistic": bp_result[0],
        "LM p-value": bp_result[1],
        "F statistic": bp_result[2],
        "F p-value": bp_result[3]
    },
    {
        "Test": "White",
        "LM statistic": white_result[0],
        "LM p-value": white_result[1],
        "F statistic": white_result[2],
        "F p-value": white_result[3]
    }
])

print(hetero_results.to_string(index=False))

hetero_results.to_csv(
    DATA_DIR / "ols_heteroskedasticity_tests.csv",
    index=False
)


# ============================================================
# 15. NORMALITY TEST
# ============================================================

print("\nRESIDUAL NORMALITY TEST")
print("=" * 70)

jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(
    residuals
)

normality_results = pd.DataFrame([{
    "Jarque_Bera_Statistic": jb_stat,
    "P_Value": jb_pvalue,
    "Skewness": skewness,
    "Kurtosis": kurtosis
}])

print(normality_results.to_string(index=False))

normality_results.to_csv(
    DATA_DIR / "ols_normality_test.csv",
    index=False
)


# ============================================================
# 16. EXTREME OBSERVATION ANALYSIS
# ============================================================

print("\nEXTREME OBSERVATION ANALYSIS")
print("=" * 70)

squared_errors = residuals ** 2
absolute_errors = np.abs(residuals)

n = len(residuals)

# Top 1% and top 5% observations by absolute forecast error
top_1_count = max(1, int(np.ceil(n * 0.01)))
top_5_count = max(1, int(np.ceil(n * 0.05)))

sorted_indices = np.argsort(absolute_errors)[::-1]

top_1_indices = sorted_indices[:top_1_count]
top_5_indices = sorted_indices[:top_5_count]

total_squared_error = np.sum(squared_errors)

top_1_share = (
    np.sum(squared_errors[top_1_indices])
    / total_squared_error
) * 100

top_5_share = (
    np.sum(squared_errors[top_5_indices])
    / total_squared_error
) * 100

# RMSE after excluding extreme observations.
# This is diagnostic only, not a replacement for the official RMSE.
keep_99 = np.ones(n, dtype=bool)
keep_99[top_1_indices] = False

rmse_without_top_1 = np.sqrt(
    np.mean(squared_errors[keep_99])
)

# Identify observations beyond three standard deviations
residual_std = np.std(residuals, ddof=1)
outlier_threshold = 3 * residual_std

outlier_indices = np.where(
    absolute_errors > outlier_threshold
)[0]

extreme_results = pd.DataFrame([
    {
        "Measure": "Top 1% squared-error contribution",
        "Value": top_1_share
    },
    {
        "Measure": "Top 5% squared-error contribution",
        "Value": top_5_share
    },
    {
        "Measure": "Official test RMSE",
        "Value": rmse
    },
    {
        "Measure": "RMSE excluding top 1% absolute errors",
        "Value": rmse_without_top_1
    },
    {
        "Measure": "Number of residuals beyond 3 SD",
        "Value": len(outlier_indices)
    },
    {
        "Measure": "Maximum absolute residual",
        "Value": np.max(absolute_errors)
    }
])

print(extreme_results.to_string(index=False))

extreme_results.to_csv(
    DATA_DIR / "ols_extreme_error_analysis.csv",
    index=False
)

# Save the largest forecast errors for inspection
extreme_observations = predictions.iloc[
    sorted_indices[:top_5_count]
].copy()

extreme_observations["residual"] = residuals[
    sorted_indices[:top_5_count]
]

extreme_observations["absolute_residual"] = (
    np.abs(extreme_observations["residual"])
)

extreme_observations["squared_error"] = (
    extreme_observations["residual"] ** 2
)

extreme_observations.to_csv(
    DATA_DIR / "ols_largest_forecast_errors.csv",
    index=False
)


# ============================================================
# 17. PLOT 8: EXTREME FORECAST ERRORS
# ============================================================

print("\nGENERATING PLOT 8: EXTREME ERRORS")

fig, ax = plt.subplots(figsize=(15, 5))

ax.plot(
    dates,
    residuals,
    linewidth=0.8,
    label="OLS residual"
)

ax.axhline(
    0,
    linestyle="--",
    linewidth=1
)

ax.axhline(
    outlier_threshold,
    linestyle=":",
    label="+/- 3 standard deviations"
)

ax.axhline(
    -outlier_threshold,
    linestyle=":"
)

if len(outlier_indices) > 0:

    ax.scatter(
        dates.iloc[outlier_indices],
        residuals[outlier_indices],
        s=25,
        label="Residuals beyond 3 SD",
        zorder=3
    )

ax.set_title("Extreme OLS Forecast Errors")

ax.set_xlabel("Target date")
ax.set_ylabel("Residual (basis points)")

ax.legend()
fig.tight_layout()

fig.savefig(
    PLOT_DIR / "08_extreme_forecast_errors.png"
)

plt.close(fig)


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\nOLS DIAGNOSTICS COMPLETED")
print("=" * 70)

print("\nFORECAST PERFORMANCE")
print("RMSE:", round(rmse, 6))
print("MAE:", round(mae, 6))
print("Correlation:", round(correlation, 6))

print("\nDIAGNOSTIC TESTS")
print("Ljung-Box p-value (10 lags):",
      round(ljung_box.loc[10, "lb_pvalue"], 6))

print("Breusch-Pagan p-value:",
      round(bp_result[1], 6))

print("White test p-value:",
      round(white_result[1], 6))

print("Jarque-Bera p-value:",
      round(jb_pvalue, 6))

print("\nEXTREME ERRORS")
print("Top 1% squared-error share:", round(top_1_share, 2), "%")
print("Top 5% squared-error share:", round(top_5_share, 2), "%")

print("\nPLOTS SAVED IN:")
print(PLOT_DIR)

print("\nGENERATED PLOTS:")
for filename in sorted(PLOT_DIR.glob("*.png")):
    print("-", filename.name)

print("\nADDITIONAL FILES:")
print("- ols_coefficient_interpretation.csv")
print("- ols_ljung_box_test.csv")
print("- ols_heteroskedasticity_tests.csv")
print("- ols_normality_test.csv")
print("- ols_extreme_error_analysis.csv")
print("- ols_largest_forecast_errors.csv")

print("\nThe original final test evaluation remains unchanged.")
print("=" * 70)
