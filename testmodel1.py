"""
Econometrics Diagnostics + Visuals (Python)
Works best in a notebook. Designed for your cleaned CSV.

What it does (with plots):
- Correlation matrix + VIF (multicollinearity)
- White + Breusch–Pagan (heteroskedasticity)
- Durbin–Watson + Breusch–Godfrey (autocorrelation; meaningful mainly for time series)
- Jarque–Bera + QQ plot (normality)
- Ramsey RESET (specification)
- Unit roots: ADF + KPSS (+ PP if `arch` is installed) — meaningful mainly for time series
- Structural breaks: Chow test (requires a time/break variable)
- Stability: CUSUM / CUSUMSQ (requires time ordering)

NOTE:
Your dataset looks CROSS-SECTIONAL (no date/time column). In that case:
- Autocorrelation, unit roots, breaks, CUSUM are generally NOT applicable.
This script will detect this and either skip or run “only if time column exists”.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

import statsmodels.api as sm
import statsmodels.formula.api as smf

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.graphics.regressionplots import plot_leverage_resid2, influence_plot
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    het_white,
    acorr_breusch_godfrey,
    linear_reset,
    breaks_cusumolsresid,
)
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf

from statsmodels.tsa.stattools import adfuller, kpss

# ---------- USER SETTINGS ----------
CSV_PATH = "final_cleaned_refined_survey_data.csv"  # <-- change if needed
Y = "income_growth_pct"  # dependent variable

# choose regressors (edit freely)
X_LIST = [
    "Inflation_Stress_Scale",
    "Weekly_Upskill_Hours",
    "Monthly_Upskill_Spend_INR",
    "Q('Invest_Monthly (1=Yes)')",     # column has parentheses -> use Q(...)
    "Savings_Impact_Scale",
    "job_stability_dummy",
    "Age",
    "City_Tier_Code",
    "Education_Code",
    "Q('Pre_MBA_Exp (1=Yes)')"
]

# OPTIONAL: if you have a date-like column, put its name here (else keep None)
TIME_COL = None  # e.g., "Date" or "Year"
# If you want a Chow break, give a value of TIME_COL, e.g. 2020 or "2020-03-01"
CHOW_BREAK_VALUE = None
# Save rich outputs (tables, summaries, plots)
SAVE_OUTPUTS = True
# Output folder (a timestamped run directory will be created inside)
OUTPUT_DIR = "outputs"
# -----------------------------------


def safe_read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def build_model_df(df: pd.DataFrame, y: str, x_list: list) -> pd.DataFrame:
    """
    Prepares data for regression: keeps y + x, coerces numeric where possible, drops missing.
    """
    # If user used Q('col') in formula list, extract raw column names for cleaning
    raw_cols = [y]
    for x in x_list:
        if x.startswith("Q('") and x.endswith("')"):
            raw_cols.append(x[3:-2])
        else:
            raw_cols.append(x)

    # Keep only those columns if present
    cols_present = [c for c in raw_cols if c in df.columns]
    missing = sorted(set(raw_cols) - set(cols_present))
    if missing:
        print("⚠️ Missing columns (skipped):", missing)

    d = df[cols_present].copy()

    # Coerce numerics (non-numeric becomes NaN)
    for c in d.columns:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # Drop rows with NA in y or any X used
    d = d.dropna()

    return d


def run_ols(df_model: pd.DataFrame, y: str, x_list: list):
    """
    Runs OLS using formula API, returns fitted model.
    """
    # Keep only X terms that exist (in raw form)
    valid_terms = []
    for x in x_list:
        raw = x[3:-2] if (x.startswith("Q('") and x.endswith("')")) else x
        if raw in df_model.columns:
            valid_terms.append(x)

    formula = f"{y} ~ " + " + ".join(valid_terms)
    model = smf.ols(formula, data=df_model).fit()
    return model


def ensure_run_dir() -> str:
    if not SAVE_OUTPUTS:
        return ""
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUTPUT_DIR, f"run_{run_tag}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


RUN_DIR = ensure_run_dir()


def save_fig(name: str):
    if not SAVE_OUTPUTS:
        return
    path = os.path.join(RUN_DIR, f"{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def start_report():
    if not SAVE_OUTPUTS:
        return None
    report_path = os.path.join(RUN_DIR, "report.txt")
    report_file = open(report_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, report_file)
    sys.stderr = Tee(sys.__stderr__, report_file)
    print("=== Econometrics Diagnostics Report ===")
    print("Run timestamp:", datetime.now().isoformat())
    print("CSV:", CSV_PATH)
    print("Y:", Y)
    print("X_LIST:", X_LIST)
    print("TIME_COL:", TIME_COL)
    print("CHOW_BREAK_VALUE:", CHOW_BREAK_VALUE)
    return report_file


def end_report(report_file):
    if report_file is None:
        return
    report_file.flush()
    report_file.close()
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__


def corr_heatmap(df_model: pd.DataFrame, title="Correlation matrix"):
    corr = df_model.corr(numeric_only=True)
    plt.figure()
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title(title)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    plt.tight_layout()
    save_fig("correlation_matrix")
    plt.show()


def compute_vif(df_model: pd.DataFrame, x_cols: list) -> pd.DataFrame:
    X = df_model[x_cols].copy()
    X = sm.add_constant(X, has_constant="add")
    vifs = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vifs.append((col, variance_inflation_factor(X.values, i)))
    return pd.DataFrame(vifs, columns=["variable", "VIF"]).sort_values("VIF", ascending=False)


def plot_residual_diagnostics(model):
    resid = model.resid
    fitted = model.fittedvalues

    # Actual vs Fitted
    plt.figure()
    plt.scatter(fitted, model.model.endog)
    plt.plot([fitted.min(), fitted.max()], [fitted.min(), fitted.max()], color="red", linewidth=1)
    plt.title("Actual vs Fitted")
    plt.xlabel("Fitted values")
    plt.ylabel("Actual values")
    plt.tight_layout()
    save_fig("actual_vs_fitted")
    plt.show()

    # Residuals vs Fitted
    plt.figure()
    plt.scatter(fitted, resid)
    plt.axhline(0)
    plt.title("Residuals vs Fitted")
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.tight_layout()
    save_fig("residuals_vs_fitted")
    plt.show()

    # Scale-Location (sqrt(|resid|) vs fitted)
    plt.figure()
    plt.scatter(fitted, np.sqrt(np.abs(resid)))
    plt.title("Scale-Location")
    plt.xlabel("Fitted values")
    plt.ylabel("sqrt(|Residuals|)")
    plt.tight_layout()
    save_fig("scale_location")
    plt.show()

    # QQ plot
    plt.figure()
    qqplot(resid, line="45", fit=True)
    plt.title("QQ Plot of Residuals")
    plt.tight_layout()
    save_fig("qq_plot")
    plt.show()

    # Histogram
    plt.figure()
    plt.hist(resid, bins=20)
    plt.title("Residual Histogram")
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.tight_layout()
    save_fig("residual_histogram")
    plt.show()

    # KDE of residuals
    plt.figure()
    try:
        kde = stats.gaussian_kde(resid)
        xs = np.linspace(resid.min(), resid.max(), 200)
        plt.plot(xs, kde(xs))
        plt.title("Residual Density (KDE)")
        plt.xlabel("Residual")
        plt.ylabel("Density")
        plt.tight_layout()
        save_fig("residual_kde")
        plt.show()
    except Exception as e:
        print("KDE plot skipped:", e)

    # Leverage vs Residuals^2
    plt.figure()
    try:
        plot_leverage_resid2(model)
        plt.title("Leverage vs Residuals^2")
        plt.tight_layout()
        save_fig("leverage_resid2")
        plt.show()
    except Exception as e:
        print("Leverage plot skipped:", e)

    # Influence plot (Cook's distance)
    plt.figure()
    try:
        influence_plot(model, criterion="cooks")
        plt.title("Influence Plot (Cook's Distance)")
        plt.tight_layout()
        save_fig("influence_plot")
        plt.show()
    except Exception as e:
        print("Influence plot skipped:", e)


def heteroskedasticity_tests(model):
    resid = model.resid
    exog = model.model.exog  # includes constant

    bp = het_breuschpagan(resid, exog)
    white = het_white(resid, exog)

    bp_labels = ["LM stat", "LM p-value", "F stat", "F p-value"]
    white_labels = ["LM stat", "LM p-value", "F stat", "F p-value"]

    print("\n--- Heteroskedasticity ---")
    print("Breusch–Pagan:", dict(zip(bp_labels, bp)))
    print("White:", dict(zip(white_labels, white)))


def autocorrelation_tests(model, max_lag=4):
    resid = model.resid
    dw = durbin_watson(resid)
    print("\n--- Autocorrelation (mostly time-series) ---")
    print("Durbin–Watson:", float(dw))

    # Breusch–Godfrey
    try:
        bg = acorr_breusch_godfrey(model, nlags=max_lag)
        bg_labels = ["LM stat", "LM p-value", "F stat", "F p-value"]
        print(f"Breusch–Godfrey (lags={max_lag}):", dict(zip(bg_labels, bg)))
    except Exception as e:
        print("Breusch–Godfrey failed:", e)

    # ACF plot (only meaningful if observations are ordered in time)
    plt.figure()
    plot_acf(resid, lags=20)
    plt.title("ACF of Residuals (meaningful for time series)")
    plt.tight_layout()
    save_fig("acf_residuals")
    plt.show()


def normality_tests(model):
    jb_stat, jb_p, skew, kurt = jarque_bera(model.resid)
    print("\n--- Normality of residuals ---")
    print({"JB stat": float(jb_stat), "JB p-value": float(jb_p), "skew": float(skew), "kurtosis": float(kurt)})


def reset_test(model, power=2):
    """
    Ramsey RESET. power=2 adds fitted^2, power=3 adds fitted^2+fitted^3, etc.
    """
    print("\n--- Ramsey RESET ---")
    rst = linear_reset(model, power=power, use_f=True)
    print({"F stat": float(rst.fvalue), "p-value": float(rst.pvalue), "df_num": int(rst.df_num), "df_denom": int(rst.df_denom)})


def unit_root_tests(series: pd.Series, name: str):
    """
    ADF and KPSS. PP if arch is installed.
    Note: these are meaningful for time series, not cross-sectional.
    """
    s = series.dropna().astype(float)
    print(f"\n--- Unit root tests for {name} (time-series only) ---")

    # ADF
    adf = adfuller(s, autolag="AIC")
    print({"ADF stat": float(adf[0]), "ADF p-value": float(adf[1]), "lags": int(adf[2]), "nobs": int(adf[3])})

    # KPSS
    try:
        kps = kpss(s, regression="c", nlags="auto")
        print({"KPSS stat": float(kps[0]), "KPSS p-value": float(kps[1]), "lags": int(kps[2])})
    except Exception as e:
        print("KPSS failed:", e)

    # Phillips–Perron (optional)
    try:
        from arch.unitroot import PhillipsPerron
        pp = PhillipsPerron(s)
        print({"PP stat": float(pp.stat), "PP p-value": float(pp.pvalue)})
    except Exception:
        print("PP test skipped (install `arch` to enable): pip install arch")


def chow_test(df_ts: pd.DataFrame, y: str, x_cols: list, break_index: int):
    """
    Classic Chow test at a known break (by row index in a time-sorted dataset).
    """
    # Full sample
    X_full = sm.add_constant(df_ts[x_cols])
    y_full = df_ts[y]
    m_full = sm.OLS(y_full, X_full).fit()
    rss_full = np.sum(m_full.resid**2)

    # Split
    df1 = df_ts.iloc[:break_index].copy()
    df2 = df_ts.iloc[break_index:].copy()

    X1 = sm.add_constant(df1[x_cols])
    y1 = df1[y]
    m1 = sm.OLS(y1, X1).fit()
    rss1 = np.sum(m1.resid**2)

    X2 = sm.add_constant(df2[x_cols])
    y2 = df2[y]
    m2 = sm.OLS(y2, X2).fit()
    rss2 = np.sum(m2.resid**2)

    k = X_full.shape[1]          # parameters incl const
    n1, n2 = len(df1), len(df2)

    # Chow F
    num = (rss_full - (rss1 + rss2)) / k
    den = (rss1 + rss2) / (n1 + n2 - 2 * k)
    F = num / den
    p = 1 - stats.f.cdf(F, k, n1 + n2 - 2 * k)

    return F, p


def cusum_tests(model):
    """
    CUSUM test on OLS residuals (time-ordered data required).
    """
    print("\n--- Stability (CUSUM) (time-series only) ---")
    stat, pvalue, crit = breaks_cusumolsresid(model.resid, ddof=model.df_model + 1)
    print({"CUSUM stat": float(stat), "p-value": float(pvalue), "crit_values": crit})


def exploratory_plots(df_model: pd.DataFrame, y: str, x_cols: list, model):
    # Scatter matrix for overall structure
    try:
        axes = pd.plotting.scatter_matrix(df_model[[y] + x_cols], figsize=(10, 10), diagonal="kde")
        for ax in axes.ravel():
            ax.set_xlabel(ax.get_xlabel(), fontsize=7)
            ax.set_ylabel(ax.get_ylabel(), fontsize=7)
        plt.suptitle("Scatter Matrix (Y + X)", fontsize=10)
        plt.tight_layout()
        save_fig("scatter_matrix")
        plt.show()
    except Exception as e:
        print("Scatter matrix skipped:", e)

    # Boxplots for distributions
    try:
        plt.figure(figsize=(10, 6))
        df_model[[y] + x_cols].plot(kind="box", vert=False)
        plt.title("Variable Distributions (Boxplots)")
        plt.tight_layout()
        save_fig("boxplots")
        plt.show()
    except Exception as e:
        print("Boxplots skipped:", e)

    # Residuals vs each regressor
    try:
        resid = model.resid
        for col in x_cols:
            plt.figure()
            plt.scatter(df_model[col], resid)
            plt.axhline(0)
            plt.title(f"Residuals vs {col}")
            plt.xlabel(col)
            plt.ylabel("Residuals")
            plt.tight_layout()
            save_fig(f"residuals_vs_{col}")
            plt.show()
    except Exception as e:
        print("Residuals vs X plots skipped:", e)


# =========================
# RUN EVERYTHING
# =========================
report_file = start_report()
df = safe_read_csv(CSV_PATH)

# Build model dataset and fit
df_model = build_model_df(df, Y, X_LIST)
model = run_ols(df_model, Y, X_LIST)

print("\n=== Data Overview ===")
print("Raw data shape:", df.shape)
print("Columns:", list(df.columns))
print("Model data shape (after cleaning):", df_model.shape)

print(model.summary())
if SAVE_OUTPUTS:
    model.summary2().tables[1].to_csv(os.path.join(RUN_DIR, "ols_coefficients.csv"))

# Determine X columns (raw names) used in VIF/correlation
x_raw = []
for x in X_LIST:
    raw = x[3:-2] if (x.startswith("Q('") and x.endswith("')")) else x
    if raw in df_model.columns:
        x_raw.append(raw)

# --- Multicollinearity ---
print("\n=== Multicollinearity ===")
corr_heatmap(df_model[[Y] + x_raw], title="Correlation matrix (Y + X)")
vif_table = compute_vif(df_model, x_raw)
print(vif_table.to_string(index=False))
if SAVE_OUTPUTS:
    vif_table.to_csv(os.path.join(RUN_DIR, "vif_table.csv"), index=False)

# --- Exploratory visuals (richer) ---
exploratory_plots(df_model, Y, x_raw, model)

# --- Residual plots + Normality ---
plot_residual_diagnostics(model)
normality_tests(model)

# --- Heteroskedasticity ---
heteroskedasticity_tests(model)

# --- Specification ---
reset_test(model, power=2)

# --- Autocorrelation (only meaningful if time ordered) ---
autocorrelation_tests(model, max_lag=4)

# --- Robust SE (recommended if heteroskedasticity present) ---
print("\n=== OLS with White robust SE ===")
rob = model.get_robustcov_results(cov_type="HC1")
print(rob.summary())
if SAVE_OUTPUTS:
    rob.summary2().tables[1].to_csv(os.path.join(RUN_DIR, "ols_coefficients_robust.csv"))

# --- Time-series-only block ---
if TIME_COL is not None and TIME_COL in df.columns:
    # Sort by time column
    df_ts = df_model.copy()
    df_ts[TIME_COL] = df.loc[df_model.index, TIME_COL]
    df_ts = df_ts.sort_values(TIME_COL)

    # Unit roots (only makes sense for time series)
    unit_root_tests(df_ts[Y], Y)
    for col in x_raw[:3]:  # test a few key regressors
        unit_root_tests(df_ts[col], col)

    # Structural breaks (Chow test) if you provide CHOW_BREAK_VALUE
    if CHOW_BREAK_VALUE is not None:
        # find first index where TIME_COL >= break value
        break_idx = df_ts.index[df_ts[TIME_COL] >= CHOW_BREAK_VALUE]
        if len(break_idx) > 0:
            # convert to position
            pos = df_ts.reset_index(drop=True).index[df_ts.reset_index(drop=True)[TIME_COL] >= CHOW_BREAK_VALUE][0]
            F, p = chow_test(df_ts.reset_index(drop=True), Y, x_raw, pos)
            print("\n--- Structural break (Chow) ---")
            print({"break_value": CHOW_BREAK_VALUE, "F stat": float(F), "p-value": float(p)})
        else:
            print("\nChow test skipped: break value not found in TIME_COL range.")

    # Stability tests
    cusum_tests(model)

else:
    print("\nℹ️ TIME_COL not provided / not found -> Skipping Unit roots, Structural breaks, CUSUM/CUSUMSQ.")
    print("   These are generally not appropriate for cross-sectional survey data anyway.")

end_report(report_file)
