import io
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    het_white,
    acorr_breusch_godfrey,
    linear_reset,
    breaks_cusumolsresid,
)
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller, kpss, acf


# -------------------------------
# Utilities
# -------------------------------
def safe_read_csv(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return None
    return pd.read_csv(uploaded_file)


def build_model_df(df: pd.DataFrame, y: str, x_list: list) -> pd.DataFrame:
    raw_cols = [y] + x_list
    cols_present = [c for c in raw_cols if c in df.columns]
    d = df[cols_present].copy()
    for c in d.columns:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna()
    return d


def run_ols(df_model: pd.DataFrame, y: str, x_list: list):
    def safe_term(col):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", col):
            return col
        return f'Q("{col}")'

    y_term = safe_term(y)
    x_terms = [safe_term(x) for x in x_list]
    formula = f"{y_term} ~ " + " + ".join(x_terms)
    model = smf.ols(formula, data=df_model).fit()
    return model


def compute_vif(df_model: pd.DataFrame, x_cols: list) -> pd.DataFrame:
    X = df_model[x_cols].copy()
    X = sm.add_constant(X, has_constant="add")
    vifs = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vifs.append((col, variance_inflation_factor(X.values, i)))
    return pd.DataFrame(vifs, columns=["variable", "VIF"]).sort_values("VIF", ascending=False)


def correlation_heatmap(df_model: pd.DataFrame):
    corr = df_model.corr(numeric_only=True)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmid=0,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
        )
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=450)
    return fig


def residual_plots(model):
    resid = model.resid
    fitted = model.fittedvalues
    actual = model.model.endog

    fig_actual_fitted = px.scatter(
        x=fitted, y=actual, labels={"x": "Fitted", "y": "Actual"}
    )
    fig_actual_fitted.add_shape(
        type="line",
        x0=fitted.min(),
        y0=fitted.min(),
        x1=fitted.max(),
        y1=fitted.max(),
        line=dict(color="red"),
    )
    fig_actual_fitted.update_layout(title="Actual vs Fitted")

    fig_resid_fitted = px.scatter(
        x=fitted, y=resid, labels={"x": "Fitted", "y": "Residuals"}
    )
    fig_resid_fitted.add_hline(y=0, line_color="black")
    fig_resid_fitted.update_layout(title="Residuals vs Fitted")

    fig_scale_loc = px.scatter(
        x=fitted, y=np.sqrt(np.abs(resid)), labels={"x": "Fitted", "y": "sqrt(|Residuals|)"}
    )
    fig_scale_loc.update_layout(title="Scale-Location")

    fig_hist = px.histogram(resid, nbins=25, title="Residual Histogram")

    kde_x = np.linspace(resid.min(), resid.max(), 200)
    try:
        kde = statsmodels_kde(resid, kde_x)
        fig_kde = go.Figure(data=go.Scatter(x=kde_x, y=kde, mode="lines"))
        fig_kde.update_layout(title="Residual Density (KDE)", xaxis_title="Residual", yaxis_title="Density")
    except Exception:
        fig_kde = None

    leverage = model.get_influence().hat_matrix_diag
    cooks = model.get_influence().cooks_distance[0]
    fig_influence = px.scatter(
        x=leverage,
        y=resid**2,
        size=cooks,
        labels={"x": "Leverage", "y": "Residuals^2"},
        title="Influence (Cook's Distance size)",
    )

    return fig_actual_fitted, fig_resid_fitted, fig_scale_loc, fig_hist, fig_kde, fig_influence


def statsmodels_kde(values, xs):
    kde = stats.gaussian_kde(values)
    return kde(xs)


def qq_plot(model):
    resid = np.sort(model.resid)
    n = len(resid)
    theoretical = stats_norm_ppf((np.arange(1, n + 1) - 0.5) / n)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=theoretical, y=resid, mode="markers"))
    min_q = min(theoretical.min(), resid.min())
    max_q = max(theoretical.max(), resid.max())
    fig.add_trace(go.Scatter(x=[min_q, max_q], y=[min_q, max_q], mode="lines", line=dict(color="red")))
    fig.update_layout(title="QQ Plot", xaxis_title="Theoretical Quantiles", yaxis_title="Sample Quantiles")
    return fig


def stats_norm_ppf(p):
    from scipy import stats

    return stats.norm.ppf(p)


def autocorr_acf_plot(resid, lags=20):
    vals = acf(resid, nlags=lags, fft=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(range(len(vals))), y=vals))
    fig.update_layout(title="ACF of Residuals", xaxis_title="Lag", yaxis_title="ACF")
    return fig


def detect_time_series(df: pd.DataFrame):
    time_cols = [c for c in df.columns if any(k in c.lower() for k in ["date", "time", "year", "month"])]
    if not time_cols:
        return None
    return time_cols[0]


def format_test_result(name, labels, values):
    return {"test": name, **{label: value for label, value in zip(labels, values)}}


# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="Econometrics Diagnostics Dashboard", layout="wide")
px.defaults.template = "plotly_white"
st.title("📊 Econometrics Diagnostics Dashboard")
st.caption("MBA-level, publication-ready diagnostics with managerial interpretation.")

# ---- Fixed configuration (no user prompts) ----
CSV_PATH = "final_cleaned_refined_survey_data.csv"
Y_COL = "income_growth_pct"
X_COLS = [
    "Inflation_Stress_Scale",
    "Weekly_Upskill_Hours",
    "Monthly_Upskill_Spend_INR",
    "Invest_Monthly (1=Yes)",
    "Savings_Impact_Scale",
    "job_stability_dummy",
    "Age",
    "City_Tier_Code",
    "Education_Code",
    "Pre_MBA_Exp (1=Yes)",
]
ROBUST_SE = True
TIME_SERIES_DIAGNOSTICS = True
TIME_COL = None
CHOW_BREAK_VALUE = None

csv_file = Path(CSV_PATH)
if not csv_file.exists():
    st.error(f"CSV not found: {CSV_PATH}")
    st.stop()

try:
    df = pd.read_csv(CSV_PATH)
except Exception as e:
    st.error(f"Failed to read CSV: {e}")
    st.stop()

st.success(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")

with st.expander("🔍 Data Preview"):
    st.dataframe(df.head(10), use_container_width=True)

with st.expander("📌 Summary Statistics"):
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

missing_cols = [c for c in [Y_COL] + X_COLS if c not in df.columns]
if missing_cols:
    st.error(f"Missing required columns: {missing_cols}")
    st.stop()

time_col = TIME_COL
time_series_applicable = time_col is not None and time_col in df.columns and TIME_SERIES_DIAGNOSTICS
break_value = CHOW_BREAK_VALUE

df_model = build_model_df(df, Y_COL, X_COLS)
model = run_ols(df_model, Y_COL, X_COLS)

if ROBUST_SE:
    rob = model.get_robustcov_results(cov_type="HC1")
else:
    rob = None

resid = model.resid
exog = model.model.exog
bp = het_breuschpagan(resid, exog)
white = het_white(resid, exog)
jb_stat, jb_p, skew, kurt = jarque_bera(resid)
rst = linear_reset(model, power=2, use_f=True)
dw = durbin_watson(resid)
try:
    bg = acorr_breusch_godfrey(model, nlags=4)
except Exception:
    bg = None

summary_table = model.summary2().tables[1]

key_metrics = {
    "R²": model.rsquared,
    "Adj. R²": model.rsquared_adj,
    "F-stat": model.fvalue,
    "Prob (F-stat)": model.f_pvalue,
    "N": int(model.nobs),
}

diagnostics = {
    "Durbin-Watson": dw,
    "JB stat": jb_stat,
    "JB p-value": jb_p,
    "BP p-value": bp[1],
    "White p-value": white[1],
    "RESET p-value": rst.pvalue,
}
diag_df = pd.DataFrame([diagnostics])

st.caption("Using fixed configuration (no user inputs).")

tabs = st.tabs(
    [
        "Model Overview",
        "Multicollinearity",
        "Residual Diagnostics",
        "Normality Tests",
        "Heteroskedasticity",
        "Autocorrelation",
        "Model Specification",
        "Time-Series Diagnostics",
        "Managerial Interpretation",
        "Downloads",
    ]
)

# TAB 1: Model Overview
with tabs[0]:
    st.subheader("📈 OLS Regression Summary")
    st.dataframe(summary_table, use_container_width=True)
    cols = st.columns(5)
    for i, (k, v) in enumerate(key_metrics.items()):
        cols[i].metric(k, f"{v:.4f}" if isinstance(v, float) else v)

    st.info(
        "Overall model quality depends on explanatory power (R²) and statistical significance (F-stat). "
        "High R² with significant F-stat indicates good fit, but practical significance should be considered."
    )

# TAB 2: Multicollinearity
with tabs[1]:
    st.subheader("🔗 Correlation Matrix & VIF")
    fig_corr = correlation_heatmap(df_model[[Y_COL] + X_COLS])
    st.plotly_chart(fig_corr, use_container_width=True)

    vif_table = compute_vif(df_model, X_COLS)
    vif_table["Risk"] = pd.cut(
        vif_table["VIF"],
        bins=[0, 5, 10, np.inf],
        labels=["Low", "Moderate", "High"],
    )
    st.dataframe(vif_table, use_container_width=True)
    with st.expander("What this test checks"):
        st.write(
            "Multicollinearity inflates standard errors and makes coefficient estimates unstable. "
            "VIF > 10 is a strong warning; VIF 5–10 suggests moderate concern."
        )
    st.info(
        "VIF > 10 indicates serious multicollinearity risk. "
        "Moderate VIF (5–10) suggests some redundancy, which can inflate SE."
    )

# TAB 3: Residual Diagnostics
with tabs[2]:
    st.subheader("🧪 Residual Diagnostics")
    figs = residual_plots(model)
    st.plotly_chart(figs[0], use_container_width=True)
    st.plotly_chart(figs[1], use_container_width=True)
    st.plotly_chart(figs[2], use_container_width=True)
    st.plotly_chart(figs[5], use_container_width=True)
    st.info(
        "Check linearity (residuals vs fitted), homoscedasticity (scale-location), "
        "and influence points (Cook’s distance)."
    )

# TAB 4: Normality Tests
with tabs[3]:
    st.subheader("📊 Normality of Residuals")
    st.plotly_chart(figs[3], use_container_width=True)
    if figs[4] is not None:
        st.plotly_chart(figs[4], use_container_width=True)
    qq_fig = qq_plot(model)
    st.plotly_chart(qq_fig, use_container_width=True)

    st.write({"JB stat": jb_stat, "p-value": jb_p, "skew": skew, "kurtosis": kurt})
    with st.expander("What this test checks"):
        st.write(
            "Jarque–Bera tests whether residuals are normally distributed based on skewness and kurtosis. "
            "Normality matters most for small samples; large samples rely more on asymptotic properties."
        )
    st.info(
        "Null: residuals are normally distributed. "
        "Small p-value suggests deviation from normality. "
        "In large samples, mild non-normality may be acceptable."
    )

# TAB 5: Heteroskedasticity
with tabs[4]:
    st.subheader("📉 Heteroskedasticity Tests")
    st.write(format_test_result("Breusch–Pagan", ["LM stat", "p-value", "F stat", "F p-value"], bp))
    st.write(format_test_result("White", ["LM stat", "p-value", "F stat", "F p-value"], white))

    if ROBUST_SE and rob is not None:
        st.subheader("Robust SE vs OLS SE")
        comp = summary_table[["Coef.", "Std.Err."]].copy()
        comp["Robust SE"] = rob.summary2().tables[1]["Std.Err."]
        st.dataframe(comp, use_container_width=True)

    with st.expander("Interpretation guide"):
        st.write(
            "Breusch–Pagan and White tests check whether error variance is constant. "
            "If p-value < 0.05, heteroskedasticity is likely. Robust SE corrects inference."
        )
    st.info(
        "Null: homoskedasticity. Small p-values indicate heteroskedasticity. "
        "Robust SE correct inference without changing coefficients."
    )

# TAB 6: Autocorrelation
with tabs[5]:
    st.subheader("🔁 Autocorrelation Diagnostics")
    st.metric("Durbin–Watson", f"{dw:.4f}")
    if bg is not None:
        st.write(format_test_result("Breusch–Godfrey", ["LM stat", "p-value", "F stat", "F p-value"], bg))
    else:
        st.warning("Breusch–Godfrey failed or unavailable.")

    if time_series_applicable:
        st.plotly_chart(autocorr_acf_plot(model.resid, lags=20), use_container_width=True)
    else:
        st.warning("Autocorrelation tests are most meaningful for time-series data.")

    with st.expander("Interpretation guide"):
        st.write(
            "Durbin–Watson near 2 suggests no autocorrelation. "
            "Breusch–Godfrey checks higher-order serial correlation. "
            "Autocorrelation can bias standard errors."
        )
    st.info(
        "Null: no autocorrelation. If present, SE may be biased and inference unreliable."
    )

# TAB 7: Model Specification
with tabs[6]:
    st.subheader("🧩 Ramsey RESET Test")
    st.write({"F stat": rst.fvalue, "p-value": rst.pvalue})
    with st.expander("What this test checks"):
        st.write(
            "RESET tests functional form and omitted variable bias by adding powers "
            "of fitted values. A small p-value suggests misspecification."
        )
    st.info(
        "Null: model is correctly specified. "
        "Small p-values suggest omitted variables or incorrect functional form."
    )

# TAB 8: Time-Series Diagnostics
with tabs[7]:
    st.subheader("⏱️ Time-Series Diagnostics")
    if not time_series_applicable:
        st.warning("Time-series diagnostics are skipped (no time column or disabled).")
    else:
        df_ts = df_model.copy()
        raw_time = df.loc[df_model.index, time_col]
        parsed_time = pd.to_datetime(raw_time, errors="coerce")
        if parsed_time.notna().mean() > 0.8:
            df_ts[time_col] = parsed_time
        else:
            df_ts[time_col] = pd.to_numeric(raw_time, errors="coerce")
        df_ts = df_ts.sort_values(time_col)

        st.write("Detected time-series data. Running ADF, KPSS, Chow, and CUSUM tests.")

        y_series = df_ts[Y_COL]
        if pd.api.types.is_datetime64_any_dtype(y_series):
            st.warning("ADF/KPSS skipped: dependent variable is datetime, not numeric.")
        else:
            y_numeric = pd.to_numeric(y_series, errors="coerce").dropna()
            if y_numeric.empty:
                st.warning("ADF/KPSS skipped: dependent variable could not be coerced to numeric.")
            else:
                adf = adfuller(y_numeric, autolag="AIC")
                st.write({"ADF stat": adf[0], "p-value": adf[1], "lags": adf[2], "nobs": adf[3]})

                try:
                    kps = kpss(y_numeric, regression="c", nlags="auto")
                    st.write({"KPSS stat": kps[0], "p-value": kps[1], "lags": kps[2]})
                except Exception as e:
                    st.warning(f"KPSS failed: {e}")

        # Chow test (only if break value provided)
        if break_value is not None:
            break_idx = df_ts.index[df_ts[time_col] >= break_value]
            if len(break_idx) > 0:
                pos = df_ts.reset_index(drop=True).index[
                    df_ts.reset_index(drop=True)[time_col] >= break_value
                ][0]
                X_full = sm.add_constant(df_ts[X_COLS])
                y_full = df_ts[Y_COL]
                m_full = sm.OLS(y_full, X_full).fit()
                rss_full = np.sum(m_full.resid**2)

                df1 = df_ts.reset_index(drop=True).iloc[:pos].copy()
                df2 = df_ts.reset_index(drop=True).iloc[pos:].copy()

                X1 = sm.add_constant(df1[X_COLS])
                y1 = df1[Y_COL]
                m1 = sm.OLS(y1, X1).fit()
                rss1 = np.sum(m1.resid**2)

                X2 = sm.add_constant(df2[X_COLS])
                y2 = df2[Y_COL]
                m2 = sm.OLS(y2, X2).fit()
                rss2 = np.sum(m2.resid**2)

                k = X_full.shape[1]
                n1, n2 = len(df1), len(df2)
                if n1 > k and n2 > k:
                    num = (rss_full - (rss1 + rss2)) / k
                    den = (rss1 + rss2) / (n1 + n2 - 2 * k)
                    F = num / den
                    p = 1 - stats.f.cdf(F, k, n1 + n2 - 2 * k)
                    st.write({"Chow F stat": F, "p-value": p})
                else:
                    st.warning("Chow test skipped: not enough observations around break.")
            else:
                st.warning("Chow test skipped: break value not found in time range.")
        else:
            st.info("Chow test not run (no break value provided).")

        stat, pvalue, crit = breaks_cusumolsresid(model.resid, ddof=model.df_model + 1)
        st.write({"CUSUM stat": stat, "p-value": pvalue, "crit_values": crit})

        st.info(
            "ADF null: unit root (non-stationary). KPSS null: stationary. "
            "Chow tests structural breaks; CUSUM tests parameter stability."
        )

# TAB 9: Managerial Interpretation
with tabs[8]:
    st.subheader("💼 Managerial Interpretation")
    sig_vars = summary_table[summary_table["P>|t|"] < 0.05].index.tolist()
    st.write(
        f"**Model reliability:** {'Strong' if key_metrics['Prob (F-stat)'] < 0.05 else 'Weak'} "
        f"(F-stat p-value = {key_metrics['Prob (F-stat)']:.4f})."
    )
    st.write(
        f"**Most significant variables:** {', '.join(sig_vars) if sig_vars else 'None at 5% level'}."
    )
    st.write(
        f"**Assumptions check:** "
        f"{'Heteroskedasticity detected' if bp[1] < 0.05 else 'No strong heteroskedasticity'}; "
        f"{'Normality concerns' if jb_p < 0.05 else 'Residuals roughly normal'}."
    )
    st.info(
        "Managerial decisions should rely on both statistical significance and practical effect sizes. "
        "If assumptions are violated, interpret coefficients cautiously or use robust methods."
    )

# TAB 10: Downloads
with tabs[9]:
    st.subheader("⬇️ Downloads")
    st.download_button("Download OLS Coefficients (CSV)", summary_table.to_csv().encode(), "ols_coefficients.csv")
    st.download_button("Download VIF Table (CSV)", vif_table.to_csv().encode(), "vif_table.csv")
    st.download_button("Download Diagnostics (CSV)", diag_df.to_csv(index=False).encode(), "diagnostics.csv")

    html_report = f"""
    <h1>Econometrics Diagnostics Report</h1>
    <p>Generated: {datetime.now().isoformat()}</p>
    <h2>Model Summary</h2>
    {summary_table.to_html()}
    <h2>Key Diagnostics</h2>
    {diag_df.to_html(index=False)}
    """
    st.download_button("Download HTML Report", html_report.encode(), "report.html")

    try:
        from weasyprint import HTML

        pdf_bytes = HTML(string=html_report).write_pdf()
        st.download_button("Download PDF Report", pdf_bytes, "report.pdf")
    except Exception:
        st.info("PDF export unavailable. Download HTML and print to PDF if needed.")
