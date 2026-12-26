from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "font.size": 9.5,
    }
)


def load_and_clean():
    """Load weekly Mauna Loa CO2 data from statsmodels and aggregate to monthly."""
    raw = sm.datasets.co2.load_pandas().data.copy()
    raw.index = pd.to_datetime(raw.index)
    n_raw = len(raw)
    n_missing_weekly = int(raw["co2"].isna().sum())

    # Resample to month-start means; interpolate remaining single-month gaps.
    monthly = raw["co2"].resample("MS").mean()
    n_missing_monthly = int(monthly.isna().sum())
    missing_months = [d.strftime("%Y-%m") for d in monthly[monthly.isna()].index]

    monthly_clean = monthly.interpolate(method="time")
    df = pd.DataFrame({"co2": monthly_clean, "was_missing": monthly.isna()})
    df.index.name = "date"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "co2_monthly.csv")

    summary = {
        "n_raw_weeks": n_raw,
        "n_missing_weekly": n_missing_weekly,
        "pct_missing_weekly": 100.0 * n_missing_weekly / n_raw,
        "n_months": len(df),
        "n_missing_monthly": n_missing_monthly,
        "missing_months": missing_months,
        "start": df.index.min().strftime("%Y-%m"),
        "end": df.index.max().strftime("%Y-%m"),
        "min_co2": float(df["co2"].min()),
        "max_co2": float(df["co2"].max()),
        "first_val": float(df["co2"].iloc[0]),
        "last_val": float(df["co2"].iloc[-1]),
    }
    return df, summary


def exploratory_stats(df: pd.DataFrame):
    """Compute annual growth rates by decade, seasonal profile, and ADF tests."""
    series = df["co2"]

    # Annual average and YoY change
    annual = series.resample("YE").mean()
    # Keep only complete 12-month years for growth calculations
    counts = series.resample("YE").count()
    annual = annual[counts == 12]
    annual_diff = annual.diff().dropna()

    decade_rows = []
    for decade_start in [1960, 1970, 1980, 1990]:
        sub = annual_diff[
            (annual_diff.index.year >= decade_start)
            & (annual_diff.index.year < decade_start + 10)
        ]
        decade_rows.append(
            {
                "decade": f"{decade_start}s",
                "mean_ppm_per_yr": float(sub.mean()),
                "min_ppm_per_yr": float(sub.min()),
                "max_ppm_per_yr": float(sub.max()),
                "n_years": len(sub),
            }
        )
    decades_df = pd.DataFrame(decade_rows)

    # Seasonal profile: deviation from rolling 12-month centered mean
    centered = series.rolling(12, center=True).mean()
    detrended = (series - centered).dropna()
    seasonal_profile = detrended.groupby(detrended.index.month).agg(["mean", "std"])
    seasonal_profile.index.name = "month"

    # Stationarity checks (ADF)
    adf_raw = adfuller(series, autolag="AIC")
    adf_diff1 = adfuller(series.diff().dropna(), autolag="AIC")
    adf_seasonal = adfuller(series.diff(12).dropna(), autolag="AIC")

    stationarity = {
        "raw": {"stat": float(adf_raw[0]), "pvalue": float(adf_raw[1])},
        "diff_1": {"stat": float(adf_diff1[0]), "pvalue": float(adf_diff1[1])},
        "diff_12": {"stat": float(adf_seasonal[0]), "pvalue": float(adf_seasonal[1])},
    }
    return annual_diff, decades_df, seasonal_profile, stationarity


def make_eda_figures(df: pd.DataFrame, annual_diff: pd.Series, seasonal_profile: pd.DataFrame):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    series = df["co2"]
    split_date = pd.Timestamp("1997-01-01")

    # Figure 1: Full monthly series with 12-month trend and holdout window
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(series.index, series.values, color="#2b5c8f", linewidth=0.9, label="Monthly CO₂")
    ax.plot(
        series.index,
        series.rolling(12, center=True).mean(),
        color="#c0392b",
        linewidth=1.5,
        label="12-month centered mean",
    )
    ax.axvspan(split_date, series.index.max(), color="#f39c12", alpha=0.14, label="Test holdout (1997–2001)")
    ax.set_title("Atmospheric CO₂ at Mauna Loa (1958–2001)")
    ax.set_ylabel("CO₂ (ppm)")
    ax.set_xlabel("Year")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_co2_trend.png")
    plt.close(fig)

    # Figure 2: Seasonal cycle + annual YoY growth rate
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    months = seasonal_profile.index
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax1.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax1.fill_between(
        months,
        seasonal_profile["mean"] - seasonal_profile["std"],
        seasonal_profile["mean"] + seasonal_profile["std"],
        color="#2b5c8f",
        alpha=0.18,
        label="±1 SD",
    )
    ax1.plot(months, seasonal_profile["mean"], marker="o", color="#2b5c8f", linewidth=1.6, label="Mean deviation")
    ax1.set_xticks(months)
    ax1.set_xticklabels(month_labels)
    ax1.set_title("Average Seasonal Cycle")
    ax1.set_ylabel("Deviation from 12-mo mean (ppm)")
    ax1.legend(frameon=False, loc="lower left")

    years = annual_diff.index.year
    ax2.bar(years, annual_diff.values, color="#4a7c59", alpha=0.82, width=0.75)
    z = np.polyfit(years, annual_diff.values, 1)
    ax2.plot(years, np.polyval(z, years), color="#c0392b", linewidth=1.5, linestyle="--", label=f"Trend ({z[0]:+.03f} ppm/yr²)")
    ax2.set_title("Annual CO₂ Growth Rate (YoY)")
    ax2.set_ylabel("Change vs prior year (ppm)")
    ax2.set_xlabel("Year")
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_seasonality_and_growth.png")
    plt.close(fig)

    # Figure 3: STL Decomposition
    stl = STL(series, period=12, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(9, 6.2), sharex=True)
    parts = [
        ("Observed", stl.observed, "#222222"),
        ("Trend", stl.trend, "#c0392b"),
        ("Seasonal", stl.seasonal, "#2b5c8f"),
        ("Residual", stl.resid, "#555555"),
    ]
    for ax, (label, vals, color) in zip(axes, parts):
        ax.plot(vals.index, vals.values, color=color, linewidth=0.95)
        ax.set_ylabel(label)
    axes[0].set_title("STL Decomposition (period = 12 months, robust)")
    axes[-1].set_xlabel("Year")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_stl_decomposition.png")
    plt.close(fig)

    return float(z[0]), float(stl.resid.std())


def fit_and_evaluate(df: pd.DataFrame):
    """Compare four forecasting approaches on a 5-year out-of-sample holdout (1997-2001)."""
    series = df["co2"].asfreq("MS")
    train = series.loc[:"1996-12-01"]
    test = series.loc["1997-01-01":]
    h = len(test)

    preds = {}

    # 1. Seasonal naive baseline (repeat last 12 months of training data)
    last_year = train.iloc[-12:].values
    preds["Seasonal Naive"] = pd.Series(
        np.tile(last_year, int(np.ceil(h / 12)))[:h], index=test.index
    )

    # 2. OLS with quadratic trend + monthly indicator variables
    def make_design(idx, origin_len):
        t = np.arange(origin_len, origin_len + len(idx), dtype=float)
        # Scale t to avoid ill-conditioning in t^2
        t_scaled = t / 100.0
        X = pd.DataFrame({"const": 1.0, "t": t_scaled, "t2": t_scaled**2}, index=idx)
        for m in range(2, 13):
            X[f"m{m}"] = (idx.month == m).astype(float)
        return X

    X_train = make_design(train.index, 0)
    X_test = make_design(test.index, len(train))
    ols = sm.OLS(train, X_train).fit()
    preds["OLS (Quad + Month)"] = ols.predict(X_test)

    # 3. Holt-Winters Exponential Smoothing (additive trend + additive seasonality)
    hw = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=12
    ).fit(optimized=True)
    preds["Holt-Winters (Add)"] = hw.forecast(h)

    # 4. SARIMA(0,1,1)(0,1,1,12) — classic airline model for monthly trend+seasonal series
    sarima = SARIMAX(
        train,
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    sarima_res = sarima.get_forecast(h)
    preds["SARIMA (0,1,1)(0,1,1,12)"] = sarima_res.predicted_mean
    ci = sarima_res.conf_int(alpha=0.05)

    rows = []
    for name, yhat in preds.items():
        mae = mean_absolute_error(test, yhat)
        rmse = root_mean_squared_error(test, yhat)
        mape = float(np.mean(np.abs((test - yhat) / test)) * 100.0)
        bias = float(np.mean(yhat - test))
        rows.append(
            {"model": name, "MAE": mae, "RMSE": rmse, "MAPE_%": mape, "Bias": bias}
        )
    metrics_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

    # Figure 4: Out-of-sample forecast comparison + residual errors
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    context = series.loc["1993-01-01":"1996-12-01"]
    ax1.plot(context.index, context.values, color="#666666", linewidth=1.1, label="Train (1993–1996)")
    ax1.plot(test.index, test.values, color="#111111", linewidth=1.8, label="Actual (1997–2001)")
    ax1.fill_between(
        ci.index,
        ci.iloc[:, 0],
        ci.iloc[:, 1],
        color="#2b5c8f",
        alpha=0.14,
        label="SARIMA 95% CI",
    )

    palette = {
        "Seasonal Naive": ("#999999", ":"),
        "OLS (Quad + Month)": ("#e67e22", "--"),
        "Holt-Winters (Add)": ("#27ae60", "-."),
        "SARIMA (0,1,1)(0,1,1,12)": ("#2b5c8f", "-"),
    }
    for name, yhat in preds.items():
        color, ls = palette[name]
        ax1.plot(yhat.index, yhat.values, color=color, linestyle=ls, linewidth=1.35, label=name)
        ax2.plot(yhat.index, (yhat - test).values, color=color, linestyle=ls, linewidth=1.2, label=name)

    ax2.axhline(0, color="#333333", linewidth=0.8)
    ax1.set_title("5-Year Out-of-Sample Forecast Comparison (1997–2001 Holdout)")
    ax1.set_ylabel("CO₂ (ppm)")
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.5)
    ax2.set_ylabel("Error (pred − actual)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_forecast_comparison.png")
    plt.close(fig)

    # Check if 1997-1998 El Nino spike shows up in SARIMA residuals
    sarima_err = preds["SARIMA (0,1,1)(0,1,1,12)"] - test
    worst_date = sarima_err.abs().idxmax()
    worst_err = float(sarima_err.loc[worst_date])

    return metrics_df, len(train), len(test), worst_date.strftime("%Y-%m"), worst_err


def main():
    df, summary = load_and_clean()
    print("=== DATA SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    annual_diff, decades_df, seasonal_profile, stationarity = exploratory_stats(df)
    print("\n=== GROWTH BY DECADE (complete years) ===")
    print(decades_df.to_string(index=False))

    peak_m = int(seasonal_profile["mean"].idxmax())
    trough_m = int(seasonal_profile["mean"].idxmin())
    print("\n=== SEASONAL CYCLE ===")
    print(f"  Peak month: {peak_m} ({seasonal_profile.loc[peak_m, 'mean']:+.2f} ppm)")
    print(f"  Trough month: {trough_m} ({seasonal_profile.loc[trough_m, 'mean']:+.2f} ppm)")
    print(f"  Peak-to-trough amplitude: {seasonal_profile.loc[peak_m, 'mean'] - seasonal_profile.loc[trough_m, 'mean']:.2f} ppm")

    print("\n=== ADF STATIONARITY TESTS ===")
    for k, v in stationarity.items():
        print(f"  {k}: stat={v['stat']:.3f}, p={v['pvalue']:.4g}")

    slope, resid_std = make_eda_figures(df, annual_diff, seasonal_profile)
    print(f"\nGrowth rate linear slope: {slope:+.4f} ppm/yr^2")
    print(f"STL residual std: {resid_std:.3f} ppm")

    metrics_df, n_train, n_test, worst_date, worst_err = fit_and_evaluate(df)
    print(f"\n=== HOLDOUT EVALUATION (train={n_train} mo, test={n_test} mo) ===")
    print(metrics_df.to_string(index=False))
    print(f"\nLargest SARIMA error: {worst_err:+.2f} ppm in {worst_date}")


if __name__ == "__main__":
    main()
