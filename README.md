# Mauna Loa CO₂ Analysis & Forecasting

An exploratory analysis and 5-year out-of-sample forecasting benchmark on the weekly Mauna Loa atmospheric CO₂ record (1958–2001), bundled with `statsmodels`.

I put this together to practice a clean time-series workflow from start to finish: handling missing measurements properly, testing stationarity before modeling, using a chronological holdout instead of random splits, and comparing simple baselines against statistical models.

## Findings

### Trend and missing data
- The raw series has **2,284 weekly observations** from March 1958 through December 2001, with **59 missing weeks (2.58%)**.
- Aggregating to monthly means leaves **526 months** with **5 missing months** (`1958-06`, `1958-10`, `1964-02`, `1964-03`, `1964-04`), which are filled using time-based linear interpolation and flagged in `data/co2_monthly.csv`.
- Monthly CO₂ rises from **316.10 ppm** (1958-03) to **371.02 ppm** (2001-12), ranging from **313.40** to **373.80 ppm**.

![Mauna Loa CO2 trend](figures/01_co2_trend.png)

### Seasonal cycle and accelerating growth
- Subtracting a 12-month centered rolling mean shows a consistent seasonal cycle peaking in **May (+2.98 ppm)** and bottoming out in **October (−3.09 ppm)** — a **6.07 ppm** peak-to-trough swing.
- Year-over-year growth (using complete 12-month years only) nearly doubled from the 1960s to the 1980s, with a linear trend slope of **+0.023 ppm/year²**:

| Decade | Mean growth (ppm/yr) | Min | Max |
| :--- | ---: | ---: | ---: |
| 1960s | 0.86 | 0.48 | 1.56 |
| 1970s | 1.23 | 0.55 | 2.21 |
| 1980s | 1.61 | 1.16 | 2.54 |
| 1990s | 1.54 | 0.66 | 2.91 |

![Seasonal cycle and annual growth rate](figures/02_seasonality_and_growth.png)

### Decomposition and stationarity
Using robust STL decomposition (`period=12`), the residual standard deviation is **0.255 ppm**. Augmented Dickey-Fuller tests confirm the raw series is non-stationary and becomes stationary after first or seasonal differencing:

| Series | ADF statistic | p-value |
| :--- | ---: | ---: |
| Raw monthly | 2.234 | 0.9989 |
| First difference (`diff(1)`) | −4.753 | 6.69e-5 |
| Seasonal difference (`diff(12)`) | −4.291 | 4.61e-4 |

![STL decomposition](figures/03_stl_decomposition.png)

### 5-year holdout forecast (1997–2001)
All models are fit on the **466 months** from 1958-03 through 1996-12 and evaluated on the **60 months** from 1997-01 through 2001-12 without refitting:

| Model | MAE (ppm) | RMSE (ppm) | MAPE (%) | Mean bias (pred − actual) |
| :--- | ---: | ---: | ---: | ---: |
| SARIMA (0,1,1)(0,1,1,12) | 0.85 | 0.94 | 0.23 | −0.69 |
| OLS (quadratic trend + monthly dummies) | 1.23 | 1.39 | 0.33 | +1.23 |
| Holt-Winters (additive) | 1.56 | 1.73 | 0.42 | −1.49 |
| Seasonal Naive | 5.16 | 5.73 | 1.40 | −5.16 |

![Forecast comparison](figures/04_forecast_comparison.png)

## Notes and limitations
- The largest SARIMA miss on the holdout is **−1.69 ppm in January 1999**, right after the unusually strong **1997–1998 jump** (the 2.91 ppm/yr max in the 1990s table). Because univariate models only see past CO₂, they cannot anticipate ENSO-driven spikes.
- OLS with a quadratic trend actually avoids lagging behind in 1998, but overshoots once growth slows again in 1999–2001 (bias of +1.23 ppm).
- The bundled `statsmodels` dataset ends in December 2001; pulling newer NOAA observations would be the obvious next step.
- Only one fixed 5-year split is evaluated here. Rolling-origin cross-validation would give a better picture of model stability across different decades.

## Run it locally

```bash
pip install -r requirements.txt
python analyze.py
```

This writes the cleaned monthly series to `data/co2_monthly.csv`, saves the four figures under `figures/`, and prints all tables and metrics to stdout.
