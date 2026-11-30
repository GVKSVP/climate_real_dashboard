# Forecasting methodology

## The question
Given the observed history of five climate indicators, what range of values should we expect up to 2050, and how much can we trust that range?

## Data
| Indicator | Source | Coverage | Notes |
|---|---|---|---|
| Temperature anomaly | Open-Meteo archive API (ERA5 reanalysis) | 1960 – last full year | Mean of 8 cities on 6 continents, each compared with its own 1961–1990 average |
| Annual rainfall | Open-Meteo (ERA5) | 1960 – last full year | Yearly total, averaged over the cities |
| Soil moisture, 0–7 cm | Open-Meteo (ERA5) | 1960 – last full year | Volumetric water content (m³/m³) |
| CO₂ emissions | Our World in Data | 1750 – latest | World total from fossil fuels and industry |
| Sea level | EPA / CSIRO | 1880 – 2013 | Global mean, adjusted; the source stops at 2013 |

Models are trained on 1960 onwards, so every indicator is learned from a comparable period.

## What the research says about each signal
- **Temperature:** IPCC AR6 found that global warming rises roughly in a straight line with *cumulative* CO₂ emitted. This is the transient climate response to cumulative emissions (TCRE), about 0.45 °C per 1000 GtCO₂. So instead of treating temperature only as a function of time, we also test a model that links it to the running total of CO₂. This is the physics-informed candidate.
- **Rainfall:** the year-to-year noise from weather is large compared with any long-term trend. A good forecaster must beat "climatology", the 30-year average.
- **Soil moisture:** this depends on both rainfall and evaporation, which rises with temperature. Trends differ by region, so the average across cities moves slowly and noisily.
- **CO₂ emissions:** shaped by the economy and policy. Growth has slowed since about 2010, so an unbounded curve is risky. Damped and autoregressive models can capture that slowdown.
- **Sea level:** rising faster over time because ice melt is speeding up, so a quadratic curve fits physical expectations.

## Candidate models
| Model | Idea |
|---|---|
| Naive | Next year equals this year. This is the baseline every model must beat. |
| Climatology | Average of the last 30 years |
| Linear trend | Straight-line fit over all years |
| Linear trend (last 30 years) | Straight line over recent years only, which adapts to recent change |
| Quadratic trend | A curve that allows the trend to speed up or slow down |
| Holt damped trend (ETS) | Exponential smoothing whose trend fades out over time |
| Ridge autoregression | Ridge regression on the year plus the previous 3 values, forecast one year at a time |
| Cumulative-CO₂ regression | Temperature only: temperature anomaly = a + b × cumulative CO₂ |

Tree models and neural networks were left out on purpose. Trees can't project beyond the range of values they've seen, and about 60 yearly data points is far too few for a neural network to learn anything reliable.

## How models are evaluated
1. **Backtesting from rolling start years:** for each of 15 start years T, train only on years up to T, then forecast the next 1–10 years. Comparing those forecasts with what actually happened shows how each model performs on years it never saw.
2. **Score:** the mean absolute error (MAE) across all start years and forecast distances. Skill = 1 − MAE / MAE of the naive baseline, so a positive skill means the model beats "same as last year".
3. **Choice:** the model with the lowest MAE is refit on all the data and used for the forecast.
4. **No peeking ahead:** the cumulative-CO₂ model estimates future emissions using only emissions known up to T, so a backtest never sees future data.

## Forecast ranges
Errors grow the further ahead you forecast. We fit the chosen model's backtest errors to the rule *error at h years ahead ≈ a·√h*. The band shown is ±1.96·a·√h, roughly a 95% range. It comes from the model's own measured errors, not from textbook assumptions.

## Limitations
- These are statistical projections of the past. They are not physical climate simulations (such as the CMIP6 models), and they don't include policy scenarios.
- Eight cities are a sample, not the whole globe.
- The sea level source stops in 2013, so its forecasts run the furthest ahead.
- Forecasts more than 10 years ahead go beyond what the backtest checked, so treat 2050 as a direction, not a precise value.

## Reproducing
```
pip install -r requirements.txt
python train.py   # writes models/forecasts.csv, report.json and *.joblib
streamlit run app.py
```
