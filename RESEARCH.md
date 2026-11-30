# Forecasting methodology: India

## The question
Using four decades of observed weather for cities across India, what range of values should we expect up to 2050 for temperature, heat, monsoon rainfall and soil conditions? And how much can we trust that range?

## Data
| What | Source | Coverage | Notes |
|---|---|---|---|
| Daily weather for **95 Indian cities** | [NASA POWER](https://power.larc.nasa.gov/) daily API (MERRA-2 reanalysis + satellite) | 1981 – last full year, plus the current year to date | Free, no API key. 17 variables: mean/max/min temperature, dew point, bias-corrected rainfall, soil wetness at 3 depths (surface, root zone, full profile), relative and specific humidity, wind and peak wind, surface pressure, solar radiation (from 1984), cloud cover (from 1984), aerosol optical depth and UV index (from 2001) |
| India-wide temperature | [Berkeley Earth](https://berkeleyearth.org/) regional series | 1816 – 2020 (years with 11 or more months used, from 1850) | Monthly anomaly relative to 1951–1980; pre-industrial context |
| Indian coastal sea level | [PSMSL](https://psmsl.org/) annual tide-gauge records (RLR) | Mumbai since 1878; 11 gauges in all | Each gauge is compared with its own 1991–2010 average; India average = mean of gauges reporting that year (3 or more) |
| CO₂ emissions | Our World in Data | India and World, 1750 – latest | Fossil fuels and industry |
| Global sea level | EPA / CSIRO | 1880 – 2013 | The source stops at 2013 |

**Cities:** 95 cities, including every state and union-territory capital, across 8 regions: North, Himalaya, West, Central, East, Northeast, South and Islands. They span the Thar desert (Jaisalmer, Bikaner, Bhuj), high Himalaya (Leh, Manali, Gangtok), the monsoon coast (Mumbai, Mangaluru, Kochi), Sohra/Cherrapunji (one of the wettest places on Earth), the Gangetic plain, the Deccan plateau, the Northeast hill states, and the Andaman and Lakshadweep islands. The India-wide indicators are the average of the selected cities.

**Not included, and why:** IMD station data (IMD offers no free public API); years before 1981 at city level (NASA POWER's daily record starts in 1981; the national picture before that comes from Berkeley Earth); ground-level air-quality index (no free, long-term API; aerosol optical depth from MERRA-2 is used as the pollution-haze measure instead).

### Indicators, built from daily data to match India Meteorological Department (IMD) definitions
| Indicator | How it's computed |
|---|---|
| Temperature anomaly | Yearly mean temperature minus each city's 1981–2010 average (the World Meteorological Organization's standard 30-year baseline) |
| Average day max / night min | Yearly average of daily maximum / minimum temperature |
| Heatwave days | Days with a max of **40 °C or more**, the IMD heatwave threshold for the plains |
| Annual rainfall | Sum of daily rainfall |
| Monsoon rainfall | Rain in **June–September**, the south-west monsoon, which brings about 75% of India's rain |
| Heavy-rain days | Days with **64.5 mm or more** of rain, IMD's "heavy rainfall" category |
| Soil wetness | Surface soil wetness from GWETTOP: 0 = completely dry, 1 = saturated |
| Humidity | Yearly average relative humidity at 2 m above ground |
| Warm nights | Nights with a minimum of **25 °C or more** |
| Root-zone soil wetness | Soil water in the plant-root layer (GWETROOT), which matters for crops |
| Dew point | The temperature at which air becomes saturated; a direct measure of how muggy it feels |
| Cloud cover / aerosol haze | Average cloud amount (%), and aerosol optical depth at 550 nm (higher = hazier, more polluted air) |
| India temperature since 1850 | Berkeley Earth yearly anomaly relative to 1951–1980 |
| India sea level | Average of PSMSL tide gauges, mm relative to 1991–2010 |
| Current year so far | Complete months of this year compared with the same months' 1991–2020 average (not used for training) |

## What the research says
- **Warming in India shows up mostly at night.** In this data, average night temperatures have risen about **0.6 °C since the early 1980s**, while daytime highs are roughly flat. This fits published research on *solar dimming*: heavy aerosol pollution over the Indo-Gangetic plain blocks daytime sunshine and offsets some daytime warming, while greenhouse gases keep trapping heat at night (Padma Kumari et al. 2007; Krishnan et al. 2020, *Assessment of Climate Change over the Indian Region*, MoES). IMD station records show stronger warming than reanalysis products like this one, so treat the temperature anomaly here as a **conservative** estimate.
- **Heatwaves:** IMD and the Ministry of Earth Sciences report heatwaves becoming more frequent, longer and earlier in the year, especially over north-west, central and eastern India. 2024 was a record year, and Delhi logged 64 days of 40 °C or more in this data.
- **Monsoon:** total monsoon rainfall varies a lot from year to year (ENSO, the Indian Ocean Dipole), so its long-term trend is weak. But **extreme daily rainfall has increased** over central India (Roxy et al. 2017, *Nature Communications*). That's why heavy-rain days are tracked separately from total rain.
- **CO₂:** India's emissions have grown fast (it is now the world's 3rd-largest emitter), but its per-person emissions remain well below the world average.
- **Temperature and cumulative CO₂:** IPCC AR6 found that warming rises roughly in a straight line with *cumulative* global CO₂ emitted. This is the transient climate response to cumulative emissions (TCRE), about 0.45 °C per 1000 GtCO₂. This is tested as a physics-informed model for the temperature indicators. It **wins** on the 175-year Berkeley Earth India series, which is long enough to show the CO₂ signal clearly.

## Candidate models
| Model | Idea |
|---|---|
| Naive | Next year equals this year. This is the baseline every model must beat. |
| Climatology | Average of the last 30 years. Hard to beat for noisy, trendless series. |
| Linear trend | Straight-line fit over all years |
| Linear trend (last 30 years) | Straight line over recent years only, which adapts to recent change |
| Quadratic trend | A curve that allows the trend to speed up or slow down |
| Holt damped trend (ETS) | Exponential smoothing whose trend fades out over time |
| Ridge autoregression | Ridge regression on the year plus the previous 3 values, forecast one year at a time |
| Cumulative-CO₂ regression | Temperature only: value = a + b × cumulative global CO₂ |

Tree models and neural networks were left out on purpose. Trees can't project beyond the range of values they've seen, and 45 yearly data points is far too few for a neural network to learn anything reliable.

## How models are evaluated
1. **Backtesting from rolling start years:** for each start year T (more than 20 of them), train only on years up to T, then forecast the next 1–10 years and compare with what actually happened.
2. **Score:** mean absolute error (MAE) across all start years and forecast distances. Skill = 1 − MAE / MAE of the naive baseline.
3. **Choice:** the model with the lowest error is refit on all the data and used for the forecast.
4. **No peeking ahead:** the cumulative-CO₂ model estimates future emissions using only emissions known up to T.

**Reading the results:** if *Climatology* wins (for example for the overall temperature anomaly), the year-to-year noise in that series is larger than the trend that 45 years can reliably show. The honest forecast is then "about the recent average", not a dramatic trend line.

## Forecast ranges
Errors grow the further ahead you forecast. We fit the chosen model's backtest errors to the rule *error at h years ahead ≈ a·√h*, and show ±1.96·a·√h, roughly a 95% range. Ranges are capped at physical limits: day counts and rainfall can't go below zero, and soil wetness stays between 0 and 1.

## Limitations
- These are statistical projections of the past. They are not physical climate simulations (such as the CMIP6 models or IMD's regional projections), and they don't include policy scenarios.
- NASA POWER is a gridded reanalysis at about 50 km resolution. It smooths out city-scale extremes and urban heat islands, and it under-represents warming compared with IMD stations.
- 95 cities are a sample of India, not a full area-weighted national average.
- Tide gauges measure sea level relative to the land, so sinking delta land (Kolkata, Haldia) exaggerates the local ocean rise.
- Aerosol haze has only 25 years of data, so its backtest is short.
- Forecasts more than 10 years ahead go beyond what the backtest checked.
- The sea level source stops in 2013.

## Reproducing
```
pip install -r requirements.txt
python train.py   # downloads data, backtests models, writes models/
streamlit run app.py
```
