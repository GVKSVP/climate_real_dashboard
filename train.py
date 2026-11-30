"""Train, evaluate and select a forecasting model for each climate indicator.

Pipeline (see RESEARCH.md for the reasoning):
  1. Fetch live data (NASA POWER for 94 Indian cities, Berkeley Earth, PSMSL, OWID, EPA/CSIRO).
  2. For every indicator, evaluate candidate models with rolling-origin backtesting:
     train on data up to year T, forecast T+1..T+10, compare to what actually happened,
     repeat for many T. Score = mean absolute error (MAE) across all folds/horizons.
  3. Pick the model with the lowest MAE, refit it on all data, forecast to FORECAST_TO.
  4. Prediction intervals come from the model's own backtest errors (empirical),
     extrapolated with a sqrt(horizon) growth law beyond the tested horizon.
  5. Save models/forecasts.csv, models/report.json and models/<indicator>.joblib.

Run:  python train.py
"""
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from data import INDICATORS, all_series, fetch_all

warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "models"
FORECAST_TO = 2050
TEST_HORIZON = 10      # years ahead evaluated in each backtest fold
N_FOLDS = 15           # number of rolling origins
MIN_TRAIN = 20         # minimum years of training data per fold
TRAIN_FROM = 1960      # earliest year used (weather data itself starts in 1981)
# Physical limits: counts and amounts can't go negative, soil wetness is a 0–1 fraction,
# heatwave days can't exceed a year.
BOUNDS = {"heat": (0, 365), "nights": (0, 365), "heavy": (0, 365), "rain": (0, np.inf),
          "monsoon": (0, np.inf), "soil": (0, 1), "soilroot": (0, 1), "humid": (0, 100), "cloud": (0, 100),
          "aod": (0, np.inf), "co2": (0, np.inf)}


# ======================================================================
# CANDIDATE MODELS — all share fit(years, y) / predict(future_years)
# ======================================================================

class Naive:
    """Persistence baseline: tomorrow looks like the last observed year."""
    name = "Naive (last value)"

    def fit(self, years, y):
        self.last = y[-1]
        return self

    def predict(self, years):
        return np.full(len(years), self.last)


class Climatology:
    """Mean of the last 30 years — the classic baseline for noisy, trendless weather."""
    name = "Climatology (30-yr mean)"

    def fit(self, years, y):
        self.mean = y[-30:].mean()
        return self

    def predict(self, years):
        return np.full(len(years), self.mean)


class PolyTrend:
    """Least-squares polynomial trend in time."""

    def __init__(self, degree, window=None):
        self.degree, self.window = degree, window
        self.name = {1: "Linear trend", 2: "Quadratic trend"}[degree] + (f" (last {window} yrs)" if window else "")

    def fit(self, years, y):
        if self.window:
            years, y = years[-self.window:], y[-self.window:]
        self.x0 = years.mean()
        self.coef = np.polyfit(years - self.x0, y, self.degree)
        return self

    def predict(self, years):
        return np.polyval(self.coef, np.asarray(years) - self.x0)


class HoltDamped:
    """Holt's exponential smoothing with a damped additive trend (statsmodels)."""
    name = "Holt damped trend (ETS)"

    def fit(self, years, y):
        self.last_year = years[-1]
        self.model = ExponentialSmoothing(y, trend="add", damped_trend=True).fit(optimized=True)
        return self

    def predict(self, years):
        steps = int(max(years) - self.last_year)
        fc = self.model.forecast(steps)
        return np.asarray(fc)[(np.asarray(years) - self.last_year - 1).astype(int)]


class RidgeAR:
    """Ridge regression on the year plus the previous 3 values, forecast recursively."""
    name = "Ridge autoregression (3 lags + trend)"
    LAGS = 3

    def fit(self, years, y):
        X = [[years[i]] + list(y[i - self.LAGS:i]) for i in range(self.LAGS, len(y))]
        self.mu, self.sd = np.mean(X, axis=0), np.std(X, axis=0) + 1e-9
        self.model = Ridge(alpha=1.0).fit((np.array(X) - self.mu) / self.sd, y[self.LAGS:])
        self.hist, self.last_year = list(y[-self.LAGS:]), years[-1]
        return self

    def predict(self, years):
        hist, out = list(self.hist), {}
        for yr in range(int(self.last_year) + 1, int(max(years)) + 1):
            x = (np.array([yr] + hist[-self.LAGS:]) - self.mu) / self.sd
            val = float(self.model.predict(x.reshape(1, -1))[0])
            out[yr] = val
            hist.append(val)
        return np.array([out[int(yr)] for yr in years])


class CumulativeCO2:
    """Physics-informed: warming is ~linear in cumulative CO₂ emitted (TCRE, IPCC AR6).

    temp_anomaly = a + b * cumulative_CO2(year). Future emissions are projected with a
    linear trend of the last 15 years of emissions known at training time, so the
    backtest never sees future CO₂ data.
    """
    name = "Cumulative-CO₂ regression (TCRE)"

    def __init__(self, co2):
        self.co2 = co2.set_index("Year")["World"].dropna() / 1000  # global, Gt

    def _cum(self, upto_year, years):
        known = self.co2[self.co2.index <= upto_year]
        tail = known.iloc[-15:]
        slope, icpt = np.polyfit(tail.index, tail.values, 1)
        cum, total, out = {}, known.cumsum(), {}
        cum.update(total.to_dict())
        running = total.iloc[-1]
        for yr in range(int(known.index[-1]) + 1, int(max(years)) + 1):
            running += max(slope * yr + icpt, 0)
            cum[yr] = running
        return np.array([cum[int(yr)] for yr in years])

    def fit(self, years, y):
        self.cutoff = int(years[-1])
        X = self._cum(self.cutoff, years).reshape(-1, 1)
        self.model = LinearRegression().fit(X, y)
        return self

    def predict(self, years):
        X = self._cum(self.cutoff, years).reshape(-1, 1)
        return self.model.predict(X)


def candidates(key, co2):
    models = [Naive(), Climatology(), PolyTrend(1), PolyTrend(1, window=30),
              PolyTrend(2), HoltDamped(), RidgeAR()]
    if key in ("temp", "tlong", "tmax", "tmin", "nights"):
        models.append(CumulativeCO2(co2))
    return models


# ======================================================================
# EVALUATION
# ======================================================================

def backtest(model_factory, years, y):
    """Rolling-origin evaluation. Returns array errors[fold, horizon] (NaN where no truth)."""
    n = len(y)
    origins = range(max(MIN_TRAIN, n - TEST_HORIZON - N_FOLDS + 1), n - 1)
    errs = []
    for o in origins:  # train on [0, o), predict o .. o+H-1
        test_idx = np.arange(o, min(o + TEST_HORIZON, n))
        m = model_factory().fit(years[:o], y[:o])
        pred = m.predict(years[test_idx])
        row = np.full(TEST_HORIZON, np.nan)
        row[: len(test_idx)] = pred - y[test_idx]
        errs.append(row)
    return np.array(errs)


def interval_scale(errs):
    """Fit RMSE(h) ≈ a*sqrt(h) to backtest errors so intervals can extend to any horizon."""
    h = np.arange(1, TEST_HORIZON + 1)
    rmse_h = np.sqrt(np.nanmean(errs ** 2, axis=0))
    ok = ~np.isnan(rmse_h)
    return float(np.sum(rmse_h[ok] * np.sqrt(h[ok])) / np.sum(h[ok]))


def train_indicator(key, df, co2):
    label, col, unit, _ = INDICATORS[key]
    df = df[df["Year"] >= TRAIN_FROM].dropna().sort_values("Year")
    years, y = df["Year"].to_numpy(dtype=float), df[col].to_numpy(dtype=float)

    board = []
    for proto in candidates(key, co2):
        factory = (lambda p=proto: _clone(p, co2))
        try:
            errs = backtest(factory, years, y)
        except Exception as e:  # a model that cannot fit this series is simply skipped
            print(f"    ! {proto.name}: {e}")
            continue
        board.append({
            "model": proto.name,
            "mae": float(np.nanmean(np.abs(errs))),
            "rmse": float(np.sqrt(np.nanmean(errs ** 2))),
            "mae_by_horizon": [None if np.isnan(v) else float(v) for v in np.nanmean(np.abs(errs), axis=0)],
            "_errs": errs,
            "_proto": proto,
        })

    naive_mae = next(b["mae"] for b in board if b["model"] == Naive.name)
    for b in board:
        b["skill_vs_naive"] = 1 - b["mae"] / naive_mae if naive_mae else 0.0
    board.sort(key=lambda b: b["mae"])
    best = board[0]

    final = _clone(best["_proto"], co2).fit(years, y)
    last = int(years[-1])
    fut_years = np.arange(last + 1, FORECAST_TO + 1)
    pred = final.predict(fut_years)
    a = interval_scale(best["_errs"])
    half = 1.96 * a * np.sqrt(fut_years - last)
    fitted = final.predict(years) if isinstance(final, (PolyTrend, CumulativeCO2)) else np.full(len(years), np.nan)

    lo, hi = BOUNDS.get(key, (-np.inf, np.inf))  # keep forecasts physically possible
    forecast = pd.DataFrame({"indicator": key, "Year": fut_years, "Prediction": np.clip(pred, lo, hi),
                             "Lower": np.clip(pred - half, lo, hi), "Upper": np.clip(pred + half, lo, hi)})
    fit_df = pd.DataFrame({"indicator": key, "Year": years.astype(int), "Fitted": fitted})
    joblib.dump(final, OUT / f"{key}.joblib")

    report = {
        "label": label, "unit": unit, "best_model": best["model"],
        "train_years": [int(years[0]), last], "n_obs": len(y),
        "backtest": {"horizon": TEST_HORIZON, "folds": int(best["_errs"].shape[0])},
        "leaderboard": [{k: v for k, v in b.items() if not k.startswith("_")} for b in board],
    }
    return forecast, fit_df, report


def _clone(proto, co2):
    if isinstance(proto, PolyTrend):
        return PolyTrend(proto.degree, proto.window)
    if isinstance(proto, CumulativeCO2):
        return CumulativeCO2(co2)
    return type(proto)()


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252, which can't print "CO₂"
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(exist_ok=True)
    print("Fetching data ...")
    d = fetch_all()
    co2 = d["co2"]
    series = all_series(d)

    forecasts, fits, reports = [], [], {}
    for key, df in series.items():
        print(f"Training {key} ...")
        fc, fit, rep = train_indicator(key, df, co2)
        forecasts.append(fc)
        fits.append(fit)
        reports[key] = rep
        top = rep["leaderboard"][0]
        print(f"  best: {top['model']}  MAE={top['mae']:.4g}  skill vs naive={top['skill_vs_naive']:+.0%}")

    pd.concat(forecasts).to_csv(OUT / "forecasts.csv", index=False)
    pd.concat(fits).to_csv(OUT / "fitted.csv", index=False)
    meta = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "forecast_to": FORECAST_TO, "indicators": reports}
    (OUT / "report.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved models and forecasts to {OUT}")


if __name__ == "__main__":
    main()
