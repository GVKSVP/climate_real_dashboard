"""Data loaders shared by the dashboard (app.py) and the training pipeline (train.py).

All data comes from live public APIs / open datasets; nothing is read from local CSVs.
"""
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

# Open-Meteo historical weather (ERA5 reanalysis) - free, no API key needed
CITIES = {
    "London": (51.51, -0.13),
    "New York": (40.71, -74.01),
    "Tokyo": (35.68, 139.69),
    "Delhi": (28.61, 77.21),
    "Sao Paulo": (-23.55, -46.63),
    "Lagos": (6.52, 3.38),
    "Sydney": (-33.87, 151.21),
    "Moscow": (55.76, 37.62),
}
WEATHER_START_YEAR = 1960
BASELINE = (1961, 1990)

# key -> (label, column, unit, source)
INDICATORS = {
    "temp": ("Temperature anomaly", "Temperature_Anomaly", "°C", "Open-Meteo (ERA5), vs 1961–1990 mean"),
    "rain": ("Annual rainfall", "Rainfall_mm", "mm", "Open-Meteo (ERA5)"),
    "soil": ("Soil moisture (0–7 cm)", "Soil_Moisture", "m³/m³", "Open-Meteo (ERA5)"),
    "co2": ("Global CO₂ emissions", "CO2_Emissions", "Mt", "Our World in Data"),
    "sea": ("Global sea level", "Sea_Level_in", "in", "EPA / CSIRO"),
}
ICONS = {"temp": "🌡️", "rain": "🌧️", "soil": "🌱", "co2": "🏭", "sea": "🌊"}

CO2_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
SEA_URL = "https://raw.githubusercontent.com/datasets/sea-level-rise/master/data/epa-sea-level.csv"


CACHE = Path(__file__).parent / "models" / "weather_cache.csv"
CACHE_MAX_AGE = 24 * 3600


def fetch_weather():
    """Yearly per-city weather, cached on disk for a day (Open-Meteo rate-limits big requests)."""
    if CACHE.exists() and time.time() - CACHE.stat().st_mtime < CACHE_MAX_AGE:
        return pd.read_csv(CACHE)
    try:
        df = _download_weather()
    except requests.RequestException:
        if CACHE.exists():  # API down / rate-limited: fall back to the last good copy
            return pd.read_csv(CACHE)
        raise
    CACHE.parent.mkdir(exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def _download_weather():
    end_year = date.today().year - 1  # last complete year
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": ",".join(str(lat) for lat, _ in CITIES.values()),
            "longitude": ",".join(str(lon) for _, lon in CITIES.values()),
            "start_date": f"{WEATHER_START_YEAR}-01-01",
            "end_date": f"{end_year}-12-31",
            "daily": "temperature_2m_mean,precipitation_sum,soil_moisture_0_to_7cm_mean",
            "timezone": "UTC",
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict):
        data = [data]

    frames = []
    for city, loc in zip(CITIES, data):
        d = pd.DataFrame(loc["daily"])
        d["Year"] = pd.to_datetime(d["time"]).dt.year
        yearly = d.groupby("Year").agg(
            Temperature=("temperature_2m_mean", "mean"),
            Rainfall_mm=("precipitation_sum", "sum"),
            Soil_Moisture=("soil_moisture_0_to_7cm_mean", "mean"),
        )
        base = yearly.loc[BASELINE[0]:BASELINE[1], "Temperature"].mean()
        yearly["Temperature_Anomaly"] = yearly["Temperature"] - base
        yearly["City"] = city
        frames.append(yearly.reset_index())
    return pd.concat(frames, ignore_index=True)


def fetch_co2():
    """World annual fossil+industry CO₂ emissions (Mt), full history from 1750."""
    df = pd.read_csv(CO2_URL, usecols=["country", "year", "co2"])
    df = df[df["country"] == "World"]
    return df.rename(columns={"year": "Year", "co2": "CO2_Emissions"})[["Year", "CO2_Emissions"]].dropna()


def fetch_sea():
    """Global mean sea level (CSIRO adjusted, inches), 1880–2013."""
    df = pd.read_csv(SEA_URL)
    df["Year"] = pd.to_numeric(df["Year"].astype(str).str[:4], errors="coerce")
    df = df.rename(columns={"CSIRO Adjusted Sea Level": "Sea_Level_in"})
    return df[["Year", "Sea_Level_in"]].dropna()


def city_average(weather, col, cities=None):
    w = weather if cities is None else weather[weather["City"].isin(cities)]
    return w.groupby("Year", as_index=False)[col].mean()


def all_series(weather, co2, sea, cities=None):
    """Year/value DataFrame for every indicator."""
    return {
        "temp": city_average(weather, "Temperature_Anomaly", cities),
        "rain": city_average(weather, "Rainfall_mm", cities),
        "soil": city_average(weather, "Soil_Moisture", cities),
        "co2": co2,
        "sea": sea,
    }
