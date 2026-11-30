"""Data loaders shared by the dashboard (app.py) and the training pipeline (train.py).

Sources (all free, no API keys):
  * NASA POWER daily API: 94 Indian cities, 1981 onward, ~20 variables
    (temperature, rain, soil moisture at 3 depths, humidity, dew point, wind, pressure, sunlight,
    cloud cover, aerosol haze, UV), plus the current year to date
  * Berkeley Earth: India-wide monthly temperature back to the 1800s
  * PSMSL: Indian tide-gauge sea level (Mumbai since 1878)
  * Our World in Data: India & world CO₂ emissions
  * EPA / CSIRO: global mean sea level
"""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cities import CITIES

REGIONS = sorted({v[2] for v in CITIES.values()})

START_YEAR = 1981                    # NASA POWER daily record starts 1981
BASELINE = (1981, 2010)              # WMO climate normal period
HEATWAVE_C = 40.0                    # IMD heatwave threshold (plains): Tmax >= 40 °C
WARM_NIGHT_C = 25.0                  # tropical night: Tmin >= 25 °C
HEAVY_RAIN_MM = 64.5                 # IMD "heavy rainfall" day: >= 64.5 mm
MONSOON_MONTHS = (6, 7, 8, 9)        # June–September south-west monsoon

# NASA POWER parameter -> short name. Two requests because the agro-climate ("AG") and
# renewable-energy ("RE") communities publish different variables.
POWER_AG = {
    "T2M": "tmean", "T2M_MAX": "tmax", "T2M_MIN": "tmin", "PRECTOTCORR": "rain",
    "GWETTOP": "soil", "GWETROOT": "soil_root", "GWETPROF": "soil_prof",
    "RH2M": "humidity", "QV2M": "spec_hum", "T2MDEW": "dewpoint",
    "WS2M": "wind", "WS10M_MAX": "wind_max", "PS": "pressure",
}
POWER_RE = {"ALLSKY_SFC_SW_DWN": "solar", "CLOUD_AMT": "cloud", "AOD_55": "aod",
            "ALLSKY_SFC_UV_INDEX": "uv"}

# key -> (label, column, unit, source) — every indicator here gets a trained forecast
INDICATORS = {
    "temp": ("Temperature anomaly", "Temperature_Anomaly", "°C", "NASA POWER, vs 1981–2010 mean"),
    "tlong": ("India temperature, since 1850", "India_Temp_Anomaly", "°C", "Berkeley Earth, vs 1951–1980"),
    "tmax": ("Average day max temp", "Tmax", "°C", "NASA POWER"),
    "tmin": ("Average night min temp", "Tmin", "°C", "NASA POWER"),
    "heat": ("Heatwave days (≥40 °C)", "Heatwave_Days", "days", "NASA POWER, IMD threshold"),
    "nights": ("Warm nights (≥25 °C)", "Warm_Nights", "nights", "NASA POWER"),
    "rain": ("Annual rainfall", "Rainfall_mm", "mm", "NASA POWER (bias-corrected)"),
    "monsoon": ("Monsoon rainfall (Jun–Sep)", "Monsoon_mm", "mm", "NASA POWER"),
    "heavy": ("Heavy-rain days (≥64.5 mm)", "Heavy_Rain_Days", "days", "NASA POWER, IMD threshold"),
    "soil": ("Surface soil wetness", "Soil_Wetness", "0–1", "NASA POWER (GWETTOP)"),
    "soilroot": ("Root-zone soil wetness", "Soil_Root", "0–1", "NASA POWER (GWETROOT)"),
    "humid": ("Relative humidity", "Humidity", "%", "NASA POWER"),
    "dew": ("Dew point", "Dewpoint", "°C", "NASA POWER"),
    "cloud": ("Cloud cover", "Cloud", "%", "NASA POWER (from 1984)"),
    "aod": ("Aerosol haze (AOD 550 nm)", "AOD", "AOD", "NASA POWER / MERRA-2 (from 2001)"),
    "co2": ("India CO₂ emissions", "CO2_Emissions", "Mt", "Our World in Data"),
    "sea_in": ("India sea level (tide gauges)", "India_Sea_mm", "mm", "PSMSL, vs 1991–2010 mean"),
    "sea": ("Global sea level", "Sea_Level_in", "in", "EPA / CSIRO"),
}
ICONS = {"temp": "🌡️", "tlong": "📜", "tmax": "☀️", "tmin": "🌙", "heat": "🔥", "nights": "🌃",
         "rain": "🌧️", "monsoon": "🌀", "heavy": "⛈️", "soil": "🌱", "soilroot": "🌾", "humid": "💧",
         "dew": "🌫️", "cloud": "☁️", "aod": "😷", "co2": "🏭", "sea_in": "⚓", "sea": "🌊"}
WEATHER_KEYS = ["temp", "tmax", "tmin", "heat", "nights", "rain", "monsoon", "heavy", "soil", "soilroot",
                "humid", "dew", "cloud", "aod"]
# Extra city-level yearly columns shown in the City Deep-Dive (no forecast)
EXTRA = {"Soil_Profile": ("Deep soil wetness", "0–1"), "Specific_Humidity": ("Specific humidity", "g/kg"),
         "Wind": ("Wind speed (2 m)", "m/s"), "Wind_Max": ("Peak daily wind (10 m)", "m/s"),
         "Pressure": ("Surface pressure", "kPa"), "Solar": ("Solar radiation", "kWh/m²/day"),
         "UV": ("UV index", "index")}

CO2_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
SEA_URL = "https://raw.githubusercontent.com/datasets/sea-level-rise/master/data/epa-sea-level.csv"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
BERKELEY_URL = "https://berkeley-earth-temperature.s3.us-west-1.amazonaws.com/Regional/TAVG/india-TAVG-Trend.txt"
PSMSL_URL = "https://psmsl.org/data/obtaining/rlr.annual.data/{}.rlrdata"
# Indian PSMSL tide gauges with long, recent records: id -> name
TIDE_GAUGES = {43: "Mumbai", 205: "Chennai", 369: "Kolkata (Garden Reach)", 414: "Visakhapatnam",
               438: "Kochi", 596: "Kandla", 1072: "Thoothukudi", 1161: "Paradip", 1249: "Mormugao (Goa)",
               1270: "Haldia", 1395: "Okha", 1423: "Mangaluru"}

CACHE_DIR = Path(__file__).parent / "models" / "cache"
CACHE_MAX_AGE = 7 * 24 * 3600


def _cached(name, max_age, build):
    """Return DataFrame from cache (CSV) if fresh, else build(); fall back to stale copy on network error."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / f"{name}.csv"
    if f.exists() and time.time() - f.stat().st_mtime < max_age:
        return pd.read_csv(f)
    try:
        df = build()
    except (requests.RequestException, ValueError, KeyError):
        if f.exists():
            return pd.read_csv(f)
        raise
    df.to_csv(f, index=False)
    return df


# ======================================================================
# NASA POWER
# ======================================================================

def _power(city, params, community, start, end):
    lat, lon, _, _ = CITIES[city]
    for attempt in range(5):
        r = requests.get(POWER_URL, params={
            "parameters": ",".join(params), "community": community, "latitude": lat, "longitude": lon,
            "start": start, "end": end, "format": "JSON"}, timeout=180)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        p = r.json()["properties"]["parameter"]
        d = pd.DataFrame({name: pd.Series(p.get(k, {}), dtype=float) for k, name in params.items()})
        d = d.replace(-999.0, np.nan)
        d.index = pd.to_datetime(d.index, format="%Y%m%d")
        return d
    r.raise_for_status()


def _download_city(city):
    end = f"{date.today().year - 1}1231"                  # complete years only
    ag = _power(city, POWER_AG, "AG", f"{START_YEAR}0101", end)
    re_ = _power(city, POWER_RE, "RE", f"{START_YEAR}0101", end)
    return ag.join(re_, how="left")


def _yearly(city, d):
    d = d.assign(Year=d.index.year, Month=d.index.month)
    g = d.groupby("Year")
    y = pd.DataFrame({
        "Tmean": g["tmean"].mean(), "Tmax": g["tmax"].mean(), "Tmin": g["tmin"].mean(),
        "Heatwave_Days": g["tmax"].apply(lambda s: (s >= HEATWAVE_C).sum()),
        "Warm_Nights": g["tmin"].apply(lambda s: (s >= WARM_NIGHT_C).sum()),
        "Rainfall_mm": g["rain"].sum(min_count=300),
        "Monsoon_mm": d[d["Month"].isin(MONSOON_MONTHS)].groupby("Year")["rain"].sum(),
        "Heavy_Rain_Days": g["rain"].apply(lambda s: (s >= HEAVY_RAIN_MM).sum()),
        "Wettest_Day_mm": g["rain"].max(), "Hottest_Day_C": g["tmax"].max(),
        "Soil_Wetness": g["soil"].mean(), "Soil_Root": g["soil_root"].mean(),
        "Soil_Profile": g["soil_prof"].mean(), "Humidity": g["humidity"].mean(),
        "Specific_Humidity": g["spec_hum"].mean(), "Dewpoint": g["dewpoint"].mean(),
        "Wind": g["wind"].mean(), "Wind_Max": g["wind_max"].mean(), "Pressure": g["pressure"].mean(),
        "Solar": g["solar"].mean(), "Cloud": g["cloud"].mean(), "AOD": g["aod"].mean(), "UV": g["uv"].mean(),
    }).reset_index()
    base = y[y["Year"].between(*BASELINE)]["Tmean"].mean()
    y["Temperature_Anomaly"] = y["Tmean"] - base
    return _tag(y, city)


def _monthly(city, d):
    d = d.assign(Year=d.index.year, Month=d.index.month)
    m = d.groupby(["Year", "Month"]).agg(
        Tmean=("tmean", "mean"), Tmax=("tmax", "mean"), Tmin=("tmin", "mean"), Rainfall_mm=("rain", "sum"),
        Soil_Wetness=("soil", "mean"), Humidity=("humidity", "mean"), Cloud=("cloud", "mean"),
        AOD=("aod", "mean"), Days=("tmean", "count")).reset_index()
    return _tag(m, city)


def _tag(df, city):
    _, _, region, state = CITIES[city]
    df["City"], df["Region"], df["State"] = city, region, state
    return df


def _city(city, refresh):
    """Yearly + monthly tables for one city (history cached 7 days)."""
    tag = city.replace(" ", "_").replace("(", "").replace(")", "")
    fy, fm = CACHE_DIR / f"v2_{tag}_yearly.csv", CACHE_DIR / f"v2_{tag}_monthly.csv"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if fy.exists() and fm.exists() and not refresh and time.time() - fy.stat().st_mtime < CACHE_MAX_AGE:
        return pd.read_csv(fy), pd.read_csv(fm)
    try:
        d = _download_city(city)
    except requests.RequestException:
        if fy.exists():
            return pd.read_csv(fy), pd.read_csv(fm)
        raise
    y, m = _yearly(city, d), _monthly(city, d)
    y.to_csv(fy, index=False)
    m.to_csv(fm, index=False)
    return y, m


def fetch_weather(refresh=False):
    """(yearly, monthly) DataFrames for every city. Downloads in parallel, caches 7 days."""
    with ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(lambda c: _city(c, refresh), CITIES))
    return (pd.concat([r[0] for r in results], ignore_index=True),
            pd.concat([r[1] for r in results], ignore_index=True))


def fetch_current_year():
    """Monthly values for the current year so far, every city (cached 1 day).

    Only complete months with (almost) full data are kept, so partial months don't skew comparisons.
    """
    def build():
        today = date.today()
        start, end = f"{today.year}0101", today.strftime("%Y%m%d")

        def one(city):
            params = {k: v for k, v in POWER_AG.items() if v in ("tmean", "tmax", "tmin", "rain", "soil", "humidity")}
            return _monthly(city, _power(city, params, "AG", start, end).assign(cloud=np.nan, aod=np.nan))

        with ThreadPoolExecutor(max_workers=5) as ex:
            m = pd.concat(ex.map(one, CITIES), ignore_index=True)
        days_in = pd.to_datetime(dict(year=m["Year"], month=m["Month"], day=1)).dt.days_in_month
        return m[m["Days"] >= days_in - 1]

    return _cached(f"ytd_{date.today().year}", 24 * 3600, build)


# ======================================================================
# LONG RECORDS: Berkeley Earth, PSMSL, OWID, EPA
# ======================================================================

def fetch_berkeley():
    """India-wide annual temperature anomaly (°C vs 1951–1980), years with ≥ 11 months of data."""
    def build():
        r = requests.get(BERKELEY_URL, timeout=120)
        r.raise_for_status()
        rows = []
        for line in r.text.splitlines():
            if line.strip() and not line.lstrip().startswith("%"):
                p = line.split()
                if p[2] != "NaN":
                    rows.append((int(p[0]), int(p[1]), float(p[2])))
        m = pd.DataFrame(rows, columns=["Year", "Month", "Anomaly"])
        y = m.groupby("Year").agg(India_Temp_Anomaly=("Anomaly", "mean"), n=("Anomaly", "count")).reset_index()
        return y[(y["n"] >= 11) & (y["Year"] >= 1850)].drop(columns="n")

    return _cached("berkeley_india", CACHE_MAX_AGE, build)


def fetch_tide_gauges():
    """Annual mean sea level at Indian tide gauges, mm relative to each gauge's 1991–2010 mean."""
    def build():
        frames = []
        for sid, name in TIDE_GAUGES.items():
            r = requests.get(PSMSL_URL.format(sid), timeout=60)
            if not r.ok:
                continue
            rows = []
            for line in r.text.splitlines():
                p = [x.strip() for x in line.split(";")]
                if len(p) >= 2 and int(p[1]) != -99999:
                    rows.append((int(float(p[0])), float(p[1])))
            d = pd.DataFrame(rows, columns=["Year", "mm"])
            ref = d[d["Year"].between(1991, 2010)]["mm"]
            if len(ref) < 5:
                continue                      # can't put this gauge on the common baseline
            d["Sea_mm"] = d["mm"] - ref.mean()
            d["Gauge"] = name
            frames.append(d[["Gauge", "Year", "Sea_mm"]])
        return pd.concat(frames, ignore_index=True)

    return _cached("psmsl_india", CACHE_MAX_AGE, build)


def fetch_co2():
    """Annual CO₂ emissions (Mt) for India and the World (wide: Year, India, World)."""
    def build():
        df = pd.read_csv(CO2_URL, usecols=["country", "year", "co2"])
        df = df[df["country"].isin(["India", "World"])]
        return df.pivot(index="year", columns="country", values="co2").reset_index().rename(columns={"year": "Year"})

    return _cached("owid_co2", CACHE_MAX_AGE, build)


def fetch_sea():
    """Global mean sea level (CSIRO adjusted, inches), 1880–2013."""
    def build():
        df = pd.read_csv(SEA_URL)
        df["Year"] = pd.to_numeric(df["Year"].astype(str).str[:4], errors="coerce")
        df = df.rename(columns={"CSIRO Adjusted Sea Level": "Sea_Level_in"})
        return df[["Year", "Sea_Level_in"]].dropna()

    return _cached("epa_sea", CACHE_MAX_AGE, build)


def fetch_all(refresh=False):
    """Everything the app and trainer need, as a dict."""
    yearly, monthly = fetch_weather(refresh)
    return {"yearly": yearly, "monthly": monthly, "co2": fetch_co2(), "sea": fetch_sea(),
            "berkeley": fetch_berkeley(), "tides": fetch_tide_gauges()}


# ======================================================================
# SERIES
# ======================================================================

def city_average(yearly, col, cities=None):
    y = yearly if cities is None else yearly[yearly["City"].isin(cities)]
    return y.groupby("Year", as_index=False)[col].mean().dropna()


def india_sea_level(tides):
    """Mean of all gauges reporting each year (only years with ≥ 3 gauges)."""
    g = tides.groupby("Year")["Sea_mm"].agg(["mean", "count"])
    g = g[g["count"] >= 3]
    return g["mean"].rename("India_Sea_mm").reset_index()


def all_series(d, cities=None):
    """Year/value DataFrame for every indicator (weather = average of the chosen cities)."""
    out = {k: city_average(d["yearly"], INDICATORS[k][1], cities) for k in WEATHER_KEYS}
    out["tlong"] = d["berkeley"]
    out["co2"] = d["co2"][["Year", "India"]].rename(columns={"India": "CO2_Emissions"}).dropna()
    out["sea_in"] = india_sea_level(d["tides"])
    out["sea"] = d["sea"]
    return out
