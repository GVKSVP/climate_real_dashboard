import streamlit as st
import pandas as pd

st.set_page_config(page_title="Climate Change Dashboard", layout="wide")

st.title("🌍 Climate Change Monitoring Dashboard")
st.write("Real Data Sources: NASA | World Bank | NOAA/EPA | Our World In Data")

# ======================
# LOAD DATASETS
# ======================

@st.cache_data
def load_temperature():
    df = pd.read_csv("nasa_temperature.csv", skiprows=1)
    df = df[["Year", "J-D"]].rename(columns={"J-D": "Temperature_Anomaly"})
    return df.dropna()

@st.cache_data
def load_co2():
    url = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
    df = pd.read_csv(url, usecols=["year", "co2"])
    df = df.groupby("year", as_index=False).sum()
    df = df.rename(columns={"year": "Year", "co2": "CO2_Emissions"})
    return df.dropna()

@st.cache_data
def load_sea():
    url = "https://raw.githubusercontent.com/datasets/sea-level-rise/master/data/epa-sea-level.csv"
    df = pd.read_csv(url)
    df = df.rename(columns={"CSIRO Adjusted Sea Level": "Sea_Level_mm"})
    return df[["Year", "Sea_Level_mm"]].dropna()

@st.cache_data
def load_rain():
    try:
        df = pd.read_csv("rainfall.csv")

        # Normalize column names
        df.columns = [c.strip() for c in df.columns]

        # Detect rainfall column automatically
        rain_col = None
        for c in df.columns:
            if "precip" in c.lower() or "rain" in c.lower():
                rain_col = c

        # Detect year column
        year_col = None
        for c in df.columns:
            if "year" in c.lower():
                year_col = c

        if rain_col is None or year_col is None:
            return pd.DataFrame(columns=["Year","Rainfall_mm"])

        df = df.rename(columns={
            year_col: "Year",
            rain_col: "Rainfall_mm"
        })

        df = df.groupby("Year", as_index=False)["Rainfall_mm"].mean()

        return df.dropna()

    except:
        return pd.DataFrame(columns=["Year","Rainfall_mm"])
@st.cache_data
def load_soil():
    try:
        df = pd.read_csv("soil_global.csv")

        # Clean column names
        df.columns = [c.strip() for c in df.columns]

        # Extract YEAR from ReportingYear text
        df["Year"] = df["ReportingYear"].str.extract(r'(\d{4})')

        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

        # Use ImplementedHectares as soil metric
        df["Soil_Value"] = pd.to_numeric(df["ImplementedHectares"], errors="coerce")

        df = df[["Year", "Soil_Value"]].dropna()

        # Aggregate yearly global value
        df = df.groupby("Year", as_index=False)["Soil_Value"].sum()

        return df

    except:
        return pd.DataFrame(columns=["Year", "Soil_Value"])




temp_df = load_temperature()
co2_df = load_co2()
sea_df = load_sea()
rain_df = load_rain()
soil_df = load_soil()

# ======================
# SIDEBAR FILTERS
# ======================

st.sidebar.header("⚙️ Filters")

# NASA FILTER
st.sidebar.subheader("NASA Temperature")
nasa_start, nasa_end = st.sidebar.slider(
    "Temperature Years",
    int(temp_df["Year"].min()),
    int(temp_df["Year"].max()),
    (1980, int(temp_df["Year"].max()))
)

# CO2 FILTER
st.sidebar.subheader("CO2 Emissions")
co2_start, co2_end = st.sidebar.slider(
    "CO2 Years",
    int(co2_df["Year"].min()),
    int(co2_df["Year"].max()),
    (1980, int(co2_df["Year"].max()))
)

# SEA LEVEL FILTER
st.sidebar.subheader("Sea Level")
sea_start, sea_end = st.sidebar.slider(
    "Sea Level Years",
    int(sea_df["Year"].min()),
    int(sea_df["Year"].max()),
    (1993, int(sea_df["Year"].max()))
)

# RAINFALL FILTER
if not rain_df.empty:
    st.sidebar.subheader("Rainfall")
    rain_start, rain_end = st.sidebar.slider(
        "Rainfall Years",
        int(rain_df["Year"].min()),
        int(rain_df["Year"].max()),
        (1990, int(rain_df["Year"].max()))
    )
else:
    rain_start, rain_end = 0, 0
# SOIL FILTER
if not soil_df.empty:
    st.sidebar.subheader("Soil Change")
    soil_start, soil_end = st.sidebar.slider(
        "Soil Years",
        int(soil_df["Year"].min()),
        int(soil_df["Year"].max()),
        (int(soil_df["Year"].min()), int(soil_df["Year"].max()))
    )
else:
    soil_start, soil_end = 0, 0

# ======================
# FILTER DATA
# ======================

temp_f = temp_df[(temp_df["Year"] >= nasa_start) & (temp_df["Year"] <= nasa_end)]
co2_f = co2_df[(co2_df["Year"] >= co2_start) & (co2_df["Year"] <= co2_end)]
sea_f = sea_df[(sea_df["Year"] >= sea_start) & (sea_df["Year"] <= sea_end)]

if not rain_df.empty:
    rain_f = rain_df[(rain_df["Year"] >= rain_start) & (rain_df["Year"] <= rain_end)]
else:
    rain_f = rain_df
if not soil_df.empty:
    soil_f = soil_df[(soil_df["Year"] >= soil_start) & (soil_df["Year"] <= soil_end)]
else:
    soil_f = soil_df

# ======================
# VISUALIZATION
# ======================

st.subheader("🌡️ NASA Global Temperature")
st.line_chart(temp_f.set_index("Year")["Temperature_Anomaly"])
st.dataframe(temp_f)

st.subheader("🏭 Global CO2 Emissions")
st.line_chart(co2_f.set_index("Year")["CO2_Emissions"])
st.dataframe(co2_f)

st.subheader("🌊 Global Sea Level Rise")
st.line_chart(sea_f.set_index("Year")["Sea_Level_mm"])
st.dataframe(sea_f)

st.subheader("🌧️ Global Rainfall")
if not rain_df.empty:
    st.line_chart(rain_f.set_index("Year")["Rainfall_mm"])
    st.dataframe(rain_f)
else:
    st.warning("Rainfall Data Not Loaded")
st.subheader("🌱 Global Soil Change")

if not soil_df.empty:
    st.line_chart(soil_f.set_index("Year")["Soil_Value"])
    st.dataframe(soil_f)
else:
    st.warning("Soil Data Not Loaded")

# ======================
# INSIGHTS
# ======================

st.subheader("📊 Latest Climate Indicators")

if not temp_df.empty:
    st.write("🌡 Latest Temperature:", temp_df.iloc[-1]["Temperature_Anomaly"])

if not co2_df.empty:
    st.write("🏭 Latest CO2:", co2_df.iloc[-1]["CO2_Emissions"])

if not sea_df.empty:
    st.write("🌊 Latest Sea Level:", sea_df.iloc[-1]["Sea_Level_mm"])

if not rain_df.empty:
    st.write("🌧 Latest Rainfall:", rain_df.iloc[-1]["Rainfall_mm"])
if not soil_df.empty:
    st.write("🌱 Latest Soil Change:", soil_df.iloc[-1]["Soil_Value"])


st.success("✅ Dashboard Running with Real Climate Data")
