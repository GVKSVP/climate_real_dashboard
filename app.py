import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import (CITIES, EXTRA, ICONS, INDICATORS, REGIONS, TIDE_GAUGES, WEATHER_KEYS, all_series,
                  fetch_all, fetch_current_year)

ROOT = Path(__file__).parent
MODELS = ROOT / "models"

st.set_page_config(page_title="India Climate Intelligence", page_icon="🇮🇳", layout="wide")

# ======================
# STYLE
# ======================

ACCENT = {"temp": "#f97316", "tmax": "#fb923c", "tmin": "#818cf8", "heat": "#ef4444", "rain": "#38bdf8",
          "monsoon": "#0ea5e9", "heavy": "#6366f1", "soil": "#84cc16", "humid": "#2dd4bf",
          "co2": "#a78bfa", "sea": "#22d3ee", "tlong": "#f43f5e", "nights": "#6366f1",
          "soilroot": "#65a30d", "dew": "#5eead4", "cloud": "#94a3b8", "aod": "#d97706", "sea_in": "#06b6d4"}
REGION_COLORS = dict(zip(REGIONS, ["#f97316", "#38bdf8", "#a78bfa", "#84cc16", "#f43f5e", "#facc15", "#2dd4bf",
                                   "#e879f9"]))
HEADLINE = ["tlong", "tmin", "heat", "nights", "monsoon", "heavy", "aod", "sea_in"]

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1450px;}
.hero {
  background: radial-gradient(circle at 12% 20%, rgba(249,115,22,.30), transparent 42%),
              radial-gradient(circle at 88% 80%, rgba(34,197,94,.25), transparent 42%),
              linear-gradient(135deg, #0f172a, #111827);
  border: 1px solid rgba(148,163,184,.15); border-radius: 20px; padding: 28px 32px; margin-bottom: 18px;
}
.hero h1 {font-size: 2.1rem; margin: 0; font-weight: 800; letter-spacing: -.02em;}
.hero p {color: #94a3b8; margin: 6px 0 0 0;}
.pill {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .75rem;
       background: rgba(56,189,248,.15); color: #7dd3fc; margin-right: 6px; margin-top: 10px;}
.card {background: linear-gradient(180deg, rgba(30,41,59,.75), rgba(15,23,42,.75));
       border: 1px solid rgba(148,163,184,.15); border-radius: 16px; padding: 14px 16px; height: 100%;}
.card .lbl {color:#94a3b8; font-size:.74rem; text-transform:uppercase; letter-spacing:.06em;}
.card .val {font-size:1.45rem; font-weight:700; margin-top:4px;}
.card .sub {font-size:.78rem; color:#94a3b8;}
.up {color:#f87171;} .down {color:#4ade80;} .neutral {color:#94a3b8;}
[data-testid="stMetric"] {background: rgba(30,41,59,.6); border: 1px solid rgba(148,163,184,.15);
                          border-radius: 14px; padding: 14px 16px;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {background: rgba(30,41,59,.6); border-radius: 10px; padding: 8px 16px; height: auto;}
.stTabs [aria-selected="true"] {background: rgba(249,115,22,.18);}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(148,163,184,.12);}
</style>
""", unsafe_allow_html=True)


def style(fig, height=320):
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)")
    return fig


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def fmt(v, unit=""):
    if pd.isna(v):
        return "n/a"
    s = f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.1f}" if abs(v) >= 10 else f"{v:,.2f}"
    return f"{s} {unit}".strip()


def pick(label, key, options=None, default="temp"):
    options = options or list(INDICATORS)
    return st.selectbox(label, options, index=options.index(default), key=key,
                        format_func=lambda k: f"{ICONS[k]} {INDICATORS[k][0]}")


# ======================
# DATA
# ======================

@st.cache_data(ttl=24 * 3600, show_spinner="Fetching NASA POWER data for 94 Indian cities + long-term records…")
def get_data():
    return fetch_all()


@st.cache_data(ttl=24 * 3600, show_spinner="Fetching this year's data so far…")
def get_ytd():
    return fetch_current_year()


@st.cache_data
def get_models(mtime):
    if not (MODELS / "report.json").exists():
        return None, None, None
    report = json.loads((MODELS / "report.json").read_text(encoding="utf-8"))
    return report, pd.read_csv(MODELS / "forecasts.csv"), pd.read_csv(MODELS / "fitted.csv")


def models_mtime():
    p = MODELS / "report.json"
    return p.stat().st_mtime if p.exists() else 0


# ======================
# SIDEBAR
# ======================

with st.sidebar:
    st.markdown("## 🇮🇳 India Climate Intelligence")
    st.caption(f"{len(CITIES)} cities · 1850 → today · trained forecasting models")
    st.divider()
    regions = st.multiselect("🧭 Regions", REGIONS, default=REGIONS)
    region_cities = [c for c, v in CITIES.items() if v[2] in regions]
    selected_cities = st.multiselect("📍 Cities", region_cities, default=region_cities,
                                     help="Weather indicators are the average of these cities.")
    this_year = date.today().year
    year_range = st.slider("📅 Year range", 1981, this_year, (1981, this_year))
    st.divider()
    st.markdown("**🤖 Models**")
    if st.button("Retrain models", width="stretch",
                 help="Re-fetch the data, backtest every candidate model and save the best ones."):
        import train
        with st.spinner("Training & backtesting models…"):
            train.main()
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption("Sources: NASA POWER · Berkeley Earth · PSMSL · Our World in Data · EPA/CSIRO. "
               "Thresholds follow IMD: heatwave Tmax ≥ 40 °C, heavy rain ≥ 64.5 mm/day.")

if not selected_cities:
    st.warning("Select at least one city in the sidebar.")
    st.stop()

try:
    D = get_data()
except Exception as e:
    st.error(f"Could not load climate data: {e}")
    st.stop()
yearly, monthly = D["yearly"], D["monthly"]
series = all_series(D, selected_cities)
series_all = all_series(D)
report, forecasts, fitted = get_models(models_mtime())
ysel = yearly[yearly["City"].isin(selected_cities)]


def in_range(df):
    return df[(df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])]


# ======================
# HERO + KPI CARDS
# ======================

trained = report["trained_at"][:10] if report else "not trained yet"
st.markdown(f"""
<div class="hero">
  <h1>🇮🇳 India Climate Intelligence Dashboard</h1>
  <p>Daily satellite & reanalysis weather for every state capital and major city, 175 years of national temperature,
     tide gauges along the coast, and machine-learning
     forecasts to {report['forecast_to'] if report else 2050}.</p>
  <span class="pill">📍 {len(selected_cities)} cities · {len(regions)} regions</span>
  <span class="pill">📅 {year_range[0]}–{year_range[1]}</span>
  <span class="pill">🤖 Models trained: {trained}</span>
</div>""", unsafe_allow_html=True)

REF = {"tlong": (1850, 1900, "1850–1900"), "sea_in": (1991, 2000, "1990s"), "aod": (2001, 2005, "2001–05"),
       "co2": (1990, 1990, "1990")}
for row in (HEADLINE[:4], HEADLINE[4:]):
    for c, key in zip(st.columns(4), row):
        label, col, unit, _ = INDICATORS[key]
        df = series[key].dropna()
        if len(df) < 2:
            continue
        latest = df.iloc[-1]
        y0, y1, ref = REF.get(key, (1981, 1990, "1981–90"))
        delta = latest[col] - df[df["Year"].between(y0, y1)][col].mean()
        warm_bad = key in ("temp", "tlong", "tmin", "heat", "nights", "heavy", "co2", "aod", "sea_in")
        cls = ("up" if delta > 0 else "down") if warm_bad else "neutral"
        c.markdown(f"""
        <div class="card" style="border-top: 3px solid {ACCENT[key]}">
          <div class="lbl">{ICONS[key]} {label}</div>
          <div class="val">{fmt(latest[col], unit)}</div>
          <div class="sub"><span class="{cls}">{'▲' if delta > 0 else '▼'} {fmt(abs(delta), unit)}</span>
            vs {ref} avg · {int(latest['Year'])}</div>
        </div>""", unsafe_allow_html=True)
    st.write("")
st.write("")

t_over, t_now, t_map, t_city, t_long, t_fc, t_lab, t_method = st.tabs(
    ["📊 Overview", f"📆 {date.today().year} so far", "🗺️ India Map", "🏙️ City Deep-Dive", "📜 Long-term & Coasts",
     "🔮 AI Forecast", "🧪 Model Lab", "📚 Methodology"])

# ======================
# OVERVIEW
# ======================

with t_over:
    keys = list(INDICATORS)
    for row in range(0, len(keys), 3):
        for c, key in zip(st.columns(3), keys[row:row + 3]):
            label, col, unit, src = INDICATORS[key]
            df = in_range(series[key]).dropna()
            with c:
                st.markdown(f"##### {ICONS[key]} {label}")
                if df.empty:
                    st.info("No data in this year range.")
                    continue
                fig = go.Figure(go.Scatter(x=df["Year"], y=df[col], mode="lines", name=label,
                                           line=dict(color=ACCENT[key], width=2.2)))
                fig.add_trace(go.Scatter(x=df["Year"], y=df[col].rolling(10, min_periods=3).mean(),
                                         name="10-yr avg", line=dict(color="#e5e7eb", width=1.4, dash="dot")))
                fig.update_yaxes(title=unit)
                fig.update_layout(showlegend=False)
                st.plotly_chart(style(fig, 230), width="stretch")
                st.caption(f"{src} · dotted = 10-yr average")

    st.markdown("#### 🧭 Regional comparison")
    key = pick("Indicator", "region_ind", WEATHER_KEYS)
    label, col, unit, _ = INDICATORS[key]
    reg = in_range(ysel).groupby(["Region", "Year"], as_index=False)[col].mean()
    fig = go.Figure()
    for r in regions:
        d = reg[reg["Region"] == r]
        fig.add_trace(go.Scatter(x=d["Year"], y=d[col].rolling(5, min_periods=1).mean(), name=r,
                                 line=dict(color=REGION_COLORS[r], width=2.4)))
    fig.update_yaxes(title=f"{unit} (5-yr avg)")
    st.plotly_chart(style(fig, 380), width="stretch")

# ======================
# YEAR SO FAR
# ======================

with t_now:
    yr = date.today().year
    try:
        ytd = get_ytd()
    except Exception as e:
        ytd = pd.DataFrame()
        st.warning(f"Could not load {yr} data: {e}")
    if ytd.empty:
        st.info(f"No complete months of {yr} are available from NASA POWER yet.")
    else:
        months_done = sorted(ytd["Month"].unique())
        mnames = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        span = f"{mnames[months_done[0] - 1]}–{mnames[months_done[-1] - 1]}"
        st.markdown(f"Complete months of **{yr}** so far (**{span}**) compared with the same months in the "
                    f"**1991–2020 normal**. NASA POWER publishes with a short delay, so the latest weeks aren't in yet.")
        base = monthly[monthly["Year"].between(1991, 2020) & monthly["Month"].isin(months_done)]
        base = base.groupby(["City", "Month"]).mean(numeric_only=True).reset_index()
        cur = ytd[ytd["City"].isin(selected_cities)]
        bsel = base[base["City"].isin(selected_cities)]

        def agg(df):
            g = df.groupby("City")
            return pd.DataFrame({"Tmean": g["Tmean"].mean(), "Tmax": g["Tmax"].mean(), "Tmin": g["Tmin"].mean(),
                                 "Rain": g["Rainfall_mm"].sum()})

        now, normal = agg(cur), agg(bsel)
        diff = (now - normal).dropna()
        diff["Rain %"] = (now["Rain"] / normal["Rain"] - 1) * 100
        a, b, c, d = st.columns(4)
        a.metric("Avg temperature vs normal", f"{diff['Tmean'].mean():+.2f} °C",
                 f"{(diff['Tmean'] > 0).mean():.0%} of cities warmer", delta_color="off")
        b.metric("Day max vs normal", f"{diff['Tmax'].mean():+.2f} °C")
        c.metric("Night min vs normal", f"{diff['Tmin'].mean():+.2f} °C")
        d.metric("Rainfall vs normal", f"{diff['Rain %'].median():+.0f}%", "median city", delta_color="off")

        left, right = st.columns([1.3, 1])
        with left:
            st.markdown("##### Month by month: average of selected cities")
            cm_ = cur.groupby("Month")[["Tmean", "Rainfall_mm"]].mean()
            bm_ = bsel.groupby("Month")[["Tmean", "Rainfall_mm"]].mean()
            x = [mnames[m - 1] for m in cm_.index]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=x, y=bm_["Rainfall_mm"], name="Rain normal", marker_color="rgba(56,189,248,.3)"))
            fig.add_trace(go.Bar(x=x, y=cm_["Rainfall_mm"], name=f"Rain {yr}", marker_color="#38bdf8"))
            fig.add_trace(go.Scatter(x=x, y=bm_["Tmean"], name="Temp normal", yaxis="y2",
                                     line=dict(color="rgba(249,115,22,.5)", dash="dot")))
            fig.add_trace(go.Scatter(x=x, y=cm_["Tmean"], name=f"Temp {yr}", yaxis="y2",
                                     line=dict(color="#f97316", width=3)))
            fig.update_layout(barmode="group", yaxis=dict(title="mm"),
                              yaxis2=dict(title="°C", overlaying="y", side="right", showgrid=False))
            st.plotly_chart(style(fig, 400), width="stretch")
        with right:
            st.markdown(f"##### Cities: {yr} vs normal")
            t = diff.reset_index()[["City", "Tmean", "Tmax", "Tmin", "Rain %"]]
            t.insert(1, "State", t["City"].map(lambda c_: CITIES[c_][3]))
            t = t.sort_values("Tmean", ascending=False).rename(columns={
                "Tmean": "Δ Avg °C", "Tmax": "Δ Max °C", "Tmin": "Δ Min °C"})
            st.dataframe(t.style.format({"Δ Avg °C": "{:+.2f}", "Δ Max °C": "{:+.2f}", "Δ Min °C": "{:+.2f}",
                                         "Rain %": "{:+.0f}%"})
                         .background_gradient(cmap="RdBu_r", subset=["Δ Avg °C"], vmin=-2, vmax=2)
                         .background_gradient(cmap="BrBG", subset=["Rain %"], vmin=-60, vmax=60),
                         width="stretch", hide_index=True, height=400)

# ======================
# INDIA MAP + RANKINGS
# ======================

with t_map:
    a, b = st.columns([1, 1])
    with a:
        key = pick("Indicator", "map_ind", WEATHER_KEYS, default="tmin")
    with b:
        mode = st.radio("Show", ["Change: last 10 yrs vs first 10 yrs on record", "Recent average (last 10 yrs)"],
                        horizontal=True)
    label, col, unit, _ = INDICATORS[key]
    last = int(yearly["Year"].max())
    first = int(ysel.dropna(subset=[col])["Year"].min())
    early = ysel[ysel["Year"].between(first, first + 9)].groupby("City")[col].mean()
    recent = ysel[ysel["Year"] > last - 10].groupby("City")[col].mean()
    change = mode.startswith("Change")
    vals = (recent - early) if change else recent
    m = pd.DataFrame({"City": vals.index, "Value": vals.values})
    m["lat"] = m["City"].map(lambda c: CITIES[c][0])
    m["lon"] = m["City"].map(lambda c: CITIES[c][1])
    m["Region"] = m["City"].map(lambda c: CITIES[c][2])
    m["State"] = m["City"].map(lambda c: CITIES[c][3])

    scale = "RdBu_r" if key in ("temp", "tmax", "tmin", "heat") else "BrBG"
    rng = m["Value"].abs().max() if change else None
    fig = go.Figure(go.Scattergeo(
        lat=m["lat"], lon=m["lon"], text=m["City"], mode="markers+text", textposition="top center",
        textfont=dict(size=10, color="#cbd5e1"),
        marker=dict(size=16, color=m["Value"], colorscale=scale if change else "Turbo",
                    cmin=-rng if change else None, cmax=rng if change else None,
                    line=dict(width=1, color="#0f172a"),
                    colorbar=dict(title=("Δ " if change else "") + unit)),
        customdata=m[["State", "Value"]],
        hovertemplate="<b>%{text}</b>, %{customdata[0]}<br>" + ("Change" if change else "Average")
                      + ": %{customdata[1]:.2f} " + unit + "<extra></extra>"))
    fig.update_geos(scope="asia", lataxis_range=[6, 37], lonaxis_range=[67, 98], showcountries=True,
                    countrycolor="#475569", showland=True, landcolor="#1e293b", showocean=True,
                    oceancolor="#0b1120", showlakes=False, bgcolor="rgba(0,0,0,0)", showframe=False)
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      template="plotly_dark")

    left, right = st.columns([1.5, 1])
    with left:
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown(f"##### 🏆 City ranking: {label}")
        rank = m.sort_values("Value", ascending=False)[["City", "State", "Region", "Value"]]
        rank = rank.rename(columns={"Value": ("Δ " if change else "") + unit})
        st.dataframe(rank.style.format({rank.columns[-1]: "{:+.2f}" if change else "{:.2f}"})
                     .background_gradient(cmap="RdBu_r" if key in ("temp", "tmax", "tmin", "heat") else "BrBG",
                                          subset=[rank.columns[-1]]),
                     width="stretch", hide_index=True, height=560)

# ======================
# CITY DEEP-DIVE
# ======================

with t_city:
    city = st.selectbox("City", list(CITIES), index=list(CITIES).index("Delhi"),
                        format_func=lambda c: f"{c} · {CITIES[c][3]} ({CITIES[c][2]})")
    cy = in_range(yearly[yearly["City"] == city])
    cm = monthly[monthly["City"] == city]
    last = int(yearly["Year"].max())

    cols = st.columns(5)
    for c, key in zip(cols, ["tmin", "tmax", "heat", "monsoon", "heavy"]):
        label, col, unit, _ = INDICATORS[key]
        full = yearly[yearly["City"] == city]
        e = full[full["Year"].between(1981, 1990)][col].mean()
        r = full[full["Year"] > last - 10][col].mean()
        c.metric(f"{ICONS[key]} {label}", fmt(r, unit), f"{r - e:+.2f} vs 1980s",
                 delta_color="inverse" if key in ("tmin", "tmax", "heat", "heavy") else "normal")

    left, right = st.columns(2)
    with left:
        st.markdown("##### 📅 Monthly climate: then vs now")
        old = cm[cm["Year"].between(1981, 2000)].groupby("Month").mean(numeric_only=True)
        new = cm[cm["Year"] > last - 20].groupby("Month").mean(numeric_only=True)
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=months, y=old["Rainfall_mm"], name="Rain 1981–2000",
                             marker_color="rgba(56,189,248,.35)"))
        fig.add_trace(go.Bar(x=months, y=new["Rainfall_mm"], name=f"Rain {last - 19}–{last}",
                             marker_color="#38bdf8"))
        fig.add_trace(go.Scatter(x=months, y=old["Tmax"], name="Max temp 1981–2000", yaxis="y2",
                                 line=dict(color="rgba(249,115,22,.5)", dash="dot")))
        fig.add_trace(go.Scatter(x=months, y=new["Tmax"], name=f"Max temp {last - 19}–{last}", yaxis="y2",
                                 line=dict(color="#f97316", width=3)))
        fig.update_layout(yaxis=dict(title="Rain (mm)"), barmode="group",
                          yaxis2=dict(title="°C", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(style(fig, 400), width="stretch")
    with right:
        st.markdown("##### 🌡️ Temperature & heatwave days")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cy["Year"], y=cy["Heatwave_Days"], name="Heatwave days (≥40 °C)",
                             marker_color="rgba(239,68,68,.55)", yaxis="y2"))
        fig.add_trace(go.Scatter(x=cy["Year"], y=cy["Tmax"], name="Avg max", line=dict(color="#f97316", width=2.5)))
        fig.add_trace(go.Scatter(x=cy["Year"], y=cy["Tmin"], name="Avg min", line=dict(color="#818cf8", width=2.5)))
        fig.update_layout(yaxis=dict(title="°C"),
                          yaxis2=dict(title="days", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(style(fig, 400), width="stretch")

    st.markdown("##### 🌀 Monsoon rainfall & heavy-rain days")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=cy["Year"], y=cy["Monsoon_mm"], name="Monsoon rain (Jun–Sep)",
                         marker_color="#0ea5e9"))
    fig.add_trace(go.Scatter(x=cy["Year"], y=cy["Heavy_Rain_Days"], name="Heavy-rain days", yaxis="y2",
                             mode="lines+markers", line=dict(color="#c084fc", width=2)))
    fig.update_layout(yaxis=dict(title="mm"), yaxis2=dict(title="days", overlaying="y", side="right",
                                                         showgrid=False))
    st.plotly_chart(style(fig, 340), width="stretch")

    st.markdown("##### 🔬 More variables")
    full = yearly[yearly["City"] == city]
    r1 = st.columns(4)
    hot = full.loc[full["Hottest_Day_C"].idxmax()]
    wet = full.loc[full["Wettest_Day_mm"].idxmax()]
    r1[0].metric("🔥 Hottest day on record", f"{hot['Hottest_Day_C']:.1f} °C", f"in {int(hot['Year'])}",
                 delta_color="off")
    r1[1].metric("⛈️ Wettest day on record", f"{wet['Wettest_Day_mm']:.0f} mm", f"in {int(wet['Year'])}",
                 delta_color="off")
    r1[2].metric("😷 Aerosol haze (last 10 yrs)", fmt(full.tail(10)["AOD"].mean(), "AOD"))
    r1[3].metric("☁️ Cloud cover (last 10 yrs)", fmt(full.tail(10)["Cloud"].mean(), "%"))
    var_opts = {**{v[1]: (v[0], v[2]) for k, v in INDICATORS.items() if k in WEATHER_KEYS}, **EXTRA,
                "Hottest_Day_C": ("Hottest day of the year", "°C"),
                "Wettest_Day_mm": ("Wettest day of the year", "mm")}
    chosen = st.multiselect("Plot variables", list(var_opts), default=["Soil_Root", "AOD", "Hottest_Day_C"],
                            format_func=lambda v: f"{var_opts[v][0]} ({var_opts[v][1]})")
    for v in chosen:
        d_ = cy[["Year", v]].dropna()
        fig = go.Figure(go.Scatter(x=d_["Year"], y=d_[v], mode="lines+markers", name=var_opts[v][0],
                                   line=dict(width=2.2)))
        fig.update_layout(title=dict(text=f"{var_opts[v][0]} ({var_opts[v][1]})", font=dict(size=13)),
                          showlegend=False)
        st.plotly_chart(style(fig, 240), width="stretch")

    with st.expander(f"All yearly data for {city}"):
        show = cy.drop(columns=["City", "Region", "State"]).round(2)
        st.dataframe(show, width="stretch", hide_index=True)
        st.download_button("Download CSV", show.to_csv(index=False), f"{city}_climate.csv", "text/csv")

# ======================
# LONG-TERM & COASTS
# ======================

with t_long:
    bk = D["berkeley"]
    st.markdown("#### 📜 175 years of Indian temperature")
    st.caption("Berkeley Earth India-average temperature, °C relative to 1951–1980. Each stripe is one year.")
    stripes = go.Figure(go.Heatmap(z=[bk["India_Temp_Anomaly"]], x=bk["Year"], y=[""], colorscale="RdBu_r",
                                   zmid=0, showscale=False, hovertemplate="%{x}: %{z:+.2f} °C<extra></extra>"))
    stripes.update_yaxes(visible=False)
    st.plotly_chart(style(stripes, 140), width="stretch")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=bk["Year"], y=bk["India_Temp_Anomaly"], name="Yearly anomaly",
                         marker_color=["#ef4444" if v > 0 else "#3b82f6" for v in bk["India_Temp_Anomaly"]]))
    fig.add_trace(go.Scatter(x=bk["Year"], y=bk["India_Temp_Anomaly"].rolling(20, min_periods=5).mean(),
                             name="20-yr average", line=dict(color="#fde68a", width=3)))
    fig.update_yaxes(title="°C vs 1951–1980")
    st.plotly_chart(style(fig, 360), width="stretch")
    pre = bk[bk["Year"].between(1850, 1900)]["India_Temp_Anomaly"].mean()
    rec = bk.tail(10)["India_Temp_Anomaly"].mean()
    st.caption(f"The last 10 years of the record average **{rec - pre:+.2f} °C** compared with 1850–1900. "
               f"The Berkeley Earth regional series ends in {int(bk['Year'].max())}.")

    st.markdown("#### ⚓ Sea level along India's coast")
    tides = D["tides"]
    have = set(tides["Gauge"])
    gauges = st.multiselect("Tide gauges", sorted(have),
                            default=[g for g in ["Mumbai", "Chennai", "Kochi", "Visakhapatnam",
                                                 "Kolkata (Garden Reach)"] if g in have])
    fig = go.Figure()
    for g in gauges:
        d_ = tides[tides["Gauge"] == g]
        fig.add_trace(go.Scatter(x=d_["Year"], y=d_["Sea_mm"], name=g, mode="lines", line=dict(width=1.6)))
    ind = series_all["sea_in"]
    fig.add_trace(go.Scatter(x=ind["Year"], y=ind["India_Sea_mm"].rolling(5, min_periods=2).mean(),
                             name="India average (5-yr)", line=dict(color="#22d3ee", width=4)))
    fig.update_yaxes(title="mm vs 1991–2010")
    st.plotly_chart(style(fig, 420), width="stretch")
    rates = []
    for g, d_ in tides.groupby("Gauge"):
        d_ = d_[d_["Year"] >= 1970]
        if len(d_) >= 15:
            rates.append({"Gauge": g, "Years": f"{int(d_['Year'].min())}–{int(d_['Year'].max())}",
                          "Trend (mm/yr)": np.polyfit(d_["Year"], d_["Sea_mm"], 1)[0]})
    if rates:
        st.markdown("##### Rise since 1970 at each gauge")
        st.dataframe(pd.DataFrame(rates).sort_values("Trend (mm/yr)", ascending=False)
                     .style.format({"Trend (mm/yr)": "{:+.2f}"}), width="stretch", hide_index=True)
        st.caption("Tide gauges measure sea level relative to the land, so local land sinking (for example in the "
                   "river deltas near Kolkata and Haldia) adds to the ocean's own rise.")

# ======================
# AI FORECAST
# ======================

with t_fc:
    if report is None:
        st.info("No trained models yet. Click **Retrain models** in the sidebar (or run `python train.py`).")
    else:
        key = pick("Indicator", "fc_ind")
        label, col, unit, _ = INDICATORS[key]
        rep = report["indicators"][key]
        best = rep["leaderboard"][0]
        fc = forecasts[forecasts["indicator"] == key]
        fit = fitted[(fitted["indicator"] == key) & (fitted["Year"] >= year_range[0])].dropna()
        hist = series_all[key].dropna()
        hist = hist[hist["Year"] >= year_range[0]]
        if key in WEATHER_KEYS:
            st.caption("ℹ️ Models are trained on the average of all cities, so this tab ignores the city filter.")

        last_obs = hist.iloc[-1]
        f_end = fc.iloc[-1]
        f2030 = fc[fc["Year"] == 2030]
        a, b, c, d = st.columns(4)
        if not f2030.empty:
            r = f2030.iloc[0]
            a.metric("Forecast 2030", fmt(r["Prediction"], unit),
                     f"{r['Prediction'] - last_obs[col]:+,.3g} vs {int(last_obs['Year'])}", delta_color="off")
        b.metric(f"Forecast {int(f_end['Year'])}", fmt(f_end["Prediction"], unit),
                 f"95% range {fmt(f_end['Lower'])} – {fmt(f_end['Upper'])}", delta_color="off")
        c.metric("Winning model", best["model"].split(" (")[0])
        d.metric("Better than naive baseline", f"{best['skill_vs_naive']:+.0%}",
                 f"backtest error ±{best['mae']:,.3g} {unit}", delta_color="off")

        accent = ACCENT[key]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(fc["Year"]) + list(fc["Year"][::-1]),
                                 y=list(fc["Upper"]) + list(fc["Lower"][::-1]), fill="toself",
                                 fillcolor=rgba(accent, .18), line=dict(width=0), name="95% range",
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=hist["Year"], y=hist[col], name="Observed", line=dict(color="#e5e7eb", width=2)))
        if not fit.empty:
            fig.add_trace(go.Scatter(x=fit["Year"], y=fit["Fitted"], name="Model fit",
                                     line=dict(color=accent, width=1.5, dash="dot")))
        fig.add_trace(go.Scatter(x=[last_obs["Year"]] + list(fc["Year"]),
                                 y=[last_obs[col]] + list(fc["Prediction"]),
                                 name="Forecast", line=dict(color=accent, width=3.5)))
        fig.add_vline(x=last_obs["Year"], line=dict(color="rgba(148,163,184,.4)", dash="dash"))
        fig.add_annotation(x=last_obs["Year"], y=1, yref="paper", text=" forecast ▸", showarrow=False,
                           xanchor="left", font=dict(color="#94a3b8"))
        fig.update_yaxes(title=unit)
        st.plotly_chart(style(fig, 480), width="stretch")
        st.caption(f"Trained on {rep['train_years'][0]}–{rep['train_years'][1]} ({rep['n_obs']} years). "
                   "The band comes from the model's own backtest errors and widens with √(years ahead). "
                   "These are statistical projections, not physical climate simulations; see Methodology.")
        with st.expander("Forecast table"):
            st.dataframe(fc.drop(columns="indicator").round(3), width="stretch", hide_index=True)

        st.markdown("#### 📋 All forecasts at a glance")
        rows = []
        for k, rp in report["indicators"].items():
            f = forecasts[forecasts["indicator"] == k]
            h = series_all[k].dropna()
            f30 = f[f["Year"] == 2030]["Prediction"]
            rows.append({"Indicator": f"{ICONS[k]} {rp['label']}", "Unit": rp["unit"],
                         f"Latest ({int(h['Year'].iloc[-1])})": h.iloc[-1, 1],
                         "2030": f30.iloc[0] if len(f30) else None,
                         str(int(f["Year"].iloc[-1])): f["Prediction"].iloc[-1],
                         "Model": rp["best_model"], "Skill": rp["leaderboard"][0]["skill_vs_naive"]})
        t = pd.DataFrame(rows)
        st.dataframe(t.style.format({c: "{:,.2f}" for c in t.columns[2:5]} | {"Skill": "{:+.0%}"}),
                     width="stretch", hide_index=True)

# ======================
# MODEL LAB
# ======================

with t_lab:
    if report is None:
        st.info("Train the models first.")
    else:
        t = report["indicators"]["temp"]
        st.markdown(f"Each indicator is tested against every candidate model across **{t['backtest']['folds']} "
                    f"rolling start years**, forecasting **1–{t['backtest']['horizon']} years ahead** on data the "
                    f"model never saw. Lowest error wins. Last trained {report['trained_at'].replace('T', ' ')}.")
        key = pick("Indicator", "lab_ind")
        rep = report["indicators"][key]
        unit = rep["unit"]
        lb = pd.DataFrame(rep["leaderboard"])

        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("##### 🏆 Leaderboard: mean absolute error")
            colors = [ACCENT[key] if i == 0 else "#475569" for i in range(len(lb))]
            fig = go.Figure(go.Bar(x=lb["mae"], y=lb["model"], orientation="h", marker_color=colors,
                                   text=[f"{v:,.3g}" for v in lb["mae"]], textposition="outside"))
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(title=f"MAE ({unit})")
            fig.update_layout(hovermode="closest")
            st.plotly_chart(style(fig, 380), width="stretch")
        with right:
            st.markdown("##### 📉 Error vs. years ahead (top 4)")
            fig = go.Figure()
            for i, r in lb.head(4).iterrows():
                fig.add_trace(go.Scatter(x=list(range(1, len(r["mae_by_horizon"]) + 1)), y=r["mae_by_horizon"],
                                         name=r["model"], mode="lines+markers",
                                         line=dict(width=3.5 if i == 0 else 1.5)))
            fig.update_xaxes(title="Years ahead")
            fig.update_yaxes(title=f"MAE ({unit})")
            st.plotly_chart(style(fig, 380), width="stretch")

        table = lb[["model", "mae", "rmse", "skill_vs_naive"]].rename(columns={
            "model": "Model", "mae": f"MAE ({unit})", "rmse": f"RMSE ({unit})", "skill_vs_naive": "Skill vs naive"})
        st.dataframe(table.style.format({f"MAE ({unit})": "{:,.4g}", f"RMSE ({unit})": "{:,.4g}",
                                         "Skill vs naive": "{:+.0%}"}), width="stretch", hide_index=True)

# ======================
# METHODOLOGY
# ======================

with t_method:
    st.markdown((ROOT / "RESEARCH.md").read_text(encoding="utf-8"))
