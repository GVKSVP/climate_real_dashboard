import json
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import CITIES, ICONS, INDICATORS, all_series, fetch_co2, fetch_sea, fetch_weather

ROOT = Path(__file__).parent
MODELS = ROOT / "models"

st.set_page_config(page_title="Climate Intelligence", page_icon="🌍", layout="wide")

# ======================
# STYLE
# ======================

ACCENT = {"temp": "#f97316", "rain": "#38bdf8", "soil": "#84cc16", "co2": "#a78bfa", "sea": "#22d3ee"}

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1400px;}
.hero {
  background: radial-gradient(circle at 15% 20%, rgba(56,189,248,.35), transparent 45%),
              radial-gradient(circle at 85% 80%, rgba(167,139,250,.35), transparent 45%),
              linear-gradient(135deg, #0f172a, #111827);
  border: 1px solid rgba(148,163,184,.15); border-radius: 20px;
  padding: 28px 32px; margin-bottom: 18px;
}
.hero h1 {font-size: 2.1rem; margin: 0; font-weight: 800; letter-spacing: -.02em;}
.hero p {color: #94a3b8; margin: 6px 0 0 0;}
.pill {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .75rem;
       background: rgba(56,189,248,.15); color: #7dd3fc; margin-right: 6px; margin-top: 10px;}
.card {
  background: linear-gradient(180deg, rgba(30,41,59,.75), rgba(15,23,42,.75));
  border: 1px solid rgba(148,163,184,.15); border-radius: 16px; padding: 16px 18px; height: 100%;
}
.card .lbl {color:#94a3b8; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em;}
.card .val {font-size:1.55rem; font-weight:700; margin-top:4px;}
.card .sub {font-size:.8rem; color:#94a3b8;}
.up {color:#f87171;} .down {color:#4ade80;} .neutral {color:#94a3b8;}
[data-testid="stMetric"] {
  background: rgba(30,41,59,.6); border: 1px solid rgba(148,163,184,.15);
  border-radius: 14px; padding: 14px 16px;
}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {background: rgba(30,41,59,.6); border-radius: 10px; padding: 8px 16px; height: auto;}
.stTabs [aria-selected="true"] {background: rgba(56,189,248,.18);}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(148,163,184,.12);}
</style>
""", unsafe_allow_html=True)


def style(fig, height=320):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.1, x=0), hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)")
    return fig


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def fmt(v, unit=""):
    if abs(v) >= 1000:
        s = f"{v:,.0f}"
    elif abs(v) >= 10:
        s = f"{v:,.1f}"
    else:
        s = f"{v:,.2f}"
    return f"{s} {unit}".strip()


def picker(key):
    choice = st.segmented_control("Indicator", list(INDICATORS), default="temp", key=key,
                                  format_func=lambda k: f"{ICONS[k]} {INDICATORS[k][0]}")
    return choice or "temp"


# ======================
# DATA
# ======================

@st.cache_data(ttl=24 * 3600, show_spinner="Fetching live weather from Open-Meteo…")
def get_weather():
    return fetch_weather()


@st.cache_data(ttl=24 * 3600, show_spinner="Fetching CO₂ data…")
def get_co2():
    return fetch_co2()


@st.cache_data(ttl=24 * 3600, show_spinner="Fetching sea level data…")
def get_sea():
    return fetch_sea()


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
    st.markdown("## 🌍 Climate Intelligence")
    st.caption("Live climate data + trained forecasting models")
    st.divider()
    selected_cities = st.multiselect("📍 Cities", list(CITIES), default=list(CITIES))
    this_year = date.today().year
    year_range = st.slider("📅 Year range", 1880, this_year, (1970, this_year))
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
    st.caption("Sources: Open-Meteo (ERA5) · Our World in Data · EPA/CSIRO")

if not selected_cities:
    st.warning("Select at least one city in the sidebar.")
    st.stop()

try:
    weather = get_weather()
except Exception as e:
    st.error(f"Could not load weather data from Open-Meteo: {e}")
    st.stop()

try:
    co2 = get_co2()
except Exception:
    co2 = pd.DataFrame(columns=["Year", "CO2_Emissions"])
try:
    sea = get_sea()
except Exception:
    sea = pd.DataFrame(columns=["Year", "Sea_Level_in"])

series = all_series(weather, co2, sea, selected_cities)
report, forecasts, fitted = get_models(models_mtime())


def in_range(df):
    return df[(df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])]


# ======================
# HERO + KPI CARDS
# ======================

trained = report["trained_at"][:10] if report else "not trained yet"
horizon_year = report["forecast_to"] if report else 2050
st.markdown(f"""
<div class="hero">
  <h1>🌍 Climate Intelligence Dashboard</h1>
  <p>Live observations from public climate APIs, with machine-learning forecasts to {horizon_year}.</p>
  <span class="pill">📍 {len(selected_cities)} cities</span>
  <span class="pill">📅 {year_range[0]}–{year_range[1]}</span>
  <span class="pill">🤖 Models trained: {trained}</span>
</div>
""", unsafe_allow_html=True)

cols = st.columns(len(INDICATORS))
for c, (key, (label, col, unit, _)) in zip(cols, INDICATORS.items()):
    df = series[key].dropna()
    if len(df) < 2:
        c.markdown(f'<div class="card"><div class="lbl">{ICONS[key]} {label}</div>'
                   f'<div class="val">n/a</div></div>', unsafe_allow_html=True)
        continue
    latest = df.iloc[-1]
    prev = df.iloc[-11] if len(df) > 10 else df.iloc[0]
    delta = latest[col] - prev[col]
    cls = "neutral" if key in ("rain", "soil") else ("up" if delta > 0 else "down")
    arrow = "▲" if delta > 0 else "▼"
    c.markdown(f"""
    <div class="card" style="border-top: 3px solid {ACCENT[key]}">
      <div class="lbl">{ICONS[key]} {label}</div>
      <div class="val">{fmt(latest[col], unit)}</div>
      <div class="sub"><span class="{cls}">{arrow} {fmt(abs(delta), unit)}</span>
        vs {int(prev['Year'])} · latest {int(latest['Year'])}</div>
    </div>""", unsafe_allow_html=True)

st.write("")

t_over, t_explore, t_fc, t_lab, t_method = st.tabs(
    ["📊 Overview", "🔎 Explore", "🔮 AI Forecast", "🧪 Model Lab", "📚 Methodology"])

# ======================
# OVERVIEW
# ======================

with t_over:
    keys = list(INDICATORS)
    for row in range(0, len(keys), 2):
        for c, key in zip(st.columns(2), keys[row:row + 2]):
            label, col, unit, src = INDICATORS[key]
            df = in_range(series[key])
            with c:
                st.markdown(f"#### {ICONS[key]} {label}")
                if df.empty:
                    st.info("No data in this year range.")
                    continue
                fig = go.Figure(go.Scatter(x=df["Year"], y=df[col], mode="lines", name=label,
                                           line=dict(color=ACCENT[key], width=2.5)))
                fig.add_trace(go.Scatter(x=df["Year"], y=df[col].rolling(10, min_periods=3).mean(),
                                         name="10-yr avg", line=dict(color="#e5e7eb", width=1.5, dash="dot")))
                fig.update_yaxes(title=unit)
                st.plotly_chart(style(fig, 280), width="stretch")
                st.caption(f"Source: {src}")

# ======================
# EXPLORE
# ======================

with t_explore:
    key = picker("explore")
    label, col, unit, src = INDICATORS[key]
    df = in_range(series[key])
    if df.empty:
        st.warning("No data in this year range.")
    else:
        s = df.set_index("Year")[col]
        a, b, c, d = st.columns(4)
        a.metric("Average", fmt(s.mean(), unit))
        b.metric("Lowest", fmt(s.min(), unit), f"in {int(s.idxmin())}", delta_color="off")
        c.metric("Highest", fmt(s.max(), unit), f"in {int(s.idxmax())}", delta_color="off")
        slope = pd.Series(s.values).diff().mean() * 10
        d.metric("Change per decade", f"{slope:+,.3g} {unit}")

        if key in ("temp", "rain", "soil"):
            w = in_range(weather[weather["City"].isin(selected_cities)])
            fig = go.Figure()
            for city in selected_cities:
                cw = w[w["City"] == city]
                fig.add_trace(go.Scatter(x=cw["Year"], y=cw[col], name=city, mode="lines",
                                         line=dict(width=1.2), opacity=.55))
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name="City average",
                                     line=dict(color=ACCENT[key], width=4)))
            st.plotly_chart(style(fig, 420), width="stretch")

            st.markdown("##### Decade averages by city")
            w2 = w.assign(Decade=(w["Year"] // 10 * 10).astype(int).astype(str) + "s")
            heat = w2.pivot_table(index="City", columns="Decade", values=col, aggfunc="mean")
            hm = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index,
                                      colorscale="RdBu_r" if key == "temp" else "Blues",
                                      colorbar=dict(title=unit)))
            st.plotly_chart(style(hm, 340), width="stretch")
        else:
            fig = go.Figure(go.Scatter(x=s.index, y=s.values, line=dict(color=ACCENT[key], width=3),
                                       fill="tozeroy", fillcolor=rgba(ACCENT[key], .12)))
            st.plotly_chart(style(fig, 420), width="stretch")
        with st.expander("Raw data"):
            st.dataframe(df, width="stretch", hide_index=True)

# ======================
# AI FORECAST
# ======================

with t_fc:
    if report is None:
        st.info("No trained models yet. Click **Retrain models** in the sidebar (or run `python train.py`).")
    else:
        key = picker("fc")
        label, col, unit, _ = INDICATORS[key]
        rep = report["indicators"][key]
        best = rep["leaderboard"][0]
        fc = forecasts[forecasts["indicator"] == key]
        fit = fitted[(fitted["indicator"] == key) & (fitted["Year"] >= year_range[0])].dropna()
        # Models were trained on the full 8-city average, so show that history here.
        hist = all_series(weather, co2, sea)[key].dropna()
        hist = hist[hist["Year"] >= year_range[0]]
        if key in ("temp", "rain", "soil") and len(selected_cities) != len(CITIES):
            st.caption("ℹ️ Models are trained on all 8 cities, so this tab shows the 8-city average.")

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
                                 y=list(fc["Upper"]) + list(fc["Lower"][::-1]),
                                 fill="toself", fillcolor=rgba(accent, .18), line=dict(width=0),
                                 name="95% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=hist["Year"], y=hist[col], name="Observed",
                                 line=dict(color="#e5e7eb", width=2)))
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
                   "The band is built from the model's own backtest errors and widens with √(years ahead). "
                   "These are statistical projections, not physical climate simulations — see Methodology.")
        with st.expander("Forecast table"):
            st.dataframe(fc.drop(columns="indicator").round(3), width="stretch", hide_index=True)

# ======================
# MODEL LAB
# ======================

with t_lab:
    if report is None:
        st.info("Train the models first.")
    else:
        t = report["indicators"]["temp"]
        st.markdown(f"Each indicator is tested against every candidate model on **{t['backtest']['folds']} rolling "
                    f"start years**, forecasting **1–{t['backtest']['horizon']} years ahead** on data the model "
                    f"never saw. Lowest error wins. Last trained {report['trained_at'].replace('T', ' ')}.")
        key = picker("lab")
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
                                         "Skill vs naive": "{:+.0%}"}),
                     width="stretch", hide_index=True)

# ======================
# METHODOLOGY
# ======================

with t_method:
    st.markdown((ROOT / "RESEARCH.md").read_text(encoding="utf-8"))
