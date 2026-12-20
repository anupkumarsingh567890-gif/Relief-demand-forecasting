"""Streamlit app for the Nepal relief demand forecasting project. Run: streamlit run streamlit_app.py"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from numpy_lstm import QuantileLSTMEnsemble  # noqa: E402

RES = ROOT / "outputs" / "results"
DISTRICTS = ["Jhapa", "Morang", "Sunsari"]
HIST_COLS = ["rain_sum", "rain_max", "rain_4w", "rh", "t2m", "log_incidents", "woy_sin", "woy_cos"]
SEQ_LEN = 8
BLUE, BAND, ORANGE, GREY = "#257de0", "rgba(37,125,224,0.22)", "#f47230", "#8c8c8c"
MODELS = {"Quantile LSTM": "lstm", "Quantile gradient boosting": "gbm",
          "LSTM-SVR hybrid": "svr", "Seasonal climatology": "clim"}
SETTINGS = {"With rainfall outlook (B)": "B", "Past 8 weeks only (A)": "A"}

st.set_page_config(page_title="Nepal Flood Relief Demand Forecast", page_icon="🌧️", layout="wide")


@st.cache_data
def load_tables():
    panel = pd.read_csv(ROOT / "data" / "processed" / "weekly_panel.csv", parse_dates=["week"])
    test = pd.read_csv(RES / "test_predictions.csv", parse_dates=["week"])
    return panel, test


@st.cache_data
def load_csv(name):
    return pd.read_csv(RES / name)


@st.cache_resource
def load_model():
    return QuantileLSTMEnsemble(ROOT / "models" / "quantile_lstm.npz")


def forecast(panel, district, week, setting, rain_sum=None, rain_max=None):
    """P10, P50, P90 incident counts. rain_sum / rain_max may be arrays (one forecast per value)."""
    d = panel[panel["district"] == district].sort_values("week")
    hist = d[d["week"] < week].tail(SEQ_LEN)[HIST_COLS].to_numpy(np.float32)
    woy = pd.Timestamp(week).isocalendar().week
    angle = 2 * np.pi * woy / 52.18
    base = [np.sin(angle), np.cos(angle), *[float(district == x) for x in DISTRICTS]]
    if setting == "A":
        nxt = np.array([base], dtype=np.float32)
    else:
        rs, rm = np.atleast_1d(rain_sum), np.atleast_1d(rain_max)
        nxt = np.array([base + [a, b] for a, b in zip(rs, rm)], dtype=np.float32)
    return load_model().predict_counts(np.repeat(hist[None], len(nxt), axis=0), nxt, setting)


def style(fig, height=380, ytitle=None, xtitle=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    fig.update_yaxes(title=ytitle, rangemode="tozero")
    fig.update_xaxes(title=xtitle, showgrid=False)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


panel, test = load_tables()

st.title("Relief demand forecasting for Nepal floods")
st.write("Forecasts next week's number of flood and heavy-rain incidents in three districts of Koshi Province, "
         "as a range instead of a single number. Main model: a Quantile LSTM trained on 2016–2022.")

tab_fc, tab_test, tab_models, tab_data, tab_about = st.tabs(
    ["Forecast", "Test results", "Model comparison", "Data", "About"])

# ------------------------------------------------------------------ forecast
with tab_fc:
    c1, c2, c3 = st.columns(3)
    district = c1.selectbox("District", DISTRICTS)
    next_week = panel["week"].max() + pd.Timedelta(days=7)
    weeks = [next_week] + sorted(panel.loc[panel["week"] >= "2024-01-01", "week"].unique(), reverse=True)
    weeks = [pd.Timestamp(w) for w in weeks]
    week = c2.selectbox("Week starting (Monday)", weeks, index=weeks.index(pd.Timestamp("2024-07-01")),
                        format_func=lambda w: f"{w:%d %b %Y}" + (" (first week after the data)" if w == next_week else ""))
    setting = SETTINGS[c3.selectbox("Information used", list(SETTINGS))]

    row = panel[(panel["district"] == district) & (panel["week"] == week)]
    actual = int(row["incidents"].iloc[0]) if len(row) else None
    obs_rain = float(row["rain_sum"].iloc[0]) if len(row) else 0.0
    obs_max = float(row["rain_max"].iloc[0]) if len(row) else 0.0
    rain_cap = int(np.ceil(panel["rain_sum"].max() / 10) * 10)

    rain_sum = rain_max = None
    if setting == "B":
        k = f"{district}-{week:%Y%m%d}"
        s1, s2 = st.columns(2)
        rain_sum = s1.slider("Rainfall expected that week (mm)", 0, rain_cap, int(round(obs_rain)), key=f"sum-{k}",
                             help="Starts at the rainfall that was actually observed. Move it to test another scenario.")
        share0 = int(round(100 * obs_max / obs_rain)) if obs_rain > 0 else 35
        share = s2.slider("Share of it falling on the wettest day (%)", 15, 100, min(max(share0, 15), 100),
                          key=f"share-{k}")
        rain_max = rain_sum * share / 100
        # untouched sliders -> use the exact observed values, so the result equals the report
        if len(row) and rain_sum == int(round(obs_rain)) and share == min(max(share0, 15), 100):
            rain_sum, rain_max = obs_rain, obs_max

    p10, p50, p90 = forecast(panel, district, week, setting, rain_sum, rain_max)[0]
    alert = int(round(p90))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Low (P10)", f"{p10:.1f}")
    m2.metric("Likely (P50)", f"{p50:.1f}")
    m3.metric("High (P90), plan for this", f"{p90:.1f}")
    m4.metric("What happened", "not recorded" if actual is None else f"{actual}")
    if alert >= 1:
        st.warning(f"**Alert week.** Prepare {district} for up to about {alert} incident{'s' if alert > 1 else ''}.", icon="⚠️")
    else:
        st.success("**No alert.** The high estimate rounds to zero incidents.", icon="✅")
    if actual is not None and actual > max(alert, 0):
        st.caption(f"The model was too low here: {actual} incident{'s' if actual != 1 else ''} were recorded "
                   "against the high estimate above. "
                   "It often underestimates the most extreme weeks.")

    left, right = st.columns(2)
    with left:
        st.subheader("The 8 weeks before")
        h = panel[(panel["district"] == district) & (panel["week"] < week)].tail(SEQ_LEN)
        fig = go.Figure(go.Bar(x=h["week"], y=h["rain_sum"], marker_color=BLUE, name="Rainfall",
                               customdata=h["incidents"],
                               hovertemplate="%{y:.0f} mm, %{customdata} incidents<extra></extra>"))
        show(style(fig, 320, "Rainfall (mm per week)"), "hist")
    with right:
        st.subheader("How rainfall changes the forecast")
        if setting == "B":
            grid = np.linspace(0, rain_cap, 60)
            ratio = rain_max / rain_sum if rain_sum else 0.35
            q = forecast(panel, district, week, "B", grid, grid * ratio)
            fig = go.Figure()
            fig.add_scatter(x=grid, y=q[:, 2], mode="lines", line=dict(color=BLUE, width=2), name="High (P90)",
                            fill="tozeroy", fillcolor=BAND, hovertemplate="%{y:.1f} incidents<extra></extra>")
            fig.add_scatter(x=[rain_sum], y=[p90], mode="markers", name="Your scenario",
                            marker=dict(color=ORANGE, size=11, line=dict(color="white", width=2)),
                            hovertemplate="%{y:.1f} incidents<extra></extra>")
            show(style(fig, 320, "High estimate (incidents)", "Rainfall that week (mm)"), "curve")
        else:
            st.info("Choose “With rainfall outlook (B)” to see this chart. Setting A does not use next week's rainfall.")

# ------------------------------------------------------------------ test results
with tab_test:
    c1, c2, c3 = st.columns(3)
    d2 = c1.selectbox("District", DISTRICTS, key="d2")
    model = c2.selectbox("Model", list(MODELS))
    s2_ = SETTINGS[c3.selectbox("Information used", list(SETTINGS), key="s2")]
    tag = MODELS[model] + s2_
    t = test[test["district"] == d2]
    fig = go.Figure()
    if model == "LSTM-SVR hybrid":
        fig.add_scatter(x=t["week"], y=t[f"{tag}_p50"], mode="lines", name="Point forecast",
                        line=dict(color=BLUE, width=2), hovertemplate="%{y:.1f}")
        alert_col = f"{tag}_p50"
    else:
        fig.add_scatter(x=t["week"], y=t[f"{tag}_p10"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=t["week"], y=t[f"{tag}_p90"], mode="lines", line=dict(color=BLUE, width=1.5), fill="tonexty",
                        fillcolor=BAND, name="P10 to P90 range (line = P90)", hovertemplate="%{y:.1f}")
        alert_col = f"{tag}_p90"
    fig.add_scatter(x=t["week"], y=t["incidents"], mode="markers", name="Recorded incidents",
                    marker=dict(color=ORANGE, size=8, line=dict(color="white", width=1)), hovertemplate="%{y}")
    show(style(fig, 420, "Incidents per week"), "test")

    flagged, active = t[alert_col].round() >= 1, t["incidents"] > 0
    a, b, c = st.columns(3)
    a.metric("Flood weeks flagged", f"{int((flagged & active).sum())} of {int(active.sum())}")
    b.metric("Quiet weeks flagged (false alarms)", f"{int((flagged & ~active).sum())} of {int((~active).sum())}")
    c.metric("Recorded incidents, Jan 2024 to Oct 2025", int(t["incidents"].sum()))
    with st.expander("See the weekly numbers"):
        cols = [x for x in t.columns if x.startswith(tag)]
        names = {f"{tag}_p10": "P10", f"{tag}_p50": "P50" if "svr" not in tag else "Forecast", f"{tag}_p90": "P90"}
        tbl = t[["week", "incidents", "rain_sum_mm"] + cols].rename(
            columns={"week": "Week", "incidents": "Incidents", "rain_sum_mm": "Rainfall (mm)", **names})
        num = tbl.columns.drop("Week")
        tbl[num] = tbl[num].round(2)
        st.dataframe(tbl, hide_index=True,
                     column_config={"Week": st.column_config.DateColumn(format="D MMM YYYY")})

# ------------------------------------------------------------------ comparison
with tab_models:
    comp = load_csv("model_comparison_test.csv")
    s3 = SETTINGS[st.radio("Information used", list(SETTINGS), horizontal=True)]
    cc = comp[comp["setting"].str.startswith(s3)].copy()
    if s3 == "B":
        st.write("With a rainfall outlook, the **Quantile LSTM** is best at separating flood weeks from quiet weeks, "
                 "and it raises fewer false alarms than the other two range forecasts.")
    else:
        st.write("Without a rainfall outlook the Quantile LSTM loses its lead on pinball loss: **gradient boosting** and "
                 "even the simple seasonal average do better. Most of the skill comes from knowing next week's rain.")
    view = cc[["model", "pinball_loss", "AUC", "flood_weeks_flagged", "quiet_weeks_flagged", "incidents_within_alert_level"]]
    st.dataframe(view.rename(columns={
        "model": "Model", "pinball_loss": "Pinball loss (lower is better)", "AUC": "AUC (higher is better)",
        "flood_weeks_flagged": "Flood weeks flagged", "quiet_weeks_flagged": "Quiet weeks flagged",
        "incidents_within_alert_level": "Incidents within alert level"}), hide_index=True)
    cc = cc.sort_values("AUC")
    fig = go.Figure(go.Bar(x=cc["AUC"], y=cc["model"], orientation="h", text=cc["AUC"].map("{:.3f}".format),
                           textposition="outside", cliponaxis=False, hovertemplate="%{x:.3f}<extra></extra>",
                           marker_color=[BLUE if m == "Quantile LSTM" else GREY for m in cc["model"]]))
    fig.add_vline(x=0.5, line=dict(color="#666666", width=1, dash="dot"), annotation_text="0.5 = guessing",
                  annotation_position="top")
    style(fig, 300, None, "AUC: how well flood weeks are separated from quiet weeks")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[0, 1.05])
    show(fig, "auc")
    st.caption("Test period January 2024 to October 2025: 285 district-weeks, 39 of them with at least one incident. "
               "The LSTM-SVR hybrid gives one number, not a range, so it has no pinball loss.")

# ------------------------------------------------------------------ data
with tab_data:
    l, r = st.columns(2)
    with l:
        st.subheader("Incidents follow the monsoon")
        s = load_csv("eda_seasonality.csv")
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig = go.Figure(go.Bar(x=months, y=s["incidents"], marker_color=BLUE, hovertemplate="%{y} incidents<extra></extra>"))
        show(style(fig, 320, "Incidents, 2016–2025"), "season")
    with r:
        st.subheader("Wetter weeks are riskier")
        b = load_csv("eda_rain_bins.csv")
        fig = go.Figure(go.Bar(x=b["rain_bin"], y=100 * b["p_incident"], marker_color=BLUE, customdata=b["weeks"],
                               text=[f"{100 * v:.1f}%" if v < 0.01 else f"{100 * v:.0f}%" for v in b["p_incident"]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y:.1f}% of %{customdata} weeks<extra></extra>"))
        show(style(fig, 320, "Weeks with an incident (%)", "Weekly rainfall (mm)"), "bins")
    st.subheader("Incidents by year")
    y = load_csv("eda_incidents_by_year.csv")
    cols = st.columns(3)
    top = y[DISTRICTS].to_numpy().max()
    for col, d in zip(cols, DISTRICTS):
        fig = go.Figure(go.Bar(x=y["year"], y=y[d], marker_color=BLUE, hovertemplate="%{y} incidents<extra></extra>"))
        fig = style(fig, 240)
        fig.update_yaxes(range=[0, top * 1.08])
        col.markdown(f"**{d}**")
        with col:
            show(fig, f"year-{d}")
    with st.expander("See the weekly dataset"):
        st.dataframe(panel[["district", "week", "incidents", "rain_sum", "rain_max", "t2m", "rh"]], hide_index=True)

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown("""
**How to read the forecast.** P10, P50 and P90 are the low, likely and high estimates. About 93% of district-weeks have
no incident at all, so the likely value is almost always zero. The high value (P90) is the useful one for planning: a week is
flagged when P90 rounds to one or more.

**Two settings.** A uses only the previous 8 weeks. B also uses the rainfall of the week being forecast. In the
test, *observed* rainfall stands in for a perfect rainfall forecast, so the B results are a best case; a real
rainfall forecast would do worse.

**Limits.**
- The model counts incidents, not people, houses or relief items.
- It underestimates extreme weeks. In Jhapa, the week of 23 September 2024 had 29 incidents and the high estimate was about 3.
- The data ends in October 2025. This is a research demo, not an official warning service.

**Data.** Incidents: BIPAD Portal, Government of Nepal. Rainfall, temperature and humidity: NASA POWER.

**Training.** 2016–2022 for training, 2023 for model selection, January 2024 to October 2025 for testing. The forecast averages
5 separately trained networks.
""")
