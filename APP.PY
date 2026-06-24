"""
Stock Price Forecaster — VyapaarVichar
Pulls 5 years of historical price data via yfinance for ANY ticker,
plots a line chart, fits an ARIMA model, and forecasts the price
through June 2027.

Run locally:   streamlit run app.py
Deploy:        push to GitHub, deploy on share.streamlit.io
"""

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Stock Price Forecaster",
    page_icon="📈",
    layout="wide",
)

TARGET_DATE = dt.date(2027, 6, 30)  # forecast horizon


# ----------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_history(ticker: str, years: int = 5) -> pd.DataFrame:
    """Download daily OHLCV data for the given ticker over the last N years.
    Returns a DataFrame with a flat 'Close' column, or empty DataFrame if
    the ticker is invalid / no data found."""
    df = yf.download(
        ticker,
        period=f"{years}y",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    if df is None or df.empty:
        return pd.DataFrame()

    # yfinance returns a MultiIndex column set for some calls — flatten it
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Close"]].dropna()
    df.index = pd.to_datetime(df.index)
    return df


def run_arima_forecast(series: pd.Series, target_date: dt.date, order=(5, 1, 0)):
    """Fit ARIMA on the closing-price series and forecast out to target_date.
    Returns (forecast_series, conf_int_dataframe)."""
    last_date = series.index[-1].date()
    if target_date <= last_date:
        raise ValueError("Target date must be after the last available data point.")

    # business days between last observed date and target date
    horizon = len(pd.bdate_range(start=last_date, end=target_date)) - 1
    horizon = max(horizon, 1)

    model = ARIMA(series, order=order)
    fitted = model.fit()

    forecast_result = fitted.get_forecast(steps=horizon)
    forecast_series = forecast_result.predicted_mean
    conf_int = forecast_result.conf_int(alpha=0.05)

    return forecast_series, conf_int


def build_chart(history: pd.DataFrame, forecast: pd.Series, conf_int: pd.DataFrame, ticker: str):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=history.index, y=history["Close"],
        mode="lines", name="Historical Close",
        line=dict(color="#1f4e79", width=1.6),
    ))

    fig.add_trace(go.Scatter(
        x=forecast.index, y=forecast.values,
        mode="lines", name="ARIMA Forecast",
        line=dict(color="#d97706", width=2, dash="dash"),
    ))

    lower_col, upper_col = conf_int.columns[0], conf_int.columns[1]
    fig.add_trace(go.Scatter(
        x=list(forecast.index) + list(forecast.index[::-1]),
        y=list(conf_int[upper_col]) + list(conf_int[lower_col][::-1]),
        fill="toself", fillcolor="rgba(217,119,6,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip", showlegend=True, name="95% Confidence Interval",
    ))

    fig.update_layout(
        title=f"{ticker} — 5Y History & ARIMA Forecast to {TARGET_DATE.strftime('%b %Y')}",
        xaxis_title="Date", yaxis_title="Price",
        template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=60, b=10),
        height=560,
    )
    return fig


# ----------------------------------------------------------------------
# Sidebar — inputs (works for ANY ticker: NSE/BSE add .NS / .BO, US plain)
# ----------------------------------------------------------------------
st.sidebar.header("Settings")
ticker_input = st.sidebar.text_input(
    "Stock ticker",
    value="RELIANCE.NS",
    help="NSE stocks: add .NS (e.g. TCS.NS, INFY.NS). BSE: add .BO. "
         "US stocks: plain symbol (e.g. AAPL, MSFT).",
).strip().upper()

years_history = st.sidebar.slider("Years of history", min_value=2, max_value=10, value=5)

arima_p = st.sidebar.number_input("ARIMA p (AR order)", min_value=0, max_value=10, value=5)
arima_d = st.sidebar.number_input("ARIMA d (difference order)", min_value=0, max_value=2, value=1)
arima_q = st.sidebar.number_input("ARIMA q (MA order)", min_value=0, max_value=10, value=0)

run_btn = st.sidebar.button("Run forecast", type="primary", use_container_width=True)

st.sidebar.caption(
    "ARIMA is a statistical extrapolation of past price behavior — "
    "not investment advice. Markets are influenced by news, fundamentals, "
    "and events an ARIMA model cannot see."
)

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
st.title("📈 Stock Price Forecaster")
st.caption("Historical chart + ARIMA time-series forecast — built for VyapaarVichar")

if not ticker_input:
    st.info("Enter a ticker in the sidebar and click **Run forecast**.")
    st.stop()

if run_btn or "last_ticker" not in st.session_state:
    st.session_state["last_ticker"] = ticker_input

with st.spinner(f"Fetching {years_history}Y history for {ticker_input}…"):
    history = fetch_history(ticker_input, years=years_history)

if history.empty:
    st.error(
        f"No data found for **{ticker_input}**. Check the symbol — "
        "NSE tickers need a `.NS` suffix, BSE tickers need `.BO` "
        "(e.g. `WAAREEENR.NS`, `SEIL.NS`)."
    )
    st.stop()

close_series = history["Close"]

col1, col2, col3 = st.columns(3)
col1.metric("Latest Close", f"{close_series.iloc[-1]:,.2f}",
            f"{close_series.iloc[-1] - close_series.iloc[-2]:,.2f}")
col2.metric("As of", close_series.index[-1].strftime("%d %b %Y"))
col3.metric("Data points", f"{len(close_series):,}")

try:
    with st.spinner("Fitting ARIMA and forecasting…"):
        forecast, conf_int = run_arima_forecast(
            close_series, TARGET_DATE, order=(arima_p, arima_d, arima_q)
        )
except Exception as e:
    st.error(f"ARIMA fitting failed: {e}. Try different p/d/q values in the sidebar.")
    st.stop()

fig = build_chart(history, forecast, conf_int, ticker_input)
st.plotly_chart(fig, use_container_width=True)

target_price = forecast.iloc[-1]
lower_col, upper_col = conf_int.columns[0], conf_int.columns[1]
lower_bound = conf_int[lower_col].iloc[-1]
upper_bound = conf_int[upper_col].iloc[-1]
pct_change = (target_price / close_series.iloc[-1] - 1) * 100

st.subheader(f"Forecast for {TARGET_DATE.strftime('%d %B %Y')}")
fcol1, fcol2, fcol3 = st.columns(3)
fcol1.metric("Forecast price", f"{target_price:,.2f}", f"{pct_change:+.1f}% vs latest")
fcol2.metric("95% CI lower bound", f"{lower_bound:,.2f}")
fcol3.metric("95% CI upper bound", f"{upper_bound:,.2f}")

st.warning(
    "⚠️ This forecast is a statistical projection based solely on historical "
    "price patterns (ARIMA). It does not account for company fundamentals, "
    "news, macro events, or market sentiment, and confidence intervals widen "
    "significantly over a 1-year horizon. For educational/research purposes "
    "only — not investment advice."
)

with st.expander("View forecast data table"):
    out = pd.DataFrame({
        "Forecast": forecast,
        "Lower 95% CI": conf_int[lower_col],
        "Upper 95% CI": conf_int[upper_col],
    })
    st.dataframe(out.style.format("{:,.2f}"), use_container_width=True)
