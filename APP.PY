import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from datetime import datetime

st.set_page_config(page_title="ARIMA Stock Forecast", layout="wide")

st.title("📈 Stock Price Forecast using ARIMA")

ticker = st.text_input("Enter Stock Ticker", "AAPL")

if st.button("Generate Forecast"):

    try:
        # Download 5 years of data
        data = yf.download(
            ticker,
            period="5y",
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            st.error("No data found.")
            st.stop()

        close_prices = data["Close"]

        st.subheader("Historical Price Data")

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(close_prices.index, close_prices.values)
        ax.set_title(f"{ticker} Closing Price (Last 5 Years)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        st.pyplot(fig)

        # ARIMA Model
        model = ARIMA(close_prices, order=(5,1,0))
        model_fit = model.fit()

        # Forecast till June 2027
        target_date = pd.Timestamp("2027-06-30")

        last_date = close_prices.index[-1]

        days_to_forecast = (
            target_date - pd.Timestamp(last_date)
        ).days

        if days_to_forecast <= 0:
            st.error("Target date is before available data.")
            st.stop()

        forecast = model_fit.forecast(steps=days_to_forecast)

        predicted_price = float(forecast.iloc[-1])

        st.subheader("Forecast Result")

        st.metric(
            label="Predicted Price on June 2027",
            value=f"${predicted_price:,.2f}"
        )

        # Forecast Visualization
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=days_to_forecast,
            freq="D"
        )

        forecast_series = pd.Series(
            forecast.values,
            index=future_dates
        )

        fig2, ax2 = plt.subplots(figsize=(12, 6))

        ax2.plot(
            close_prices.tail(500),
            label="Historical Price"
        )

        ax2.plot(
            forecast_series,
            label="Forecast"
        )

        ax2.axvline(
            target_date,
            linestyle="--"
        )

        ax2.set_title(
            f"{ticker} Forecast until June 2027"
        )

        ax2.legend()

        st.pyplot(fig2)

    except Exception as e:
        st.error(str(e))
