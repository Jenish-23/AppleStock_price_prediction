import streamlit as st
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Apple Forecast Dashboard", layout="wide")

st.title("📈 Apple Stock Forecast Dashboard")

# Load data
url = "https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv"
df = pd.read_csv(url)

df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

ts = df['AAPL.Close'].ffill()

# Model (BEST MODEL)
model = ExponentialSmoothing(ts, seasonal='add', seasonal_periods=5)
model_fit = model.fit()

forecast = model_fit.forecast(5)

# Future dates
future_dates = pd.date_range(start=ts.index[-1], periods=6, freq='B')[1:]
forecast.index = future_dates

# 📊 Actual Data
st.subheader("📊 Actual Data")

actual_df = ts.tail(100).reset_index()
actual_df.columns = ["Date", "Price"]

st.line_chart(actual_df.set_index("Date"))

# 🔮 Forecast
st.subheader("🔮 Forecast (Next 5 Days)")

forecast_df = forecast.reset_index()
forecast_df.columns = ["Date", "Forecast"]

combined_df = pd.concat([
    actual_df.tail(20).set_index("Date"),
    forecast_df.set_index("Date")
])

st.line_chart(combined_df)

# ✅ Model Info
st.success("✅ Best Model: Holt-Winters")