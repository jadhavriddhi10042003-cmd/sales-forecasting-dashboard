# =============================================================
# 🌈 Interactive Sales Forecasting Dashboard (2017–2024)
# Author: Riddhi Jadhav | Data Science & Analytics Project
# =============================================================

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
from math import sqrt
import warnings
from prophet import Prophet

warnings.filterwarnings("ignore")

# ============================ PAGE SETUP =============================
theme_choice = st.sidebar.radio("🌗 Select Theme", ["Light", "Dark"])
st.set_page_config(page_title="📈 Sales Forecasting Dashboard", page_icon="💼", layout="wide")

st.title("💼 **Sales Forecasting using Time Series (2017–2024)**")
st.markdown("""
This project demonstrates **Sales Forecasting** using **SARIMA, ARIMA, or Prophet** models.  
The dataset spans from **2017 to 2024**, with realistic seasonal variations.
""")

# ============================ STEP 1 — DATA GENERATION =============================
st.header("📘 Step 1: Generate Synthetic Monthly Sales Data")

dates = pd.date_range(start="2017-01-01", end="2024-12-01", freq="MS")
np.random.seed(42)
sales = 200 + 20 * np.sin(np.arange(len(dates)) * 2 * np.pi / 12) + np.random.normal(0, 10, len(dates))
df = pd.DataFrame({"Date": dates, "Sales": sales})
df.set_index("Date", inplace=True)

st.success("✔ Data generated successfully!")
st.dataframe(df.head())

# ============================ STEP 2 — VISUALIZATION =============================
st.header("📊 Step 2: Visualize Sales Trend (2017–2024)")

fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=df.index, y=df["Sales"], mode="lines+markers",
                          line=dict(color="deepskyblue", width=3),
                          marker=dict(size=6, color="orange"),
                          name="Sales"))
fig1.update_layout(title="📈 Monthly Sales Trend (2017–2024)",
                   xaxis_title="Date", yaxis_title="Sales",
                   template="plotly_dark" if theme_choice == "Dark" else "plotly_white", height=400)
st.plotly_chart(fig1, use_container_width=True)

# ============================ STEP 3 — TRAIN TEST SPLIT =============================
st.header("🧠 Step 3: Train-Test Split")

train = df.copy()  # For dynamic forecasting, we use full data as training

col1, col2 = st.columns(2)
col1.metric("Training Period", f"{train.index[0].date()} → {train.index[-1].date()}")
col2.metric("Forecast Start Date", f"{train.index[-1].date() + pd.DateOffset(months=1)}")

# ============================ STEP 4 — MODEL SELECTION =============================
st.header("⚙️ Step 4: Model Selection & Training")

model_choice = st.selectbox("Select Model", ["SARIMA", "ARIMA", "Prophet"])
forecast_months = st.slider("Forecast Horizon (Months)", min_value=1, max_value=36, value=12)

if model_choice == "SARIMA":
    model = SARIMAX(train["Sales"], order=(1,1,1), seasonal_order=(1,1,1,12))
    result = model.fit(disp=False)
    st.success("✔ SARIMA model fitted successfully!")

elif model_choice == "ARIMA":
    model = ARIMA(train["Sales"], order=(1,1,1))
    result = model.fit()
    st.success("✔ ARIMA model fitted successfully!")

elif model_choice == "Prophet":
    prophet_df = train.reset_index().rename(columns={"Date":"ds","Sales":"y"})
    model = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=False)
    model.fit(prophet_df)
    st.success("✔ Prophet model fitted successfully!")

# ============================ STEP 5 — DYNAMIC FORECAST =============================
st.header(f"🎯 Step 5: Forecast Next {forecast_months} Months Sales")

if model_choice in ["SARIMA", "ARIMA"]:
    pred = result.get_forecast(steps=forecast_months)
    forecast = pred.predicted_mean
    conf_int = pred.conf_int()
    future_dates = pd.date_range(start=train.index[-1] + pd.DateOffset(months=1), periods=forecast_months, freq="MS")
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast": forecast.values,
        "Lower": conf_int.iloc[:,0].values,
        "Upper": conf_int.iloc[:,1].values
    }).set_index("Date")
else:  # Prophet
    future = model.make_future_dataframe(periods=forecast_months, freq='MS')
    forecast_prophet = model.predict(future)
    forecast_df = forecast_prophet[['ds','yhat','yhat_lower','yhat_upper']].tail(forecast_months)
    forecast_df = forecast_df.rename(columns={'ds':'Date','yhat':'Forecast','yhat_lower':'Lower','yhat_upper':'Upper'}).set_index("Date")

st.dataframe(forecast_df)

# ============================ STEP 6 — VISUALIZE FORECAST =============================
st.header("📈 Step 6: Forecast Results Visualization")

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=train.index, y=train["Sales"], mode="lines",
                          name="Historical Sales", line=dict(color="lightgreen", width=3)))

fig2.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["Forecast"], mode="lines+markers",
                          name="Forecasted Sales", line=dict(color="deepskyblue", dash="dot", width=3)))

fig2.add_trace(go.Scatter(x=forecast_df.index.tolist() + forecast_df.index[::-1].tolist(),
                          y=forecast_df["Upper"].tolist() + forecast_df["Lower"][::-1].tolist(),
                          fill="toself", fillcolor="rgba(0,191,255,0.2)",
                          line=dict(color="rgba(255,255,255,0)"),
                          name="Confidence Interval"))

fig2.update_layout(title=f"📊 Sales Forecast ({forecast_months} Months Ahead)",
                   xaxis_title="Date", yaxis_title="Sales",
                   template="plotly_dark" if theme_choice=="Dark" else "plotly_white", height=500)
st.plotly_chart(fig2, use_container_width=True)

# ============================ STEP 7 — EXPORT =============================
st.header("📁 Step 7: Export Forecast Results to Excel")

output_file = "sales_forecast_dynamic.xlsx"
forecast_df.to_excel(output_file, index=True)
st.success(f"✔ Forecast results saved successfully as `{output_file}`!")
st.dataframe(forecast_df.head())

st.markdown("---")
st.subheader("✨ Project Completed Successfully!")
st.markdown("Developed by **Riddhi Jadhav** | Guided by Suraj Sir | NEW GEN TECH PVT. LTD.")
