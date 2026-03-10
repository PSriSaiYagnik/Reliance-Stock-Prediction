import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# IMPORTANT: first Streamlit command
st.set_page_config(page_title="Reliance Stock Forecast", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 10% 20%, #172554 0%, #0f172a 35%, #111827 70%, #0b1020 100%);
    }
    .hero {
        background: linear-gradient(120deg, rgba(30, 64, 175, 0.30), rgba(15, 23, 42, 0.70));
        border: 1px solid rgba(147, 197, 253, 0.35);
        border-radius: 16px;
        padding: 1rem 1.2rem 0.9rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.08), rgba(255, 255, 255, 0.02));
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 14px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.8rem;
    }
    .hero-title {
        color: #f8fafc;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #cbd5e1;
        margin-bottom: 0.1rem;
        font-size: 1rem;
    }
    .mini {
        color: #93c5fd;
        font-size: 0.85rem;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(255, 255, 255, 0.12);
    }
    div[data-baseweb="tab-list"] {
        gap: 0.3rem;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 10px;
        padding: 0.2rem;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: rgba(59, 130, 246, 0.22) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Handles both dd-mm-yyyy and yyyy-mm-dd
    parsed = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    if parsed.isna().any():
        fallback = pd.to_datetime(df.loc[parsed.isna(), "Date"], errors="coerce", dayfirst=False)
        parsed.loc[parsed.isna()] = fallback

    df["Date"] = parsed
    df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Adj Close"]).sort_values("Date").reset_index(drop=True)
    return df


def wfo_forecast_non_linear(close_values: list[float], steps: int, n_lags: int = 5) -> list[float]:
    rng = np.random.default_rng(42)
    history_prices = list(close_values)
    history_returns = list(pd.Series(history_prices).pct_change().dropna().values.astype(float))
    preds = []

    for _ in range(steps):
        x_train, y_train = [], []
        for i in range(n_lags, len(history_returns)):
            x_train.append([history_returns[i - lag] for lag in range(1, n_lags + 1)])
            y_train.append(history_returns[i])

        x_train = np.array(x_train, dtype=float)
        y_train = np.array(y_train, dtype=float)

        model = LinearRegression()
        model.fit(x_train, y_train)

        x_next = np.array([[history_returns[-lag] for lag in range(1, n_lags + 1)]], dtype=float)
        base_ret = float(model.predict(x_next)[0])

        residuals = y_train - model.predict(x_train)
        sampled_residual = float(rng.choice(residuals)) if len(residuals) else 0.0
        next_ret = base_ret + 0.35 * sampled_residual

        q1, q99 = np.quantile(y_train, [0.01, 0.99])
        next_ret = float(np.clip(next_ret, q1, q99))

        next_price = float(history_prices[-1] * (1 + next_ret))
        preds.append(next_price)
        history_prices.append(next_price)
        history_returns.append(next_ret)

    return preds


def arima_forecast(close_values: list[float], steps: int) -> list[float]:
    fit = ARIMA(close_values, order=(5, 1, 2)).fit()
    return list(fit.forecast(steps=steps))


def xgb_forecast(close_values: list[float], steps: int, n_lags: int = 5) -> list[float]:
    x_df = pd.DataFrame({"Adj Close": close_values})
    for i in range(1, n_lags + 1):
        x_df[f"lag_{i}"] = x_df["Adj Close"].shift(i)
    x_df = x_df.dropna().reset_index(drop=True)

    features = [f"lag_{i}" for i in range(1, n_lags + 1)]
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(x_df[features], x_df["Adj Close"])

    history = list(close_values[-n_lags:])
    preds = []
    for _ in range(steps):
        x_input = np.array([[history[-i] for i in range(1, n_lags + 1)]], dtype=float)
        p = float(model.predict(x_input)[0])
        preds.append(p)
        history.append(p)
    return preds


# ---------- UI ----------
st.markdown(
    """
    <div class="hero">
        <div class="hero-title">📈 Reliance Industries Stock Forecast</div>
        <div class="subtitle">Simple forecast dashboard focused on future price direction.</div>
        <div class="mini">Best model in your project: Walk Forward Optimization</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Only requested sidebar inputs
st.sidebar.header("Forecast Period")
days = st.sidebar.slider("Days", min_value=0, max_value=365, value=0, step=1)
months = st.sidebar.slider("Months", min_value=0, max_value=12, value=0, step=1)
years = st.sidebar.slider("Years", min_value=0, max_value=1, value=1, step=1)

forecast_steps = int(days + months * 21 + years * 252)
if forecast_steps <= 0:
    forecast_steps = 1

df = load_data("RELIANCE.NS.csv")
close_series = df["Adj Close"].astype(float)
close_values = close_series.tolist()
last_date = df["Date"].iloc[-1]

if len(close_values) < 260:
    st.error("Not enough historical data.")
    st.stop()

with st.spinner("Calculating forecasts..."):
    wfo_vals = wfo_forecast_non_linear(close_values, forecast_steps, n_lags=5)
    arima_vals = arima_forecast(close_values, forecast_steps)
    xgb_vals = xgb_forecast(close_values, forecast_steps, n_lags=5)

future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=forecast_steps)

wfo_series = pd.Series(wfo_vals, index=future_dates)
arima_series = pd.Series(arima_vals, index=future_dates)
xgb_series = pd.Series(xgb_vals, index=future_dates)

current_price = float(close_series.iloc[-1])
next_day_price = float(wfo_series.iloc[0])
end_price = float(wfo_series.iloc[-1])

c1, c2, c3 = st.columns(3)
c1.metric("Current Price", f"₹ {current_price:.2f}")
c2.metric("Next Trading Day Prediction", f"₹ {next_day_price:.2f}")
c3.metric("Estimated End Price", f"₹ {end_price:.2f}", f"{((end_price - current_price) / current_price) * 100:.2f}%")

hist = df.tail(min(500, len(df)))
main_tab, comp_tab = st.tabs(["Main Forecast", "Comparison"])

with main_tab:
    st.markdown("### Main Forecast (Walk Forward)")
    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=hist["Date"],
            y=hist["Adj Close"],
            mode="lines",
            name="Historical Adj Close (last 500 days)",
            line=dict(color="#d1d5db", width=2),
            opacity=0.6,
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=wfo_series.index,
            y=wfo_series.values,
            mode="lines",
            name="WFO Forecast",
            line=dict(color="#3b82f6", width=3),
        )
    )
    fig1.add_vline(x=last_date, line_dash="dash", line_color="#22c55e", opacity=0.9)
    fig1.update_layout(
        title="Reliance Industries - 1 Year Forecast",
        template="plotly_dark",
        height=540,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="Date",
        yaxis_title="Price (INR)",
        legend_title="",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    st.plotly_chart(fig1, use_container_width=True)

with comp_tab:
    st.markdown("### Comparison of Forecast Approaches")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=hist["Date"], y=hist["Adj Close"], mode="lines", name="Historical", line=dict(color="#cbd5e1", width=2)))
    fig2.add_trace(go.Scatter(x=wfo_series.index, y=wfo_series.values, mode="lines", name="Walk Forward", line=dict(color="#3b82f6", width=2.6)))
    fig2.add_trace(go.Scatter(x=arima_series.index, y=arima_series.values, mode="lines", name="ARIMA", line=dict(color="#ef4444", width=2, dash="dash")))
    fig2.add_trace(go.Scatter(x=xgb_series.index, y=xgb_series.values, mode="lines", name="XGBoost", line=dict(color="#a855f7", width=2)))
    fig2.add_vline(x=last_date, line_dash="dash", line_color="#22c55e", opacity=0.9)
    fig2.update_layout(
        title="1-Year Future Forecast Comparison",
        template="plotly_dark",
        height=540,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="Date",
        yaxis_title="Price (INR)",
        legend_title="",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    st.plotly_chart(fig2, use_container_width=True)

with st.expander("Show Walk Forward forecast values"):
    out_df = pd.DataFrame({"Date": wfo_series.index, "Forecast Price": wfo_series.values})
    st.dataframe(out_df, use_container_width=True, hide_index=True)