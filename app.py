"""
app.py — Main Streamlit Dashboard Entry Point
Stock Price Prediction Dashboard using LSTM & Time Series Forecasting
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, timedelta

# ─── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="StockSage — LSTM Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600&family=Space+Grotesk:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #0d1117;
    color: #e6edf3;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
}
section[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* Header */
.dash-header {
    background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 24px 32px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
}
.dash-header h1 { font-family: 'IBM Plex Mono', monospace; font-size: 2rem; margin: 0; color: #58a6ff; }
.dash-header p  { color: #8b949e; margin: 4px 0 0 0; font-size: 0.9rem; }

/* KPI cards */
.kpi-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 18px 20px;
    text-align: center;
}
.kpi-label { font-size: 0.72rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px; font-family: 'IBM Plex Mono', monospace; }
.kpi-value { font-size: 1.6rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; }
.kpi-sub   { font-size: 0.78rem; color: #8b949e; margin-top: 4px; }

/* Section headers */
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.12em;
    color: #58a6ff;
    text-transform: uppercase;
    border-bottom: 1px solid #21262d;
    padding-bottom: 8px;
    margin: 24px 0 16px 0;
}

/* Metric cards for ML */
.metric-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-left: 3px solid #58a6ff;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.metric-card .name  { font-size: 0.75rem; color: #8b949e; font-family: 'IBM Plex Mono', monospace; }
.metric-card .value { font-size: 1.4rem; font-weight: 600; font-family: 'IBM Plex Mono', monospace; color: #e6edf3; }

/* Tab overrides */
.stTabs [data-baseweb="tab-list"]  { background: #161b22; border-radius: 8px; gap: 4px; }
.stTabs [data-baseweb="tab"]       { color: #8b949e; font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; }
.stTabs [aria-selected="true"]     { color: #58a6ff !important; background: #21262d !important; border-radius: 6px; }

/* Buttons */
.stButton > button {
    background: #21262d; color: #e6edf3; border: 1px solid #30363d;
    border-radius: 8px; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem; padding: 8px 20px;
}
.stButton > button:hover { background: #30363d; border-color: #58a6ff; }

/* Inputs */
.stTextInput input, .stSelectbox select {
    background: #21262d !important; color: #e6edf3 !important;
    border: 1px solid #30363d !important; border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }

/* Status tag */
.tag-green { background: rgba(63,185,80,0.15); color: #3fb950; border: 1px solid #3fb950; border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; font-family: 'IBM Plex Mono', monospace; }
.tag-red   { background: rgba(248,81,73,0.15);  color: #f85149; border: 1px solid #f85149; border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; font-family: 'IBM Plex Mono', monospace; }
.tag-blue  { background: rgba(88,166,255,0.15); color: #58a6ff; border: 1px solid #58a6ff; border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; font-family: 'IBM Plex Mono', monospace; }

/* Info box */
.info-box {
    background: rgba(88,166,255,0.07);
    border: 1px solid rgba(88,166,255,0.25);
    border-radius: 8px;
    padding: 12px 16px;
    color: #8b949e;
    font-size: 0.82rem;
    font-family: 'IBM Plex Mono', monospace;
}
</style>
""", unsafe_allow_html=True)


# ─── Imports (lazy TF to keep startup fast) ───────────────────────────────────
from utils.data_loader import fetch_stock_data, get_stock_info, train_test_split_ts
from models.lstm_model  import build_lstm_model, train_model, predict, evaluate_model, forecast_future
from components.charts  import (
    plot_closing_price, plot_moving_averages, plot_volume,
    plot_candlestick, plot_volatility, plot_rsi,
    plot_prediction, plot_future_forecast,
    plot_buy_sell_signals, plot_multi_stock_comparison,
    plot_training_loss, plot_error_distribution,
)

# ─── Session state defaults ───────────────────────────────────────────────────
for key in ('df', 'model', 'history', 'actual', 'predicted', 'split_idx',
            'scaler', 'metrics', 'future_prices', 'ticker', 'stock_info'):
    if key not in st.session_state:
        st.session_state[key] = None


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">⚙ Configuration</div>', unsafe_allow_html=True)

    ticker_input = st.text_input("Stock Ticker", value="AAPL",
                                  placeholder="e.g. AAPL, TSLA, INFY.NS").upper().strip()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=date.today() - timedelta(days=365*3))
    with col2:
        end_date   = st.date_input("End Date",   value=date.today())

    st.markdown('<div class="section-header">🤖 Model Settings</div>', unsafe_allow_html=True)

    seq_length  = st.slider("Sequence Length (days)", 30, 120, 60, 5)
    lstm_units  = st.select_slider("LSTM Units", options=[32, 64, 128], value=64)
    epochs      = st.slider("Training Epochs", 10, 100, 30, 5)
    test_ratio  = st.slider("Test Split (%)", 10, 40, 20, 5) / 100
    forecast_days = st.slider("Forecast Horizon (days)", 7, 90, 30, 7)

    st.markdown('<div class="section-header">🔎 Multi-Stock Compare</div>', unsafe_allow_html=True)
    compare_tickers = st.text_input("Tickers (comma-separated)", placeholder="AAPL, MSFT, GOOGL")

    st.markdown("---")
    fetch_btn = st.button("📥 Fetch Data", use_container_width=True)
    train_btn = st.button("🚀 Train & Predict", use_container_width=True)

    st.markdown("""
    <div class="info-box">
    💡 <b>Tip:</b> Fetch data first, then train the LSTM model. Indian stocks: append <code>.NS</code> (e.g. INFY.NS)
    </div>
    """, unsafe_allow_html=True)


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dash-header">
  <div>
    <h1>📈 StockSage</h1>
    <p>LSTM-Powered Stock Price Prediction & Time Series Forecasting Dashboard</p>
  </div>
</div>
""", unsafe_allow_html=True)


# ─── Data Fetching ────────────────────────────────────────────────────────────
if fetch_btn:
    with st.spinner(f"Fetching data for **{ticker_input}**…"):
        try:
            df   = fetch_stock_data(ticker_input, str(start_date), str(end_date))
            info = get_stock_info(ticker_input)
            st.session_state.df         = df
            st.session_state.ticker     = ticker_input
            st.session_state.stock_info = info
            # Reset model state on new fetch
            for k in ('model', 'history', 'actual', 'predicted', 'split_idx',
                       'scaler', 'metrics', 'future_prices'):
                st.session_state[k] = None
            st.success(f"✅ Loaded {len(df):,} trading days for **{info.get('name', ticker_input)}**")
        except Exception as e:
            st.error(f"❌ {e}")


# ─── Model Training ───────────────────────────────────────────────────────────
if train_btn:
    if st.session_state.df is None:
        st.warning("⚠️ Fetch stock data first.")
    else:
        df = st.session_state.df
        if len(df) < seq_length * 2 + 10:
            st.error(f"❌ Not enough data ({len(df)} rows). Reduce sequence length or extend date range.")
        else:
            progress = st.progress(0, text="Preparing sequences…")
            try:
                X_train, y_train, X_test, y_test, scaler, split_idx = \
                    train_test_split_ts(df, test_ratio, seq_length)
                progress.progress(20, text="Building LSTM model…")

                model = build_lstm_model(seq_length, lstm_units)
                progress.progress(35, text=f"Training for {epochs} epochs…")

                history = train_model(model, X_train, y_train, epochs=epochs)
                progress.progress(75, text="Generating predictions…")

                actual_scaled = y_test
                actual    = scaler.inverse_transform(actual_scaled.reshape(-1, 1)).flatten()
                predicted = predict(model, X_test, scaler)
                metrics   = evaluate_model(actual, predicted)

                progress.progress(90, text="Forecasting future prices…")
                last_seq      = scaler.transform(df['Close'].values[-seq_length:].reshape(-1, 1)).flatten()
                future_prices = forecast_future(model, last_seq, scaler, n_days=forecast_days)

                progress.progress(100, text="Done!")

                st.session_state.update(dict(
                    model=model, history=history, actual=actual,
                    predicted=predicted, split_idx=split_idx, scaler=scaler,
                    metrics=metrics, future_prices=future_prices,
                ))
                st.success("✅ Model trained successfully!")
            except Exception as e:
                st.error(f"❌ Training failed: {e}")
                import traceback; st.code(traceback.format_exc())
            finally:
                progress.empty()


# ─── Main dashboard (only if data loaded) ─────────────────────────────────────
df     = st.session_state.df
ticker = st.session_state.ticker or ticker_input

if df is not None:
    info = st.session_state.stock_info or {}

    # ── KPI Row ────────────────────────────────────────────────────────────────
    latest  = df.iloc[-1]
    prev    = df.iloc[-2]
    d_ret   = ((latest['Close'] - prev['Close']) / prev['Close']) * 100
    vol_val = df['Volatility'].dropna().iloc[-1] if not df['Volatility'].dropna().empty else 0
    currency = info.get('currency', 'USD')

    ret_color  = "#3fb950" if d_ret >= 0 else "#f85149"
    ret_arrow  = "▲" if d_ret >= 0 else "▼"
    ma20_val   = df['MA20'].dropna().iloc[-1]  if not df['MA20'].dropna().empty  else 0
    ma50_val   = df['MA50'].dropna().iloc[-1]  if not df['MA50'].dropna().empty  else 0
    ma100_val  = df['MA100'].dropna().iloc[-1] if not df['MA100'].dropna().empty else 0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpi_data = [
        (c1, "Current Price",   f"{currency} {latest['Close']:,.2f}", f"Vol: {latest['Volume']:,.0f}"),
        (c2, "Daily Return",    f"<span style='color:{ret_color}'>{ret_arrow} {abs(d_ret):.2f}%</span>", f"vs previous close"),
        (c3, "20-Day MA",       f"{ma20_val:,.2f}", "Short-term trend"),
        (c4, "50-Day MA",       f"{ma50_val:,.2f}", "Medium-term trend"),
        (c5, "100-Day MA",      f"{ma100_val:,.2f}", "Long-term trend"),
        (c6, "Volatility (20d)",f"{vol_val:.2f}%", "Annualised std dev"),
    ]
    for col, label, value, sub in kpi_data:
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # ── Tabs ───────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 EDA",
        "🕯 Candlestick",
        "🤖 ML Predictions",
        "🔮 Forecast",
        "🔁 Multi-Stock",
    ])

    # ── Tab 1 : EDA ────────────────────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)

        st.plotly_chart(plot_closing_price(df, ticker),    use_container_width=True)
        st.plotly_chart(plot_moving_averages(df, ticker),  use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plot_volume(df, ticker),     use_container_width=True)
        with col_b:
            st.plotly_chart(plot_volatility(df, ticker), use_container_width=True)

        st.plotly_chart(plot_rsi(df, ticker),            use_container_width=True)
        st.plotly_chart(plot_buy_sell_signals(df, ticker), use_container_width=True)

        st.markdown('<div class="section-header">Raw Data</div>', unsafe_allow_html=True)
        display_cols = ['Date','Open','High','Low','Close','Volume','MA20','MA50','MA100','Daily_Return','RSI']
        st.dataframe(df[display_cols].tail(100).sort_values('Date', ascending=False),
                     use_container_width=True, height=300)

    # ── Tab 2 : Candlestick ────────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">Candlestick Chart</div>', unsafe_allow_html=True)
        days = st.select_slider("Show last N days", options=[30, 60, 90, 180, 365, len(df)],
                                 value=90, key="cs_days")
        st.plotly_chart(plot_candlestick(df.tail(days), ticker), use_container_width=True)

    # ── Tab 3 : ML ─────────────────────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-header">LSTM Model Results</div>', unsafe_allow_html=True)

        if st.session_state.model is None:
            st.markdown("""
            <div class="info-box">
            🤖 Train the LSTM model using the sidebar controls → click <b>Train &amp; Predict</b>.
            </div>""", unsafe_allow_html=True)
        else:
            actual    = st.session_state.actual
            predicted = st.session_state.predicted
            split_idx = st.session_state.split_idx
            metrics   = st.session_state.metrics
            history   = st.session_state.history

            # Metrics row
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            m_items = list(metrics.items())
            for col, (name, val) in zip([col_m1, col_m2, col_m3, col_m4], m_items):
                unit = "%" if "%" in name or "Accuracy" in name else ""
                col.markdown(f"""
                <div class="metric-card">
                  <div class="name">{name}</div>
                  <div class="value">{val}{unit}</div>
                </div>""", unsafe_allow_html=True)

            st.plotly_chart(plot_prediction(df, actual, predicted, split_idx, ticker),
                             use_container_width=True)

            col_l, col_e = st.columns(2)
            with col_l:
                st.plotly_chart(plot_training_loss(history),              use_container_width=True)
            with col_e:
                st.plotly_chart(plot_error_distribution(actual, predicted), use_container_width=True)

    # ── Tab 4 : Forecast ───────────────────────────────────────────────────────
    with tab4:
        st.markdown('<div class="section-header">Future Price Forecast</div>', unsafe_allow_html=True)

        if st.session_state.future_prices is None:
            st.markdown("""
            <div class="info-box">
            🔮 Train the model first — the future forecast will appear here after training.
            </div>""", unsafe_allow_html=True)
        else:
            fp = st.session_state.future_prices
            st.plotly_chart(plot_future_forecast(df, fp, ticker), use_container_width=True)

            fdf = pd.DataFrame({
                'Day':            range(1, len(fp)+1),
                'Forecast Price': np.round(fp, 2),
                'Change':         np.round(np.diff(fp, prepend=df['Close'].iloc[-1]), 2),
                'Change %':       np.round(np.diff(fp, prepend=df['Close'].iloc[-1]) / df['Close'].iloc[-1] * 100, 2),
            })
            col_f1, col_f2 = st.columns([2, 1])
            with col_f1:
                st.dataframe(fdf, use_container_width=True, height=300)
            with col_f2:
                st.markdown(f"""
                <div class="kpi-card" style="margin-bottom:12px">
                  <div class="kpi-label">Forecast Start</div>
                  <div class="kpi-value" style="font-size:1.1rem">{currency} {df['Close'].iloc[-1]:,.2f}</div>
                </div>
                <div class="kpi-card" style="margin-bottom:12px">
                  <div class="kpi-label">Forecast End ({len(fp)}d)</div>
                  <div class="kpi-value" style="font-size:1.1rem">{currency} {fp[-1]:,.2f}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Expected Change</div>
                  <div class="kpi-value" style="font-size:1.1rem; color:{'#3fb950' if fp[-1]>=df['Close'].iloc[-1] else '#f85149'}">
                    {'▲' if fp[-1]>=df['Close'].iloc[-1] else '▼'} {abs((fp[-1]-df['Close'].iloc[-1])/df['Close'].iloc[-1]*100):.2f}%
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Tab 5 : Multi-Stock ────────────────────────────────────────────────────
    with tab5:
        st.markdown('<div class="section-header">Multi-Stock Comparison</div>', unsafe_allow_html=True)

        if compare_tickers.strip():
            tickers_list = [t.strip().upper() for t in compare_tickers.split(',') if t.strip()]
            # Always include current ticker
            if ticker not in tickers_list:
                tickers_list.insert(0, ticker)

            data_dict = {}
            with st.spinner("Fetching comparison data…"):
                for t in tickers_list[:6]:  # cap at 6
                    try:
                        data_dict[t] = fetch_stock_data(t, str(start_date), str(end_date))
                    except Exception:
                        st.warning(f"Could not fetch {t}")
                        data_dict[t] = None

            if any(v is not None for v in data_dict.values()):
                st.plotly_chart(plot_multi_stock_comparison(data_dict), use_container_width=True)

                # Correlation table
                valid = {k: v for k, v in data_dict.items() if v is not None}
                if len(valid) > 1:
                    closes = pd.DataFrame({k: v.set_index('Date')['Close'] for k, v in valid.items()})
                    st.markdown('<div class="section-header">Correlation Matrix</div>', unsafe_allow_html=True)
                    st.dataframe(closes.corr().round(3), use_container_width=True)
        else:
            st.markdown("""
            <div class="info-box">
            📊 Enter comma-separated tickers in the sidebar to compare stocks side-by-side.<br>
            Example: <code>AAPL, MSFT, GOOGL, TSLA</code>
            </div>""", unsafe_allow_html=True)

else:
    # Landing state — no data loaded yet
    st.markdown("""
    <div style="text-align:center; padding: 60px 40px;">
        <div style="font-size: 4rem; margin-bottom: 16px;">📈</div>
        <h2 style="font-family: 'IBM Plex Mono', monospace; color: #58a6ff; margin-bottom: 8px;">
            Welcome to StockSage
        </h2>
        <p style="color: #8b949e; font-size: 1rem; max-width: 500px; margin: 0 auto 32px;">
            Enter a stock ticker in the sidebar and click <strong>Fetch Data</strong> to begin.
            Then train the LSTM model to generate predictions and forecasts.
        </p>
        <div style="display: flex; justify-content: center; gap: 24px; flex-wrap: wrap;">
    """, unsafe_allow_html=True)

    features = [
        ("🔍", "Data Collection",    "Live data via yfinance API"),
        ("📊", "EDA & Technicals",   "Bollinger, RSI, Moving Avgs"),
        ("🤖", "LSTM Forecasting",   "Deep learning time series model"),
        ("🔮", "Future Forecast",    "N-day price projections"),
        ("🕯", "Candlestick Charts", "OHLCV professional charts"),
        ("🔁", "Multi-Stock",        "Compare & correlate tickers"),
    ]
    cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(features):
        cols[i % 3].markdown(f"""
        <div class="kpi-card" style="text-align:left; margin-bottom:12px">
            <div style="font-size:1.5rem; margin-bottom:8px">{icon}</div>
            <div style="font-weight:600; color:#e6edf3; margin-bottom:4px">{title}</div>
            <div style="font-size:0.8rem; color:#8b949e">{desc}</div>
        </div>""", unsafe_allow_html=True)
