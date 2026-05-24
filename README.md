# 📈 StockSage — LSTM Stock Price Prediction Dashboard

> A professional, deployment-ready Streamlit dashboard for LSTM-based stock price forecasting with interactive EDA, buy/sell signals, multi-stock comparison, and future price projection.

---

## 🖥️ Project Overview

**StockSage** combines deep learning (LSTM) with a full-featured financial analysis dashboard. Users can:
- Fetch live stock data for any global ticker via `yfinance`
- Perform exploratory data analysis with interactive Plotly charts
- Train a stacked LSTM model and evaluate it on held-out test data
- Generate N-day future price forecasts
- Compare multiple stocks side-by-side with correlation analysis

---

## 🛠️ Tech Stack

| Layer            | Technology                              |
|------------------|-----------------------------------------|
| UI / Dashboard   | Streamlit 1.32                          |
| Data             | yfinance, Pandas, NumPy                 |
| Visualisation    | Plotly 5.x                              |
| ML / Deep Learn  | TensorFlow 2.15 / Keras, Scikit-learn   |
| Preprocessing    | MinMaxScaler (sklearn)                  |
| Deployment       | Streamlit Cloud / Docker                |

---

## 📁 Project Structure

```
stock_dashboard/
├── app.py                    # Main Streamlit entry point
├── requirements.txt          # Python dependencies
├── README.md
├── .streamlit/
│   └── config.toml           # Dark-mode theme & server config
├── utils/
│   ├── __init__.py
│   └── data_loader.py        # yfinance fetch, feature engineering, data prep
├── models/
│   ├── __init__.py
│   └── lstm_model.py         # LSTM build, train, predict, evaluate, forecast
└── components/
    ├── __init__.py
    └── charts.py             # All Plotly chart generators
```

---

## 🚀 Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/your-username/stocksage.git
cd stocksage
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📊 Dashboard Features

### EDA Tab
- Closing price with Bollinger Bands
- 20/50/100-day Moving Averages
- Volume analysis (color-coded by direction)
- 20-day rolling volatility
- RSI (14) with overbought/oversold zones
- Buy/Sell signals (Golden Cross & Death Cross)
- Raw data table

### Candlestick Tab
- OHLCV candlestick chart with adjustable date window
- Volume subplot

### ML Predictions Tab
- RMSE, MAE, MAPE, Directional Accuracy metrics
- Actual vs Predicted price overlay
- Training/validation loss curve
- Prediction error distribution histogram

### Forecast Tab
- N-day ahead iterative forecast
- Confidence band (±2%)
- Forecast table with per-day change %

### Multi-Stock Tab
- Normalized price comparison chart
- Pearson correlation matrix

---

## 🤖 LSTM Architecture

```
Input → LSTM(64, return_sequences=True) → Dropout(0.2) → BatchNorm
      → LSTM(32, return_sequences=True) → Dropout(0.2) → BatchNorm
      → LSTM(16, return_sequences=False) → Dropout(0.2)
      → Dense(32, relu) → Dense(1)
```

- Optimizer: Adam (lr=0.001)
- Loss: Mean Squared Error
- Callbacks: EarlyStopping, ReduceLROnPlateau
- Default sequence length: 60 days
- Test split: 20%

---

## 📈 Sample Outputs

### KPI Cards
- Current Price, Daily Return, MA20, MA50, MA100, Volatility

### Supported Tickers
- US Stocks: `AAPL`, `TSLA`, `MSFT`, `GOOGL`, `AMZN`
- Indian Stocks: `INFY.NS`, `TCS.NS`, `RELIANCE.NS`
- Indices: `^NSEI`, `^GSPC`, `^DJI`
- Crypto: `BTC-USD`, `ETH-USD`

---

## ⚙️ Sidebar Controls

| Control           | Description                              |
|-------------------|------------------------------------------|
| Stock Ticker      | Any valid Yahoo Finance symbol           |
| Date Range        | Start & end date picker                  |
| Sequence Length   | LSTM lookback window (30–120 days)       |
| LSTM Units        | Hidden layer size (32 / 64 / 128)        |
| Training Epochs   | 10–100 epochs                            |
| Test Split        | 10–40% of data held out for evaluation   |
| Forecast Horizon  | 7–90 day future projection               |

---

## ☁️ Deploy to Streamlit Cloud

1. Push to a public GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo, set `app.py` as the main file
4. Click **Deploy**

> Note: TensorFlow training on Streamlit Cloud free tier may be slow. Consider using a cached/pretrained model for production.

---

## 🔮 Future Improvements

- [ ] Add GRU and Transformer model options for comparison
- [ ] Sentiment analysis integration (news headlines via NewsAPI)
- [ ] Portfolio optimisation with Markowitz Mean-Variance
- [ ] Model persistence (save/load trained weights)
- [ ] Alert system for signal triggers
- [ ] Export predictions to CSV/Excel
- [ ] Backtesting engine for buy/sell strategy P&L

---

## 👤 Author

Built as a full-stack ML + data engineering portfolio project.
Ideal for data science portfolios, resume showcases, and learning LSTM time series forecasting.

---

## 📄 License

MIT License — free to use, modify, and distribute.
