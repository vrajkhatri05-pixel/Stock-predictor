import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import yfinance as yf
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler

SEQ_LENGTH = 30
EPOCHS = 200
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PredictionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, 2, batch_first=True)
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


@st.cache_data(ttl=3600, show_spinner=False)
def run(ticker):
    df = yf.download(ticker, start="2020-01-01")
    if len(df) < 100:
        return None
    prices = df["Close"].values

    # The model learns daily percentage changes, not prices
    returns = prices[1:] / prices[:-1] - 1

    # Fit the scaler on training data only
    train_size = int(0.8 * (len(returns) - SEQ_LENGTH + 1))
    scaler = StandardScaler().fit(returns[:train_size + SEQ_LENGTH - 1])
    scaled = scaler.transform(returns)

    data = np.array([scaled[i:i + SEQ_LENGTH]
                     for i in range(len(scaled) - SEQ_LENGTH + 1)])
    data = torch.from_numpy(data).float().to(device)
    X_train, y_train = data[:train_size, :-1], data[:train_size, -1]
    X_test, y_test = data[train_size:, :-1], data[train_size:, -1]

    model = PredictionModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    for _ in range(EPOCHS):
        loss = criterion(model(X_train), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def to_returns(t):
        return scaler.inverse_transform(t.cpu().numpy())

    last_days = torch.from_numpy(scaled[-(SEQ_LENGTH - 1):]).float()
    model.eval()
    with torch.no_grad():
        test_pred = to_returns(model(X_test))
        next_return = to_returns(model(last_days.unsqueeze(0).to(device)))

    # Turn predicted changes back into prices
    first_test_day = train_size + SEQ_LENGTH
    previous = prices[first_test_day - 1:-1]
    actual = prices[first_test_day:]
    predicted = previous * (1 + test_pred)
    next_pred = prices[-1, 0] * (1 + next_return[0, 0])

    chart = pd.DataFrame(
        {"Actual": actual[:, 0], "Predicted": predicted[:, 0]},
        index=df.index[first_test_day:],
    )
    return {
        "chart": chart,
        "model_rmse": root_mean_squared_error(actual, predicted),
        "baseline_rmse": root_mean_squared_error(actual, previous),
        "last_close": float(prices[-1, 0]),
        "last_date": df.index[-1].date(),
        "next_pred": float(next_pred),
    }


st.title("Stock Predictor")
st.caption("A learning project. Not financial advice.")

ticker = st.text_input("Ticker symbol", placeholder="Enter any ticker, e.g. TSLA").strip().upper()

if st.button("Predict") and ticker:
    with st.spinner("Downloading data and training..."):
        result = run(ticker)

    if result is None:
        st.error(f"Not enough data found for {ticker}.")
    else:
        left, right = st.columns(2)
        left.metric(f"Last price ({result['last_date']})", f"${result['last_close']:.2f}")
        right.metric("Predicted next close", f"${result['next_pred']:.2f}")

        st.line_chart(result["chart"])

        left, right = st.columns(2)
        left.metric("Model RMSE", f"${result['model_rmse']:.2f}")
        right.metric("Yesterday's price RMSE", f"${result['baseline_rmse']:.2f}")
