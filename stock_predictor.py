import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import yfinance as yf 


import torch
import torch.nn as nn 
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(device)

ticker = input("Enter a ticker symbol: ")
ticker = ticker.upper()

print(ticker)
df = yf.download(ticker, '2020-01-01')
print(df)


scaler = StandardScaler()

df['Close'] = scaler.fit_transform(df['Close'])


seq_length = 30 

data =[]

for i  in range(len(df) - seq_length + 1):
    data.append(df.Close[i:i+seq_length])

data =np.array(data)

print(data)

train_size = int(0.8 * len(data))

X_train = torch.from_numpy(data[:train_size, :-1, :]).float().to(device)
y_train = torch.from_numpy(data[:train_size, -1, :]).float().to(device)
X_test = torch.from_numpy(data[train_size:, :-1, : ]).float().to(device)
y_test = torch.from_numpy(data[train_size:, -1, : ]).float().to(device)

class PredictionModel(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(PredictionModel, self).__init__() 

        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        self.lstm =nn.LSTM(input_dim, hidden_dim, num_layers, batch_first = True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device)

        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


model = PredictionModel(input_dim=1, hidden_dim=32, num_layers=2, output_dim=1).to(device)


# Training the data

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
EPOCHS = 200

for epoch in range(EPOCHS):
    loss = criterion(model(X_train), y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 25 == 0:
        print(f"Epoch {epoch}: loss {loss.item():.4f}")




# 4. Testing data
model.eval()
with torch.no_grad():
    test_pred = model(X_test)


def to_dollars(t):
    return scaler.inverse_transform(t.cpu().numpy())


actual = to_dollars(y_test)
predicted = to_dollars(test_pred)
yesterday = to_dollars(X_test[:, -1])

print(f"Model RMSE: ${root_mean_squared_error(actual, predicted):.2f}")
print(f"Yesterday's price RMSE: ${root_mean_squared_error(actual, yesterday):.2f}")


# 5. Plotting data

dates = df.index[seq_length - 1 + train_size:]
plt.plot(dates, actual, label="Actual")
plt.plot(dates, predicted, label="Predicted")
plt.title(f"{ticker} test predictions")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()

# Tomorrow's close
last_days = torch.from_numpy(df['Close'].values[-(seq_length - 1):]).float()
last_days = last_days.unsqueeze(0).to(device)   # shape: (1, 29, 1)

model.eval()
with torch.no_grad():
    next_pred = to_dollars(model(last_days))

last_close = to_dollars(last_days[:, -1])
print(f"Last close: ${last_close[0, 0]:.2f}")
print(f"Predicted next close: ${next_pred[0, 0]:.2f}")

