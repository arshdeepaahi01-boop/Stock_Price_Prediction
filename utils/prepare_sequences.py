import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

# Load cleaned data
df = pd.read_csv("data/processed/AAPL_cleaned.csv")

# Select closing price
data = df[["Close"]].values

# Chronological train-test split
split = int(len(data) * 0.80)
train = data[:split]
test = data[split:]

# Scale data using training data only
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train)
test_scaled = scaler.transform(test)

# Create 60-day sequences
def create_sequences(data, window=60):
    X, y = [], []

    for i in range(window, len(data)):
        X.append(data[i-window:i])
        y.append(data[i])

    return np.array(X), np.array(y)

X_train, y_train = create_sequences(train_scaled)

# Include previous 60 days as context for test predictions
test_context = np.vstack((train_scaled[-60:], test_scaled))
X_test, y_test = create_sequences(test_context)

# Save arrays and scaler
np.save("data/processed/X_train.npy", X_train)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/X_test.npy", X_test)
np.save("data/processed/y_test.npy", y_test)

joblib.dump(scaler, "models/scaler.pkl")

print("Data Preparation Successful!")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)
