import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv("data/processed/AAPL_cleaned.csv")
df["Date"] = pd.to_datetime(df["Date"])

Path("outputs/graphs").mkdir(parents=True, exist_ok=True)

# 1. Closing Price
plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df["Close"], color="blue")
plt.title("Apple Stock Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Closing Price (USD)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/graphs/closing_price.png")
plt.close()

# 2. Trading Volume
plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df["Volume"], color="purple")
plt.title("Apple Stock Trading Volume")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.tight_layout()
plt.savefig("outputs/graphs/trading_volume.png")
plt.close()

# 3. Price Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["Close"], bins=40, kde=True, color="green")
plt.title("Closing Price Distribution")
plt.tight_layout()
plt.savefig("outputs/graphs/price_distribution.png")
plt.close()

# 4. Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df.select_dtypes(include="number").corr(),
            annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Stock Features Correlation")
plt.tight_layout()
plt.savefig("outputs/graphs/correlation_heatmap.png")
plt.close()

# 5. Daily Returns
df["Daily_Return"] = df["Close"].pct_change()

plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df["Daily_Return"], color="orange")
plt.title("Apple Stock Daily Returns")
plt.xlabel("Date")
plt.ylabel("Daily Return")
plt.tight_layout()
plt.savefig("outputs/graphs/daily_returns.png")
plt.close()

print("5 EDA graphs generated successfully!")
print(df.describe().round(2))
