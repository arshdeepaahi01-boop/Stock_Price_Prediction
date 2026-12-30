import pandas as pd

# Load original dataset
df = pd.read_csv("data/raw/AAPL.csv")

# Remove extra header rows
df = df.iloc[2:].copy()

# Rename Price column to Date
df = df.rename(columns={"Price": "Date"})

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Convert price columns to numeric
columns = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]

for col in columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Reset index
df = df.reset_index(drop=True)

# Check dataset
print("Dataset Shape:", df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nFirst 5 Rows:")
print(df.head().to_string())

# Save cleaned dataset
df.to_csv("data/processed/AAPL_cleaned.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")
