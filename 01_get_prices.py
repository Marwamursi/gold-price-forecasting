"""Step 1: download daily gold prices and save them to data/gold_prices.csv"""
import os
import pandas as pd
import yfinance as yf
 
os.makedirs("data", exist_ok=True)
 
# GC=F = gold futures (USD per troy ounce). Change the dates if you want.
raw = yf.download("GC=F", start="2023-01-01", end=None, auto_adjust=True, progress=False)
 
# newer yfinance versions return multi-level columns; flatten them
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)
 
df = raw[["Close"]].rename(columns={"Close": "price"})
df.index.name = "date"
df = df.dropna()
df.to_csv("data/gold_prices.csv")
 
print("Saved data/gold_prices.csv")
print("Rows:", len(df))
print("From", df.index.min().date(), "to", df.index.max().date())
print(df.tail())
 
