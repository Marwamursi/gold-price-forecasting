"""Steps 3 + 4: prepare the dataset, split train/test, and build the baselines.

Task: predict the NEXT trading day's gold closing price.
 - Each trading day D gets the headlines published after the previous trading day's close up to D
   (so weekend news goes to Monday). These are known at the end of day D, so no look-ahead.
 - Test set = the last TEST_DAYS trading days (rolling one-step-ahead forecast).
 - Baseline 1: naive            -> tomorrow = today
 - Baseline 2: ARIMA(1,1,1)     -> refit every day using only the past (statsmodels)
Outputs: data/dataset.csv, data/baseline_results.csv, outputs/baselines.png
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")  # save images only, no window (avoids the tkinter/Tcl error)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

TEST_DAYS = 30
MAX_HEADLINES = 10
HISTORY_DAYS = 500

# ---------------------------------------------------------------- Step 3: prepare
prices = pd.read_csv("data/gold_prices.csv", parse_dates=["date"]).set_index("date")["price"].sort_index()
news = pd.read_csv("data/gold_news.csv", parse_dates=["date"])
news_start = news["date"].min()

rows, prev = [], None
for d in prices.index:
    if d >= news_start and prev is not None:
        mask = (news["date"] > prev) & (news["date"] <= d)
        heads = news.loc[mask, "title"].drop_duplicates().head(MAX_HEADLINES).tolist()
        rows.append({"date": d, "price": prices[d], "n_headlines": len(heads), "headlines": " || ".join(heads)})
    prev = d
data = pd.DataFrame(rows).set_index("date")
data["next_price"] = data["price"].shift(-1)
data.to_csv("data/dataset.csv")

labeled = data.dropna(subset=["next_price"])        # days where tomorrow's price is known
test = labeled.iloc[-TEST_DAYS:]
print(f"Days with news: {len(data)} | days with a known next price: {len(labeled)}")
print(f"Test period: {test.index[0].date()} -> {test.index[-1].date()} ({len(test)} days)")
print(f"Days with no headlines at all: {(data['n_headlines'] == 0).sum()}")


# ---------------------------------------------------------------- Step 4: baselines
def arima_next(history):
    history = history[-HISTORY_DAYS:]
    try:
        from statsmodels.tsa.arima.model import ARIMA
        fit = ARIMA(history.values, order=(1, 1, 1)).fit()
        return float(fit.forecast(1)[0]), "ARIMA(1,1,1)"
    except ImportError:
        drift = history.diff().dropna()[-30:].mean()
        return float(history.iloc[-1] + drift), "drift (statsmodels missing)"


res, model_name = [], ""
for d, r in test.iterrows():
    hist = prices[:d]
    pred, model_name = arima_next(hist)
    res.append({"date": d, "price": r["price"], "actual_next": r["next_price"],
                "naive": r["price"], "arima": pred})
res = pd.DataFrame(res).set_index("date")
res.to_csv("data/baseline_results.csv")
print("Time-series model used:", model_name)


def evaluate(actual, pred, today):
    err = actual - pred
    out = {"MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()),
           "MAPE %": (err.abs() / actual).mean() * 100}
    moved = pred != today
    out["Direction acc %"] = (np.sign(pred - today) == np.sign(actual - today))[moved].mean() * 100 if moved.any() else np.nan
    return out


table = pd.DataFrame({
    "Naive (tomorrow = today)": evaluate(res["actual_next"], res["naive"], res["price"]),
    "Time series model": evaluate(res["actual_next"], res["arima"], res["price"]),
}).T.round(2)
print("\n", table)
print("\nNote: the naive model has no direction (it predicts 'no change'), so its Direction acc is empty.")
table.to_csv("outputs/baseline_metrics.csv")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(res.index, res["actual_next"], "k", lw=1.8, label="Actual next-day price")
ax.plot(res.index, res["naive"], "tab:blue", ls="--", label="Naive")
ax.plot(res.index, res["arima"], "tab:orange", label=model_name)
ax.set_title("Gold next-day price: baselines on the test period")
ax.set_ylabel("USD / oz")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/baselines.png", dpi=150)
print("\nSaved: data/dataset.csv, data/baseline_results.csv, outputs/baselines.png")
