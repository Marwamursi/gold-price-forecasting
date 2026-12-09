"""Step 6: combine the time-series forecast with the LLM signal, and evaluate everything.

 - ARIMA only
 - ARIMA + LLM        : forecast * (1 + signed_magnitude/100)
 - ARIMA + LLM (conf) : same, but the adjustment is multiplied by the LLM's confidence
Also reports how often the LLM alone guessed the direction right.
"""
import os

import matplotlib
matplotlib.use("Agg")  # save images only, no window (avoids the tkinter/Tcl error)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("outputs", exist_ok=True)

res = pd.read_csv("data/baseline_results.csv", parse_dates=["date"]).set_index("date")
sig = pd.read_csv("data/llm_signals.csv", parse_dates=["date"]).set_index("date")
df = res.join(sig, how="inner")
print(f"Days evaluated: {len(df)} of {len(res)}")

sign = df["direction"].map({"up": 1, "down": -1, "neutral": 0})
signed_pct = sign * df["magnitude_pct"]
df["llm_only"] = df["price"] * (1 + signed_pct / 100)   # the LLM's own price forecast, no time-series model
df["arima_llm"] = df["arima"] * (1 + signed_pct / 100)
df["arima_llm_conf"] = df["arima"] * (1 + signed_pct * df["confidence"] / 100)


def evaluate(actual, pred, today):
    err = actual - pred
    out = {"MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()),
           "MAPE %": (err.abs() / actual).mean() * 100}
    moved = pred != today
    out["Direction acc %"] = (np.sign(pred - today) == np.sign(actual - today))[moved].mean() * 100 if moved.any() else np.nan
    return out


models = {"Naive (tomorrow = today)": "naive", "Time series (ARIMA)": "arima",
          "LLM only": "llm_only",
          "ARIMA + LLM": "arima_llm", "ARIMA + LLM (x confidence)": "arima_llm_conf"}
table = pd.DataFrame({name: evaluate(df["actual_next"], df[col], df["price"]) for name, col in models.items()}).T.round(2)
print("\n", table)
table.to_csv("outputs/final_metrics.csv")

# LLM alone: direction accuracy on the days where it said up or down
real_dir = np.sign(df["actual_next"] - df["price"])
called = sign != 0
llm_acc = (sign[called] == real_dir[called]).mean() * 100 if called.any() else np.nan
up_share = (real_dir > 0).mean() * 100
print(f"\nLLM alone: {called.sum()} up/down calls, direction accuracy = {llm_acc:.1f}%")
print(f"For reference: gold went up on {up_share:.0f}% and down on {100 - up_share:.0f}% of these days")
print(f"A constant guess would score {max(up_share, 100 - up_share):.0f}% (always '{'up' if up_share >= 50 else 'down'}'), "
      "so the LLM must beat that to show real skill")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df.index, df["actual_next"], "k", lw=1.8, label="Actual next-day price")
ax.plot(df.index, df["naive"], color="tab:blue", ls=":", label="Naive")
ax.plot(df.index, df["arima"], color="tab:orange", ls="--", label="ARIMA")
ax.plot(df.index, df["llm_only"], color="tab:green", ls=":", label="LLM only")
ax.plot(df.index, df["arima_llm"], color="tab:red", label="ARIMA + LLM")
ax.set_title("Gold next-day price forecast: baseline vs LLM-adjusted")
ax.set_ylabel("USD / oz")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/final_comparison.png", dpi=150)

df.to_csv("outputs/final_results.csv")
print("\nSaved: outputs/final_metrics.csv, outputs/final_comparison.png, outputs/final_results.csv")
