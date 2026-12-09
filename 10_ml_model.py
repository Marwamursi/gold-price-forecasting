"""Step 10: replace the LLM API with machine learning models trained locally (no API key).

Done the honest way (same rule as step 9):
  - TEST       = the same 30 days the LLM was tested on (data/baseline_results.csv).
  - VALIDATION = the VAL_DAYS trading days just before the test period.
  Several versions of each model are compared on VALIDATION only; the best one is chosen there, and its TEST
  result is read once at the end. Everything is walk-forward: refit every day on past data only.

Models
 A. ML price model  - 3+ years of prices. Features: last 5 returns, 10/20-day momentum, distance from the
                      5/10/20/50-day averages, 10/20-day volatility, RSI(14), day of week.
                      Candidates: Ridge, Random Forest, Logistic Regression, Gradient Boosting.
 B. ML news model   - TF-IDF on the headlines + Logistic Regression, trained on past headlines labelled with
                      what gold did the next day. Uses ALL saved headlines in data/news_rss/ (run step 11 to
                      download a year more). Candidates: 6 vs all headlines a day, regularisation C.
 C. ML price + news - average of the two probabilities, weight chosen on validation.
 Each gives P(up) -> direction = up if P > 0.5, confidence = |2P - 1|, move = typical daily move,
 price forecast = today * (1 + signed move * confidence / 100)   (and ARIMA * (...) for "ARIMA + ML news").

Reads : data/gold_prices.csv, data/news_rss/*.json, data/baseline_results.csv, data/llm_signals.csv (optional)
Writes: outputs/ml_results.csv, outputs/ml_metrics.csv, outputs/ml_validation.csv, outputs/ml_config.json,
        outputs/ml_comparison.png
"""
import json
import os
import warnings
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_common import PRICE_CANDIDATES, GoldML

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
VAL_DAYS = 60

prices = pd.read_csv("data/gold_prices.csv", parse_dates=["date"]).set_index("date")["price"].sort_index()
res = pd.read_csv("data/baseline_results.csv", parse_dates=["date"]).set_index("date")
test_dates = res.index
before = prices.index[prices.index < test_dates[0]]
val_dates = before[-VAL_DAYS:]
ml = GoldML(prices)
next_up, typical_move = ml.next_up, ml.typical_move
news = ml.load_news()
print(f"News: {len(news)} headlines from {news['news_date'].min().date()} to {news['news_date'].max().date()} "
      f"({news['date'].nunique()} trading days)")

NEWS_CANDIDATES = {f"{'all' if cap is None else cap} headlines/day, C={c}": (cap, c)
                   for cap in (6, None) for c in (0.3, 1.0, 3.0)}


# ------------------------------------------------------------------ run every candidate walk-forward
days = val_dates.append(test_dates)
P = pd.DataFrame(index=days)
for name in PRICE_CANDIDATES:
    P[f"price: {name}"] = [ml.price_p_up(name, d) for d in days]
    print("  done price:", name)
for name, (cap, c) in NEWS_CANDIDATES.items():
    P[f"news: {name}"] = [ml.news_p_up(cap, c, d) for d in days]
    print("  done news:", name)
actual_up = next_up.reindex(days)


def dir_acc(p, idx):
    p, y = p.reindex(idx), actual_up.reindex(idx)
    ok = p.notna() & (p != 0.5)
    return float(((p[ok] > 0.5) == (y[ok] == 1)).mean() * 100) if ok.any() else np.nan, int(ok.sum())


# choose on VALIDATION only
val_rows = []
for col in P.columns:
    acc, n = dir_acc(P[col], val_dates)
    val_rows.append({"model": col, "val_dir_acc %": acc, "val_days_with_signal": n})
val_table = pd.DataFrame(val_rows).set_index("model")
best_price = val_table.filter(like="price:", axis=0)["val_dir_acc %"].idxmax()
best_news = val_table[val_table["val_days_with_signal"] >= VAL_DAYS // 2].filter(like="news:", axis=0)["val_dir_acc %"].idxmax()

pp, pn = P[best_price], P[best_news].fillna(0.5)
weights = {}
for w in (0.25, 0.5, 0.75):
    P[f"combo w={w}"] = w * pp + (1 - w) * pn
    weights[f"combo w={w}"] = w
    acc, n = dir_acc(P[f"combo w={w}"], val_dates)
    val_table.loc[f"combo: {w:.2f} x price + {1 - w:.2f} x news"] = [acc, n]
best_w = max(weights, key=lambda k: dir_acc(P[k], val_dates)[0])
P["combo"] = P[best_w]

finalists = {"ML price model": best_price, "ML news model": best_news, "ML price + news": "combo"}
best_overall = max(finalists, key=lambda k: dir_acc(P[finalists[k]], val_dates)[0])
val_up = actual_up.reindex(val_dates).mean() * 100
print("\nValidation period:", val_dates[0].date(), "->", val_dates[-1].date(),
      f"| gold went up on {val_up:.0f}% of days (constant guess {max(val_up, 100 - val_up):.0f}%)")
print(val_table.round(1).to_string())
print(f"\nChosen on validation -> price: {best_price} | news: {best_news} | combo: {best_w} | best overall: {best_overall}")
val_table.round(2).to_csv("outputs/ml_validation.csv")
cfg = {"price_model": best_price.split(": ", 1)[1], "news_cap": NEWS_CANDIDATES[best_news.split(": ", 1)[1]][0],
       "news_C": NEWS_CANDIDATES[best_news.split(": ", 1)[1]][1], "combo_price_weight": weights[best_w],
       "best_overall": best_overall, "val_days": VAL_DAYS}
json.dump(cfg, open("outputs/ml_config.json", "w"), indent=1)

# ------------------------------------------------------------------ TEST: read once
df = res.copy()
mag = pd.Series({d: typical_move(d) for d in test_dates})


def to_price(base, p):
    p = p.reindex(test_dates).fillna(0.5)
    return base * (1 + np.sign(p - 0.5) * mag * (2 * p - 1).abs() / 100)


for label, col in finalists.items():
    df[label] = to_price(df["price"], P[col])
df["ARIMA + ML news (x confidence)"] = to_price(df["arima"], P[best_news])
df["ARIMA + ML price + news (x confidence)"] = to_price(df["arima"], P["combo"])
best_p = P[finalists[best_overall]].reindex(test_dates)
df["ml_p_up"] = best_p
df["ml_direction"] = np.where(best_p.isna() | (best_p == 0.5), "neutral", np.where(best_p > 0.5, "up", "down"))
df["ml_confidence"] = (2 * best_p - 1).abs()
df["ml_best"] = best_overall

cols = {"Naive (tomorrow = today)": "naive", "Time series (ARIMA)": "arima"}
if os.path.exists("data/llm_signals.csv"):
    sig = pd.read_csv("data/llm_signals.csv", parse_dates=["date"]).set_index("date")
    s = sig["direction"].map({"up": 1, "down": -1, "neutral": 0}) * sig["magnitude_pct"]
    df["LLM only (API)"] = df["price"] * (1 + s / 100)
    df["ARIMA + LLM (x confidence) (API)"] = df["arima"] * (1 + s * sig["confidence"] / 100)
    cols.update({c: c for c in ["LLM only (API)", "ARIMA + LLM (x confidence) (API)"]})
for c in list(finalists) + ["ARIMA + ML news (x confidence)", "ARIMA + ML price + news (x confidence)"]:
    cols[c] = c


def evaluate(actual, pred, today):
    err = actual - pred
    out = {"MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()), "MAPE %": (err.abs() / actual).mean() * 100}
    moved = (pred - today).abs() > 1e-9
    out["Direction acc %"] = ((np.sign(pred - today) == np.sign(actual - today))[moved].mean() * 100
                              if moved.any() else np.nan)
    return out


metrics = pd.DataFrame({n: evaluate(df["actual_next"], df[c], df["price"]) for n, c in cols.items()}).T.round(2)
print("\nTEST period (read once):\n", metrics.to_string())
metrics.to_csv("outputs/ml_metrics.csv")

real_up = (df["actual_next"] > df["price"]).mean() * 100
acc, n = dir_acc(best_p, test_dates)
k = round(acc * n / 100)
p_luck = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n       # chance of >= k right out of n by coin flip
print(f"\nBest model chosen on validation: {best_overall} -> test direction accuracy {acc:.1f}% ({k}/{n} days)")
print(f"Gold went up on {real_up:.0f}% of the test days -> constant guess {max(real_up, 100 - real_up):.0f}%.")
print(f"Chance of getting {k}/{n} or better by flipping a coin: {p_luck:.0%} (below 5% would be convincing).")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df.index, df["actual_next"], "k", lw=1.8, label="Actual next-day price")
ax.plot(df.index, df["arima"], color="tab:orange", ls="--", label="ARIMA")
ax.plot(df.index, df["ARIMA + ML price + news (x confidence)"], color="tab:blue", label="ARIMA + ML price + news")
ax.plot(df.index, df["ARIMA + ML news (x confidence)"], color="tab:purple", label="ARIMA + ML news")
if "ARIMA + LLM (x confidence) (API)" in df:
    ax.plot(df.index, df["ARIMA + LLM (x confidence) (API)"], color="tab:red", ls=":", label="ARIMA + LLM (API)")
ax.set_title("Gold next-day forecast: local ML models vs the LLM API (test period)")
ax.set_ylabel("USD / oz")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/ml_comparison.png", dpi=150)

df.to_csv("outputs/ml_results.csv")
print("\nSaved: outputs/ml_results.csv, ml_metrics.csv, ml_validation.csv, ml_config.json, ml_comparison.png")
