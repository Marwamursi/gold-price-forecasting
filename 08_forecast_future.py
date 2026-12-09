"""Step 8: forecast the NEXT trading days, with uncertainty ranges, and read the latest news with a LOCAL ML model.

What it does
 1. Loads the saved prices (and tries to refresh them from yfinance).
 2. ARIMA(1,1,1) forecast for the next HORIZON trading days with 80% and 95% ranges.
 3. Backtest: checks how often those ranges really contained the next-day price over the last 30 test days.
 4. Reads the latest gold headlines (Google News RSS).
 5. Local ML signal, no LLM / no API key: the price model, news model and weighting that 10_ml_model.py
    chose on its validation period (outputs/ml_config.json), retrained on ALL data up to today -> P(up).
 6. Day 1 forecast = ARIMA * (1 + signed move * confidence). Days 2+ are ARIMA only, because the news signal
    was only evaluated one day ahead.
Output: data/future_forecast.json, outputs/future_forecast.csv  (then run 07_build_dashboard.py)
"""
import json
import os
import urllib.parse
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from ml_common import GoldML

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

HORIZON = 5
HISTORY_DAYS = 500
BACKTEST_DAYS = 30


# ------------------------------------------------------------------ 1. prices
def get_prices():
    p = pd.read_csv("data/gold_prices.csv", parse_dates=["date"]).set_index("date")["price"].sort_index()
    try:
        import yfinance as yf
        raw = yf.download("GC=F", start=str(p.index[-1].date()), progress=False, auto_adjust=True)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        new = raw["Close"].dropna()
        new.index = pd.to_datetime(new.index).tz_localize(None)
        if len(new):
            p = new.rename("price").combine_first(p).sort_index()
            print("Prices refreshed from yfinance")
    except Exception as e:
        print("Using the saved prices (could not refresh):", repr(e)[:80])
    return p


# ------------------------------------------------------------------ 2. forecast with ranges
def forecast(y, h):
    y = y[-HISTORY_DAYS:]
    try:
        from statsmodels.tsa.arima.model import ARIMA
        fc = ARIMA(y.values, order=(1, 1, 1)).fit().get_forecast(h)
        return (np.asarray(fc.predicted_mean), np.asarray(fc.conf_int(alpha=0.20)),
                np.asarray(fc.conf_int(alpha=0.05)), "ARIMA(1,1,1)")
    except ImportError:
        d = y.diff().dropna()[-120:]
        steps = np.arange(1, h + 1)
        mean = y.iloc[-1] + d.mean() * steps
        s = d.std() * np.sqrt(steps)
        return (mean, np.c_[mean - 1.2816 * s, mean + 1.2816 * s],
                np.c_[mean - 1.96 * s, mean + 1.96 * s], "drift (statsmodels missing)")


prices = get_prices()
last_date, last_price = prices.index[-1], float(prices.iloc[-1])
mean, ci80, ci95, model_name = forecast(prices, HORIZON)
dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=HORIZON)
print(f"Last close {last_date.date()}: {last_price:.1f} | model: {model_name}")

# ------------------------------------------------------------------ 3. backtest of the ranges
coverage = None
if os.path.exists("data/baseline_results.csv"):
    bt = pd.read_csv("data/baseline_results.csv", parse_dates=["date"]).tail(BACKTEST_DAYS)
    in80 = in95 = 0
    for _, r in bt.iterrows():
        m1, a80, a95, _ = forecast(prices[:r["date"]], 1)
        in80 += a80[0][0] <= r["actual_next"] <= a80[0][1]
        in95 += a95[0][0] <= r["actual_next"] <= a95[0][1]
    coverage = {"n": int(len(bt)), "c80": 100 * in80 / len(bt), "c95": 100 * in95 / len(bt)}
    print(f"Backtest ({len(bt)} days): 80% range held the truth {coverage['c80']:.0f}% of days, "
          f"95% range {coverage['c95']:.0f}%")


# ------------------------------------------------------------------ 4. latest headlines
def latest_headlines():
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": "gold price when:2d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        seen, out = set(), []
        for it in ET.fromstring(r.content).iter("item"):
            t = (it.findtext("title") or "").strip()
            src = it.findtext("source") or ""
            if src and t.endswith(" - " + src):
                t = t[: -(len(src) + 3)].strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
            if len(out) >= 10:
                break
        if out:
            return out, "Google News RSS, last 2 days"
    except Exception as e:
        print("Could not fetch live headlines:", repr(e)[:80])
    ds = pd.read_csv("data/dataset.csv")
    heads = [h for h in str(ds["headlines"].iloc[-1]).split(" || ") if h and h != "nan"]
    return heads[:10], "saved headlines of the last day in the dataset"


heads, source = latest_headlines()

# ------------------------------------------------------------------ 5. ML signal (local, no API)
def ml_signal(heads):
    if not os.path.exists("outputs/ml_config.json"):
        print("Run 10_ml_model.py first (it chooses the ML model); using the time-series forecast alone.")
        return None
    cfg = json.load(open("outputs/ml_config.json"))
    ml = GoldML(prices)
    ml.load_news()
    after = last_date + pd.Timedelta(days=1)                   # train on every labelled headline up to today
    tr, _ = ml.news_train_set(cfg["news_cap"], after)
    clf = ml.news_classifier(cfg["news_C"]).fit(tr["title"], tr["up"].astype(int))
    probs = clf.predict_proba(heads)[:, 1]
    p_news = float(probs.mean())
    p_price = ml.price_p_up(cfg["price_model"], last_date)
    w = cfg["combo_price_weight"]
    p = {"ML price model": p_price, "ML news model": p_news,
         "ML price + news": w * p_price + (1 - w) * p_news}[cfg["best_overall"]]
    hi, lo = int(probs.argmax()), int(probs.argmin())
    reason = (f"Price model ({cfg['price_model']}) P(up)={p_price:.2f}, news model P(up)={p_news:.2f}. "
              f"Most bullish headline ({probs[hi]:.2f}): {heads[hi]} | most bearish ({probs[lo]:.2f}): {heads[lo]}")
    return {"direction": "up" if p > 0.5 else "down", "magnitude_pct": ml.typical_move(last_date),
            "confidence": abs(2 * p - 1), "p_up": p, "p_price": p_price, "p_news": p_news,
            "reason": reason[:500], "model": cfg["best_overall"], "n_train": len(tr)}


signal = None
if heads:
    sig = ml_signal(heads)
    if sig:
        signal = {**sig, "n_headlines": len(heads), "source": source}
        print(f"ML signal ({sig['model']}): {sig['direction']} P(up)={sig['p_up']:.2f} conf={sig['confidence']:.2f} "
              f"move={sig['magnitude_pct']:.2f}% | price P={sig['p_price']:.2f}, news P={sig['p_news']:.2f} "
              f"(news trained on {sig['n_train']} headlines)")

# ------------------------------------------------------------------ 6. combine and save
final = mean.copy()
if signal:
    sgn = {"up": 1, "down": -1, "neutral": 0}[signal["direction"]]
    final[0] = mean[0] * (1 + sgn * signal["magnitude_pct"] * signal["confidence"] / 100)

rows = [{"date": d.strftime("%Y-%m-%d"), "arima": round(float(mean[i]), 2), "final": round(float(final[i]), 2),
         "lo80": round(float(ci80[i][0]), 2), "hi80": round(float(ci80[i][1]), 2),
         "lo95": round(float(ci95[i][0]), 2), "hi95": round(float(ci95[i][1]), 2)} for i, d in enumerate(dates)]
history = [{"date": d.strftime("%Y-%m-%d"), "price": round(float(v), 2)} for d, v in prices[-25:].items()]
out = {"last_date": last_date.strftime("%Y-%m-%d"), "last_price": round(last_price, 2), "model": model_name,
       "rows": rows, "history": history, "signal": signal, "coverage": coverage}
json.dump(out, open("data/future_forecast.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame(rows).to_csv("outputs/future_forecast.csv", index=False)

print("\nForecast (USD/oz):")
print(pd.DataFrame(rows).to_string(index=False))
print("\nSaved data/future_forecast.json and outputs/future_forecast.csv. Now run: python 07_build_dashboard.py")
print("Reminder: day-to-day gold moves are close to random. Trust the ranges more than the single number.")
