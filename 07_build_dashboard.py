"""Step 7: build ui/data.js from your results, so ui/index.html can show them.

Reads : outputs/final_results.csv, outputs/final_metrics.csv, data/dataset.csv
        outputs/ml_results.csv, outputs/ml_metrics.csv  (optional, from 10_ml_model.py)
Writes: ui/data.js     (then just double-click ui/index.html)
"""
import json
import os

import numpy as np
import pandas as pd

os.makedirs("ui", exist_ok=True)

res = pd.read_csv("outputs/final_results.csv", parse_dates=["date"])
metrics = pd.read_csv("outputs/final_metrics.csv", index_col=0)
data = pd.read_csv("data/dataset.csv", parse_dates=["date"]).set_index("date")

# local ML models (from 10_ml_model.py), shown next to the LLM if they exist
ML_COLS = {"ml_price": "ML price model", "ml_news": "ML news model", "ml_combo": "ML price + news",
           "arima_ml_news": "ARIMA + ML news (x confidence)", "arima_ml_combo": "ARIMA + ML price + news (x confidence)"}
HAS_ML = os.path.exists("outputs/ml_results.csv") and os.path.exists("outputs/ml_metrics.csv")
if HAS_ML:
    ml = pd.read_csv("outputs/ml_results.csv", parse_dates=["date"])
    keep = ["date", "ml_p_up", "ml_direction", "ml_confidence", "ml_best"] + list(ML_COLS.values())
    ml = ml[keep].rename(columns={v: k for k, v in ML_COLS.items()})
    res = res.merge(ml, on="date", how="left")
    ml_metrics = pd.read_csv("outputs/ml_metrics.csv", index_col=0)
    metrics = pd.concat([metrics, ml_metrics.loc[[n for n in ML_COLS.values() if n in ml_metrics.index]]])
    print("Including the local ML models (from 10_ml_model.py)")
else:
    for k in ["ml_p_up", "ml_direction", "ml_confidence", *ML_COLS]:
        res[k] = np.nan


def num(x, nd=4):
    return None if pd.isna(x) else round(float(x), nd)


rows = []
for _, r in res.iterrows():
    heads = [h for h in str(data.loc[r["date"], "headlines"]).split(" || ") if h and h != "nan"]
    rows.append({
        "date": r["date"].strftime("%Y-%m-%d"),
        "price": num(r["price"]), "actual_next": num(r["actual_next"]),
        "naive": num(r["naive"]), "arima": num(r["arima"]),
        "llm_only": num(r["llm_only"]), "arima_llm": num(r["arima_llm"]), "arima_llm_conf": num(r["arima_llm_conf"]),
        "direction": str(r["direction"]), "magnitude_pct": num(r["magnitude_pct"]),
        "confidence": num(r["confidence"]), "reason": str(r["reason"]) if pd.notna(r["reason"]) else "",
        "model": str(r["model"]), "headlines": heads,
        **{k: num(r[k]) for k in ML_COLS},
        "ml_p_up": num(r["ml_p_up"]), "ml_confidence": num(r["ml_confidence"]),
        "ml_direction": str(r["ml_direction"]) if pd.notna(r["ml_direction"]) else None,
    })

real_dir = np.sign(res["actual_next"] - res["price"])
llm_dir = res["direction"].map({"up": 1, "down": -1, "neutral": 0})
called = llm_dir != 0
up_share = float((real_dir > 0).mean() * 100)
summary = {
    "n": int(len(res)),
    "n_calls": int(called.sum()),
    "llm_acc": float((llm_dir[called] == real_dir[called]).mean() * 100) if called.any() else None,
    "constant_guess": max(up_share, 100 - up_share),
    "constant_dir": "up" if up_share >= 50 else "down",
    "has_ml": HAS_ML,
}
if HAS_ML:
    ml_dir = res["ml_direction"].map({"up": 1, "down": -1, "neutral": 0}).fillna(0)
    ml_called = ml_dir != 0
    summary["ml_n_calls"] = int(ml_called.sum())
    summary["ml_acc"] = float((ml_dir[ml_called] == real_dir[ml_called]).mean() * 100) if ml_called.any() else None
    summary["ml_best"] = str(res["ml_best"].dropna().iloc[0]) if res["ml_best"].notna().any() else "ML"
met = {name: {c: num(v, 2) for c, v in row.items()} for name, row in metrics.iterrows()}

future = None
if os.path.exists("data/future_forecast.json"):       # created by 08_forecast_future.py
    future = json.load(open("data/future_forecast.json", encoding="utf-8"))
    print("Including the forecast for the coming days (from", future["last_date"] + ")")

with open("ui/data.js", "w", encoding="utf-8") as f:
    f.write("window.GOLD = " + json.dumps({"rows": rows, "metrics": met, "summary": summary, "future": future},
                                          ensure_ascii=False) + ";\n")
print("Saved ui/data.js |", len(rows), "days | LLM accuracy", round(summary["llm_acc"], 1), "%")
print("Now open ui/index.html in your browser (double-click).")
