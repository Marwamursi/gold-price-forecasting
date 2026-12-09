"""Step 13: a LONGER check of the weekly-direction model from step 12, before trusting it.

Step 12 chose "ML price + news (0.50 x price)" on validation and it scored 66.7% on the 30 test days, but those
30 days are only ~6 independent weeks. Here the SAME model, with NOTHING changed, is run walk-forward over the
period BEFORE the validation days (about Nov 2025 -> Jul 2026), which no step has looked at yet.

 - price part: Gradient Boosting on price features, refit every day on rows whose 5-day outcome was known.
 - news part : TF-IDF + Logistic Regression (C from the config), refit every REFIT_NEWS days to keep it fast
               (between refits the last fitted model is reused, so it still only knows the past).
 - P(up in 5 days) = weight x price + (1 - weight) x news.
Reported two ways: every day (overlapping windows) and one day per week (independent windows, the honest one),
against two simple references: the training majority, and momentum (last 5 days' direction continues).

Writes: outputs/weekly_backtest.csv, outputs/weekly_backtest_metrics.csv, outputs/weekly_backtest.png
"""
import json
import os
import re
import warnings
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from ml_common import SEED, GoldML

warnings.filterwarnings("ignore")
H = 5
VAL_DAYS = 60
REFIT_NEWS = 5
MIN_TRAIN_NEWS_DAYS = 40              # start once the news model has ~2 months of labelled headlines

cfg = json.load(open("outputs/ml_targets_config.json"))
W_PRICE = float(re.search(r"\(([\d.]+) x price\)", cfg["weekly_model"]).group(1))
NEWS_C = float(cfg["weekly_news_model"].split("C=")[1])
assert cfg["weekly_price_model"] == "ML price: Gradient Boosting", "this script runs the Gradient Boosting price part"
print(f"Model under test: {cfg['weekly_model']}  (price part: Gradient Boosting, news C={NEWS_C}, weight {W_PRICE})")

prices = pd.read_csv("data/gold_prices.csv", parse_dates=["date"]).set_index("date")["price"].sort_index()
test_start = pd.read_csv("data/baseline_results.csv", parse_dates=["date"])["date"].min()
val_start = prices.index[prices.index < test_start][-VAL_DAYS]
pos = pd.Series(np.arange(len(prices)), index=prices.index)

ml = GoldML(prices)
news = ml.load_news()
up5 = (prices.shift(-H) > prices).astype(float).where(prices.shift(-H).notna())
news["up5"] = news["date"].map(up5)
news_days = news["date"].drop_duplicates().sort_values()
start = news_days.iloc[MIN_TRAIN_NEWS_DAYS + H]
days = prices.index[(prices.index >= start) & (prices.index < val_start)]
print(f"Backtest period: {days[0].date()} -> {days[-1].date()} ({len(days)} trading days, "
      f"~{len(days) // H} independent weeks) | validation starts {val_start.date()}, never touched here")


def known(index, d):
    return pos.reindex(index).values + H <= pos[d]


rows, clf_news = [], None
for i, d in enumerate(days):
    # price part, refit every day
    tr = ml.feat[ml.feat.index < d].join(up5.rename("y")).dropna()
    tr = tr[known(tr.index, d)]
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                                    random_state=SEED).fit(tr[ml.feats], tr["y"])
    p_price = float(gb.predict_proba(ml.feat.loc[[d], ml.feats])[0, 1])
    # news part, refit every REFIT_NEWS days
    if clf_news is None or i % REFIT_NEWS == 0:
        trn = news[(news["date"] < d) & news["up5"].notna()]
        trn = trn[known(trn["date"], d)]
        clf_news = ml.news_classifier(NEWS_C).fit(trn["title"], trn["up5"].astype(int))
    today = news.loc[news["date"] == d, "title"].tolist()
    p_news = float(clf_news.predict_proba(today)[:, 1].mean()) if today else np.nan
    p = W_PRICE * p_price + (1 - W_PRICE) * (0.5 if np.isnan(p_news) else p_news)
    past = up5[up5.index < d].dropna()
    past = past[known(past.index, d)].iloc[-250:]
    rows.append({"date": d, "p_price": p_price, "p_news": p_news, "p_up": p,
                 "majority_up": past.mean() >= 0.5,
                 "momentum_up": prices[d] > prices.iloc[pos[d] - H],
                 "actual_up": up5[d]})
    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(days)} days", flush=True)

bt = pd.DataFrame(rows).set_index("date").dropna(subset=["actual_up"])
bt.to_csv("outputs/weekly_backtest.csv")


def binom_p(k, n):
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


preds = {"ML price + news (chosen)": bt["p_up"] > 0.5, "ML price part only": bt["p_price"] > 0.5,
         "ML news part only": bt["p_news"].fillna(0.5) > 0.5,
         "Training majority": bt["majority_up"], "Momentum (last 5 days continue)": bt["momentum_up"]}
weekly_idx = bt.index[::H]                                   # one day per week -> windows do not overlap
out = []
for name, pr in preds.items():
    right = pr == (bt["actual_up"] == 1)
    rw = right.loc[weekly_idx]
    out.append({"model": name, "acc all days %": right.mean() * 100, "days": len(right),
                "acc independent weeks %": rw.mean() * 100, "weeks": len(rw), "weeks right": int(rw.sum()),
                "coin-flip chance of this or better": binom_p(int(rw.sum()), len(rw))})
m = pd.DataFrame(out).set_index("model")
m.round(3).to_csv("outputs/weekly_backtest_metrics.csv")
print(f"\nGold was higher 5 days later on {bt['actual_up'].mean() * 100:.0f}% of these days")
print(m.round(3).to_string())

# rolling accuracy chart
fig, ax = plt.subplots(figsize=(12, 4.5))
for name, color in [("ML price + news (chosen)", "tab:blue"), ("Momentum (last 5 days continue)", "tab:gray"),
                    ("Training majority", "tab:orange")]:
    right = (preds[name] == (bt["actual_up"] == 1)).astype(float)
    ax.plot(right.rolling(40).mean() * 100, color=color, label=name)
ax.axhline(50, color="k", lw=.8, ls=":")
ax.set_ylabel("% right, rolling 40 days")
ax.set_title("Weekly direction: long walk-forward backtest (before validation and test)")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/weekly_backtest.png", dpi=150)
print("\nSaved: outputs/weekly_backtest.csv, weekly_backtest_metrics.csv, weekly_backtest.png")
