"""Step 12: change the TARGET. Instead of "will gold go up or down tomorrow" (close to random), try two
targets that are known to be more predictable:

 A. VOLATILITY  - how BIG will tomorrow's move be (|return|, in %), whatever its direction.
                  Used to build the price ranges (80% / 95%) and to say "calm day" vs "big-move day".
 B. WEEKLY DIRECTION - will the price be higher 5 trading days from now?

Same honest rules as step 10:
  - TEST = the same 30 days as the LLM (data/baseline_results.csv), VALIDATION = the 60 trading days before.
  - Every candidate is run walk-forward (refit every day on past data only). The best one is chosen on
    VALIDATION; its TEST result is read once.
  - For the 5-day target a training row is only used once its 5-day outcome was known on that day.
No API key needed. Prices are refreshed from yfinance in memory (to know the 5-day outcome of the last test
days); data/gold_prices.csv is NOT changed.

Writes: outputs/targets_validation.csv, outputs/targets_test.csv, outputs/vol_results.csv,
        outputs/weekly_results.csv, outputs/ml_targets_config.json, outputs/volatility.png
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
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_common import SEED, GoldML

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
VAL_DAYS = 60
H = 5                                   # weekly horizon in trading days
Z80, Z95 = 1.2816, 1.96
ABS_TO_STD = np.sqrt(np.pi / 2)         # for a normal move: std = mean |move| * sqrt(pi/2)


def load_prices():
    p = pd.read_csv("data/gold_prices.csv", parse_dates=["date"]).set_index("date")["price"].sort_index()
    try:
        import yfinance as yf
        raw = yf.download("GC=F", start=str(p.index[-1].date()), progress=False, auto_adjust=True)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        new = raw["Close"].dropna()
        new.index = pd.to_datetime(new.index).tz_localize(None)
        p = new.rename("price").combine_first(p).sort_index()
    except Exception as e:
        print("Could not refresh prices (the last test days may have no 5-day outcome):", repr(e)[:80])
    return p


prices = load_prices()
res = pd.read_csv("data/baseline_results.csv", parse_dates=["date"]).set_index("date")
test_dates = res.index
val_dates = prices.index[prices.index < test_dates[0]][-VAL_DAYS:]
days = val_dates.append(test_dates)
pos = pd.Series(np.arange(len(prices)), index=prices.index)

ml = GoldML(prices)
news = ml.load_news()
ret = ml.ret
news_start = news["date"].min()
n_news = news.groupby("date").size()

# ================================================================== A. VOLATILITY
abs_ret = ret.abs()
ewma_var = (ret ** 2).ewm(alpha=0.06, adjust=False).mean()               # RiskMetrics, lambda = 0.94
vfeat = ml.feat.copy()
for k in range(1, 6):
    vfeat[f"abs_lag{k}"] = abs_ret.shift(k - 1)
vfeat["abs_mean5"] = abs_ret.rolling(5).mean()
vfeat["abs_mean20"] = abs_ret.rolling(20).mean()
vfeat["abs_mean60"] = abs_ret.rolling(60).mean()
vfeat["ewma_vol"] = np.sqrt(ewma_var)
vfeat = vfeat.dropna()
VF = list(vfeat.columns)
vfeat_news = vfeat.join(n_news.rename("n_news")).fillna({"n_news": 0})
VFN = VF + ["n_news"]
y_abs = abs_ret.shift(-1)                                               # tomorrow's |move| in %

VOL_ML = {
    "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=20,
                                                   random_state=SEED, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.03,
                                                           subsample=0.8, loss="absolute_error", random_state=SEED),
}


def vol_ml(make, d, with_news):
    X = vfeat_news if with_news else vfeat
    cols = VFN if with_news else VF
    tr = X[X.index < d].join(y_abs.rename("y")).dropna()
    if with_news:
        tr = tr[tr.index >= news_start]
    return float(make().fit(tr[cols], tr["y"]).predict(X.loc[[d], cols])[0])


V = pd.DataFrame(index=days)
V["Last day's |move| (naive)"] = abs_ret.reindex(days)
V["20-day average |move|"] = abs_ret.rolling(20).mean().reindex(days)
V["EWMA volatility (RiskMetrics)"] = (np.sqrt(ewma_var) / ABS_TO_STD).reindex(days)
for name, make in VOL_ML.items():
    V[f"ML {name} (prices)"] = [vol_ml(make, d, False) for d in days]
    print("  done volatility:", name)
V["ML Random Forest (prices + news count)"] = [vol_ml(VOL_ML["Random Forest"], d, True) for d in days]
actual_abs = y_abs.reindex(days)


def vol_scores(pred, idx):
    a, p = actual_abs.reindex(idx), pred.reindex(idx)
    med = abs_ret[: idx[0]].iloc[-250:].median()                         # calm/big threshold from the past only
    big_ok = ((p > med) == (a > med)).mean() * 100
    return {"MAE (|move| %)": (a - p).abs().mean(), "corr": a.corr(p), "calm/big acc %": big_ok}


rows = []
for c in V.columns:
    rows.append({"target": "volatility", "model": c, **{f"val {k}": v for k, v in vol_scores(V[c], val_dates).items()}})
vol_val = pd.DataFrame(rows).set_index("model")
best_vol = vol_val["val MAE (|move| %)"].idxmin()

# ================================================================== B. WEEKLY DIRECTION
up5 = (prices.shift(-H) > prices).astype(float).where(prices.shift(-H).notna())
ret5 = (prices.shift(-H) / prices - 1) * 100
news["up5"] = news["date"].map(up5)


def known_by(index, d):
    """rows whose 5-day outcome was already known on day d"""
    return pos.reindex(index).values + H <= pos[d]


WEEK_PRICE = {
    "Logistic Regression": ("clf", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))),
    "Gradient Boosting": ("clf", lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                                    subsample=0.8, random_state=SEED)),
    "Ridge": ("reg", lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
    "Random Forest": ("reg", lambda: RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=20,
                                                           random_state=SEED, n_jobs=-1)),
}


def week_price(kind, make, d):
    tr = ml.feat[ml.feat.index < d].join(up5.rename("y_up")).join(ret5.rename("y_ret")).dropna()
    tr = tr[known_by(tr.index, d)]
    x = ml.feat.loc[[d], ml.feats]
    if kind == "clf":
        return float(make().fit(tr[ml.feats], tr["y_up"]).predict_proba(x)[0, 1])
    r_hat = float(make().fit(tr[ml.feats], tr["y_ret"]).predict(x)[0])
    return float(np.clip(0.5 + 0.5 * r_hat / tr["y_ret"].abs().iloc[-250:].mean(), 0, 1))


def week_news(c, d):
    tr = news[(news["date"] < d) & news["up5"].notna()]
    tr = tr[known_by(tr["date"], d)]
    today = news.loc[news["date"] == d, "title"].tolist()
    if not today or tr["up5"].nunique() < 2:
        return np.nan
    clf = ml.news_classifier(c).fit(tr["title"], tr["up5"].astype(int))
    return float(clf.predict_proba(today)[:, 1].mean())


def week_constant(d):
    """always predict the side that was more common in the training data (no hindsight)"""
    past = up5[up5.index < d].dropna()
    past = past[known_by(past.index, d)].iloc[-250:]
    return 0.51 if past.mean() >= 0.5 else 0.49


W = pd.DataFrame(index=days)
W["Constant (training majority)"] = [week_constant(d) for d in days]
for name, (kind, make) in WEEK_PRICE.items():
    W[f"ML price: {name}"] = [week_price(kind, make, d) for d in days]
    print("  done weekly price:", name)
for c in (0.3, 1.0):
    W[f"ML news: C={c}"] = [week_news(c, d) for d in days]
    print("  done weekly news: C =", c)
actual_up5 = up5.reindex(days)


def week_acc(p, idx):
    p, y = p.reindex(idx), actual_up5.reindex(idx)
    ok = p.notna() & y.notna()
    return float(((p[ok] > 0.5) == (y[ok] == 1)).mean() * 100), int(ok.sum())


rows = [{"target": "weekly direction", "model": c, "val dir acc %": week_acc(W[c], val_dates)[0]} for c in W.columns]
week_val = pd.DataFrame(rows).set_index("model")
best_price_w = week_val.filter(like="ML price", axis=0)["val dir acc %"].idxmax()
best_news_w = week_val.filter(like="ML news", axis=0)["val dir acc %"].idxmax()
for w in (0.25, 0.5, 0.75):
    W[f"ML price + news ({w:.2f} x price)"] = w * W[best_price_w] + (1 - w) * W[best_news_w].fillna(0.5)
    week_val.loc[f"ML price + news ({w:.2f} x price)"] = ["weekly direction", week_acc(W[f"ML price + news ({w:.2f} x price)"], val_dates)[0]]
best_week = week_val.drop("Constant (training majority)")["val dir acc %"].idxmax()

# ------------------------------------------------------------------ validation report
val_table = pd.concat([vol_val, week_val])
val_table.round(3).to_csv("outputs/targets_validation.csv")
print("\nVALIDATION", val_dates[0].date(), "->", val_dates[-1].date())
print(vol_val.round(3).to_string())
print(f"-> volatility model chosen: {best_vol}\n")
print(week_val.round(1).to_string())
print(f"-> weekly model chosen: {best_week}")
json.dump({"volatility_model": best_vol, "weekly_model": best_week, "weekly_price_model": best_price_w,
           "weekly_news_model": best_news_w}, open("outputs/ml_targets_config.json", "w"), indent=1)


# ================================================================== TEST (read once)
def binom_p(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


print("\n================ TEST", test_dates[0].date(), "->", test_dates[-1].date())
out = []
# A. volatility: point scores for the chosen model and the simple references
for c in ["Last day's |move| (naive)", "20-day average |move|", "EWMA volatility (RiskMetrics)", best_vol]:
    out.append({"target": "volatility", "model": c + (" [chosen]" if c == best_vol else ""),
                **vol_scores(V[c], test_dates)})
s = vol_scores(V[best_vol], test_dates)
k = round(s["calm/big acc %"] * len(test_dates) / 100)
print(f"Volatility, {best_vol}: calm/big-day right on {k}/{len(test_dates)} days "
      f"(coin-flip chance of this or better: {binom_p(k, len(test_dates)):.0%}), corr with real |move| = {s['corr']:.2f}")

# ranges: ARIMA's own ranges vs ARIMA centre +- ML volatility
from statsmodels.tsa.arima.model import ARIMA
vol = pd.DataFrame(index=test_dates)
vol["price"], vol["actual_next"], vol["arima"] = res["price"], res["actual_next"], res["arima"]
vol["pred_abs_move_pct"] = V[best_vol].reindex(test_dates)
vol["actual_abs_move_pct"] = actual_abs.reindex(test_dates)
a80, a95 = [], []
for d in test_dates:
    fc = ARIMA(prices[:d].values[-500:], order=(1, 1, 1)).fit().get_forecast(1)
    a80.append(fc.conf_int(alpha=0.20)[0])
    a95.append(fc.conf_int(alpha=0.05)[0])
vol["arima_lo80"], vol["arima_hi80"] = np.array(a80).T
vol["arima_lo95"], vol["arima_hi95"] = np.array(a95).T
sd = vol["price"] * vol["pred_abs_move_pct"] * ABS_TO_STD / 100
vol["ml_lo80"], vol["ml_hi80"] = vol["arima"] - Z80 * sd, vol["arima"] + Z80 * sd
vol["ml_lo95"], vol["ml_hi95"] = vol["arima"] - Z95 * sd, vol["arima"] + Z95 * sd
for who in ("arima", "ml"):
    for lvl in ("80", "95"):
        inside = vol["actual_next"].between(vol[f"{who}_lo{lvl}"], vol[f"{who}_hi{lvl}"])
        width = (vol[f"{who}_hi{lvl}"] - vol[f"{who}_lo{lvl}"]).mean()
        out.append({"target": f"{lvl}% range", "model": "ARIMA ranges" if who == "arima" else f"ARIMA centre +- {best_vol}",
                    "held the real price %": inside.mean() * 100, "avg width USD": width})
vol.to_csv("outputs/vol_results.csv")

# B. weekly direction
wk = pd.DataFrame({"price": prices.reindex(test_dates), "price_in_5_days": prices.shift(-H).reindex(test_dates),
                   "p_up": W[best_week].reindex(test_dates), "actual_up": actual_up5.reindex(test_dates)})
wk.to_csv("outputs/weekly_results.csv")
for c in ["Constant (training majority)", best_week]:
    acc, n = week_acc(W[c], test_dates)
    out.append({"target": "weekly direction", "model": c + (" [chosen]" if c == best_week else ""),
                "dir acc %": acc, "days": n})
acc, n = week_acc(W[best_week], test_dates)
k = round(acc * n / 100)
print(f"Weekly direction, {best_week}: right on {k}/{n} days ({acc:.1f}%). The 5-day windows overlap, so these are "
      f"only ~{max(1, n // H)} independent weeks: treat it as anecdotal.")

test_table = pd.DataFrame(out).set_index("model")
print("\n", test_table.round(2).to_string())
test_table.round(3).to_csv("outputs/targets_test.csv")

# ------------------------------------------------------------------ chart
fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
ax[0].bar(vol.index, vol["actual_abs_move_pct"], color="#d1d5db", label="Real |move| next day (%)")
ax[0].plot(vol.index, vol["pred_abs_move_pct"], "tab:blue", lw=2, label=f"Predicted: {best_vol}")
ax[0].set_ylabel("% move")
ax[0].legend()
ax[0].set_title("Volatility: how big tomorrow's move will be (test period)")
ax[1].fill_between(vol.index, vol["ml_lo95"], vol["ml_hi95"], color="tab:blue", alpha=.15, label="95% range (ML volatility)")
ax[1].fill_between(vol.index, vol["ml_lo80"], vol["ml_hi80"], color="tab:blue", alpha=.25, label="80% range (ML volatility)")
ax[1].plot(vol.index, vol["arima_lo95"], color="tab:orange", ls=":", lw=1, label="ARIMA 95% range")
ax[1].plot(vol.index, vol["arima_hi95"], color="tab:orange", ls=":", lw=1)
ax[1].plot(vol.index, vol["actual_next"], "k.-", label="Real next-day price")
ax[1].set_ylabel("USD / oz")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("outputs/volatility.png", dpi=150)
print("\nSaved: outputs/targets_validation.csv, targets_test.csv, vol_results.csv, weekly_results.csv, "
      "ml_targets_config.json, volatility.png")
