"""Shared pieces of the local ML models, used by 10_ml_model.py (evaluation) and 08_forecast_future.py (forecast)."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
NEWS_CACHE = "data/news_rss"

PRICE_CANDIDATES = {
    "Ridge": ("reg", lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
    "Random Forest": ("reg", lambda: RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=20,
                                                           random_state=SEED, n_jobs=-1)),
    "Logistic Regression": ("clf", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))),
    "Gradient Boosting": ("clf", lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                                    subsample=0.8, random_state=SEED)),
}


def rsi(p, n=14):
    d = p.diff()
    up, down = d.clip(lower=0).rolling(n).mean(), (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / down.replace(0, np.nan))


class GoldML:
    """Builds price features and news labels for a price series; gives P(next day up) for any day d,
    trained only on information from before d."""

    def __init__(self, prices):
        self.prices = prices.sort_index()
        p = self.prices
        self.ret = p.pct_change() * 100
        self.next_up = (p.shift(-1) > p).astype(float).where(p.shift(-1).notna())
        f = pd.DataFrame(index=p.index)
        for k in range(1, 6):
            f[f"ret_lag{k}"] = self.ret.shift(k - 1)        # ret_lag1 = today's return (known at today's close)
        f["mom10"] = p.pct_change(10) * 100
        f["mom20"] = p.pct_change(20) * 100
        for w in (5, 10, 20, 50):
            f[f"dist_ma{w}"] = (p / p.rolling(w).mean() - 1) * 100
        f["vol10"] = self.ret.rolling(10).std()
        f["vol20"] = self.ret.rolling(20).std()
        f["rsi14"] = rsi(p)
        f["dow"] = p.index.dayofweek
        self.feat = f.dropna()
        self.feats = list(f.columns)
        self.news = None

    def typical_move(self, d):
        return float(self.ret[:d].abs().iloc[-250:].mean())

    # ---------------- price model
    def price_p_up(self, name, d):
        kind, make = PRICE_CANDIDATES[name]
        tr = (self.feat[self.feat.index < d].join(self.ret.shift(-1).rename("y_ret"))
              .join(self.next_up.rename("y_up")).dropna())
        x = self.feat.loc[[d], self.feats]
        if kind == "clf":
            return float(make().fit(tr[self.feats], tr["y_up"]).predict_proba(x)[0, 1])
        r_hat = float(make().fit(tr[self.feats], tr["y_ret"]).predict(x)[0])
        # predicted return -> probability-like score, scaled by the typical daily move
        return float(np.clip(0.5 + 0.5 * r_hat / self.typical_move(d), 0.0, 1.0))

    # ---------------- news model
    def load_news(self, cache=NEWS_CACHE):
        rows = []
        for f in sorted(os.listdir(cache)):
            if not f.endswith(".json"):
                continue
            seen = set()
            for it in json.load(open(f"{cache}/{f}", encoding="utf-8")):
                t = it["title"].strip()
                if t.lower() in seen:
                    continue
                seen.add(t.lower())
                rows.append({"news_date": pd.Timestamp(f[:-5]), "title": t, "rank": len(seen)})
        n = pd.DataFrame(rows)
        # a headline belongs to the first trading day on/after its date (weekend news -> Monday), as in step 4
        pos = self.prices.index.searchsorted(n["news_date"])
        n = n[pos < len(self.prices)].copy()
        n["date"] = self.prices.index[pos[pos < len(self.prices)]]
        n["up"] = n["date"].map(self.next_up)
        self.news = n
        return n

    @staticmethod
    def news_classifier(c):
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"),
            LogisticRegression(C=c, class_weight="balanced", max_iter=1000))

    def news_train_set(self, cap, d):
        pool = self.news if cap is None else self.news[self.news["rank"] <= cap]
        return pool[(pool["date"] < d) & pool["up"].notna()], pool

    def news_p_up(self, cap, c, d):
        tr, pool = self.news_train_set(cap, d)
        today = pool.loc[pool["date"] == d, "title"].tolist()
        if not today or tr["up"].nunique() < 2:
            return np.nan                                       # no news -> no signal
        clf = self.news_classifier(c).fit(tr["title"], tr["up"].astype(int))
        return float(clf.predict_proba(today)[:, 1].mean())
