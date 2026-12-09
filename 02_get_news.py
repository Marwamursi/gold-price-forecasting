"""Step 2 (v2): download gold-related news headlines from GDELT (free, no API key).

Uses 5-day windows (about 18 requests for 90 days) and waits longer after HTTP 429 (rate limit).
Saves data/gold_news.csv with columns: date,title,domain  (max MAX_PER_DAY headlines per day)
RESUMABLE: windows that are already done are skipped when you run it again.
"""
import json
import os
import time
from datetime import datetime, timedelta

import pandas as pd
import requests

N_DAYS = 90
WINDOW = 5                # days per request
MAX_PER_DAY = 6
QUERY = '"gold price" sourcelang:english'
OUT = "data/gold_news.csv"
PARTS = "data/news_parts"  # one json file per finished window
URL = "https://api.gdeltproject.org/api/v2/doc/doc"
PAUSE = 15                # seconds between successful requests

os.makedirs(PARTS, exist_ok=True)


def fetch_window(start_day, end_day):
    params = {"query": QUERY, "mode": "artlist", "maxrecords": 250, "format": "json",
              "startdatetime": start_day.strftime("%Y%m%d") + "000000",
              "enddatetime": end_day.strftime("%Y%m%d") + "235959", "sort": "datedesc"}
    waits = [30, 60, 90, 120, 180]
    for attempt, w in enumerate(waits, 1):
        try:
            r = requests.get(URL, params=params, timeout=60,
                             headers={"User-Agent": "Mozilla/5.0 (course project)"})
            if r.status_code == 200 and r.text.strip().startswith("{"):
                return r.json().get("articles", [])
            if r.status_code == 200 and not r.text.strip():
                return []
            print(f"   attempt {attempt}: status {r.status_code}; waiting {w}s")
        except Exception as e:
            print(f"   attempt {attempt}: {repr(e)[:90]}; waiting {w}s")
        time.sleep(w)
    return None


today = datetime.utcnow().date()
first = today - timedelta(days=N_DAYS)
windows = []
d = first
while d < today:
    windows.append((d, min(d + timedelta(days=WINDOW - 1), today - timedelta(days=1))))
    d += timedelta(days=WINDOW)

for i, (s, e) in enumerate(windows, 1):
    part = f"{PARTS}/{s}_{e}.json"
    if os.path.exists(part):
        continue
    arts = fetch_window(s, e)
    if arts is None:
        print(f"[{i}/{len(windows)}] {s} -> {e}: FAILED (run the script again later)")
        continue
    json.dump(arts, open(part, "w", encoding="utf-8"))
    print(f"[{i}/{len(windows)}] {s} -> {e}: {len(arts)} articles")
    time.sleep(PAUSE)

# ---- build the final CSV from all finished windows ----
rows = []
for fn in sorted(os.listdir(PARTS)):
    for a in json.load(open(f"{PARTS}/{fn}", encoding="utf-8")):
        title = (a.get("title") or "").strip()
        sd = a.get("seendate", "")
        if title and len(sd) >= 8:
            rows.append({"date": f"{sd[0:4]}-{sd[4:6]}-{sd[6:8]}", "title": title,
                         "domain": a.get("domain", "")})
news = pd.DataFrame(rows)
if news.empty:
    print("\nNo news downloaded yet. Run the script again in a few minutes.")
else:
    news["key"] = news["title"].str.lower()
    news = news.drop_duplicates(["date", "key"]).drop(columns="key")
    news = news.groupby("date", group_keys=False).head(MAX_PER_DAY).sort_values("date")
    news.to_csv(OUT, index=False)
    print("\nSaved", OUT, "|", len(news), "headlines over", news["date"].nunique(), "days")
    done = len([f for f in os.listdir(PARTS)])
    print(f"Windows finished: {done}/{len(windows)}")
    print(news.tail(8).to_string())
