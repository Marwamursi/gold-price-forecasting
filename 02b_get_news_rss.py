"""Step 2 (alternative): gold news headlines from Google News RSS (free, no API key).

Same output as 02_get_news.py: data/gold_news.csv with columns date,title,domain.
One request per day, resumable (finished days are cached in data/news_rss/).
"""
import json
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import pandas as pd
import requests

N_DAYS = 90
MAX_PER_DAY = 6
PAUSE = 2
OUT = "data/gold_news.csv"
CACHE = "data/news_rss"
os.makedirs(CACHE, exist_ok=True)


def fetch_day(day):
    nxt = day + timedelta(days=1)
    q = f"gold price after:{day.isoformat()} before:{nxt.isoformat()}"
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    for attempt in range(1, 5):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                root = ET.fromstring(r.content)
                items = []
                for it in root.iter("item"):
                    title = (it.findtext("title") or "").strip()
                    src = it.findtext("source") or ""
                    if src and title.endswith(" - " + src):
                        title = title[: -(len(src) + 3)].strip()
                    if title:
                        items.append({"title": title, "domain": src})
                return items
            print(f"   attempt {attempt}: status {r.status_code}; waiting {attempt * 15}s")
        except Exception as e:
            print(f"   attempt {attempt}: {repr(e)[:90]}")
        time.sleep(attempt * 15)
    return None


today = datetime.utcnow().date()
days = [today - timedelta(days=i) for i in range(1, N_DAYS + 1)][::-1]

for i, day in enumerate(days, 1):
    f = f"{CACHE}/{day}.json"
    if os.path.exists(f):
        continue
    items = fetch_day(day)
    if items is None:
        print(f"[{i}/{N_DAYS}] {day}: FAILED (run again later)")
        continue
    json.dump(items, open(f, "w", encoding="utf-8"))
    print(f"[{i}/{N_DAYS}] {day}: {len(items)} headlines")
    time.sleep(PAUSE)

rows = []
for day in days:
    f = f"{CACHE}/{day}.json"
    if os.path.exists(f):
        seen = set()
        for it in json.load(open(f, encoding="utf-8")):
            if it["title"].lower() in seen:
                continue
            seen.add(it["title"].lower())
            rows.append({"date": day.isoformat(), **it})
            if len(seen) >= MAX_PER_DAY:
                break
news = pd.DataFrame(rows)
if news.empty:
    print("\nNo news downloaded. Run again in a few minutes.")
else:
    news.to_csv(OUT, index=False)
    print("\nSaved", OUT, "|", len(news), "headlines over", news["date"].nunique(), "days")
    print(news.tail(8).to_string())
