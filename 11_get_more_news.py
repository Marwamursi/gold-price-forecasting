"""Step 11: download MORE past gold headlines for the ML news model (Google News RSS, free, no API key).

The ML text model only had ~400 headlines to learn from. This fetches one more year of daily headlines
(going back from the first day already saved) into the same cache, data/news_rss/<day>.json.
Resumable: days already saved are skipped, so you can stop it and run again.
It does NOT change data/gold_news.csv or data/dataset.csv, so the LLM results stay exactly as they were.
About 1 request per day of history -> ~365 requests, ~15 minutes.
"""
import json
import os
import time
from datetime import date, timedelta

EXTRA_DAYS = int(os.environ.get("EXTRA_DAYS", 365))
PAUSE = 2
CACHE = "data/news_rss"

# reuse the downloader from step 2b without running that script
src = open("02b_get_news_rss.py", encoding="utf-8").read()
src = src[: src.index("today = datetime.utcnow()")]          # only the imports, settings and fetch_day()
rss = {}
exec(compile(src, "02b_get_news_rss.py", "exec"), rss)
fetch_day = rss["fetch_day"]

saved = sorted(f[:-5] for f in os.listdir(CACHE) if f.endswith(".json"))
first = date.fromisoformat(saved[0]) if saved else date.today()
days = [first - timedelta(days=i) for i in range(1, EXTRA_DAYS + 1)][::-1]

for i, day in enumerate(days, 1):
    f = f"{CACHE}/{day}.json"
    if os.path.exists(f):
        continue
    items = fetch_day(day)
    if items is None:
        print(f"[{i}/{len(days)}] {day}: FAILED (run again later)")
        continue
    json.dump(items, open(f, "w", encoding="utf-8"))
    print(f"[{i}/{len(days)}] {day}: {len(items)} headlines", flush=True)
    time.sleep(PAUSE)

n = sum(len(json.load(open(f"{CACHE}/{f}", encoding="utf-8"))) for f in os.listdir(CACHE) if f.endswith(".json"))
print(f"\nDone. {len(os.listdir(CACHE))} days, {n} headlines in {CACHE}/")
