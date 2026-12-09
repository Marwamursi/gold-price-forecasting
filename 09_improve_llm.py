"""Step 9 (optional experiment): can a better prompt raise the LLM's direction accuracy? Done the honest way.

Rule: variants are compared on a VALIDATION period (the days before the test period). The best one is chosen
from validation only, and its TEST accuracy is read once at the end. Nothing here overwrites your main results.

Variants
  A  headlines only                (the prompt used so far)
  B  + the last 5 closing prices   (so the LLM sees the recent trend)
  C  B asked 3 times, majority vote
  C2 same as C but only when all 3 answers agree (fewer days, higher confidence)

Results are cached in data/exp_cache.json, so you can stop and run again. Needs GEMINI_API_KEY.
Calls: about 280. With a lite model that takes roughly 10 minutes.
Output: outputs/llm_experiment.csv, data/exp_signals.csv
"""
import json
import os
import random
import time
from collections import Counter

import numpy as np
import pandas as pd

MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.7-flash",
          "gemini-flash-latest", "gemini-2.5-flash-lite"]
if os.environ.get("GEMINI_MODEL"):
    MODELS = [os.environ["GEMINI_MODEL"]] + [m for m in MODELS if m != os.environ["GEMINI_MODEL"]]
FAKE = bool(os.environ.get("FAKE_LLM"))
CACHE_FILE = "data/exp_cache.json"
N_VOTES = 3

data = pd.read_csv("data/dataset.csv", parse_dates=["date"]).set_index("date")
prices = pd.read_csv("data/gold_prices.csv", parse_dates=["date"]).set_index("date")["price"].sort_index()
labeled = data.dropna(subset=["next_price"])
test_dates = pd.read_csv("data/baseline_results.csv", parse_dates=["date"])["date"]
test = labeled[labeled.index.isin(test_dates)]
val = labeled[labeled.index < test_dates.min()]
print(f"Validation days: {len(val)} | test days: {len(test)}")

cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}

PROMPT_A = """You are a commodities analyst. Below are news headlines about gold published during one trading day.
The gold closing price that day was {price:.0f} USD/oz.
Estimate the effect of this news on the gold price over the NEXT trading day.
Answer ONLY with JSON:
{{"direction": "up" | "down" | "neutral", "magnitude_pct": <float between 0 and 3>, "confidence": <float 0-1>, "reason": "<one short sentence>"}}

Headlines:
{headlines}
"""

PROMPT_B = """You are a commodities analyst. Below are news headlines about gold published during one trading day.
Recent closing prices (oldest to newest, USD/oz): {closes}  (5-day change: {chg:+.1f}%).
Headlines often describe the move that has ALREADY happened today, so do not simply extend the recent trend.
Predict whether the NEXT trading day's close will be higher or lower than today's close ({price:.0f}).
Answer ONLY with JSON:
{{"direction": "up" | "down" | "neutral", "magnitude_pct": <float between 0 and 3>, "confidence": <float 0-1>, "reason": "<one short sentence>"}}

Headlines:
{headlines}
"""

state = {"client": None, "model": None}


def call_llm(prompt, temp):
    if FAKE:
        return {"direction": random.choice(["up", "down", "neutral"]), "magnitude_pct": random.random(),
                "confidence": random.random()}
    if state["client"] is None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit('Set the key first:  $env:GEMINI_API_KEY="your_key"')
        from google import genai
        state["client"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    order = ([state["model"]] if state["model"] else []) + [m for m in MODELS if m != state["model"]]
    for round_no in range(1, 4):
        for m in order:
            try:
                r = state["client"].models.generate_content(
                    model=m, contents=prompt, config={"response_mime_type": "application/json", "temperature": temp})
                o = json.loads(r.text)
                o = o[0] if isinstance(o, list) else o
                d = str(o["direction"]).lower().strip()
                if d not in ("up", "down", "neutral"):
                    raise ValueError("bad direction")
                state["model"] = m
                return {"direction": d, "magnitude_pct": float(o.get("magnitude_pct", 0)),
                        "confidence": float(o.get("confidence", 0))}
            except Exception as e:
                print(f"      {m}: {str(e)[:60]}")
                time.sleep(2)
        print(f"   models busy, waiting 30s (round {round_no}/3)")
        time.sleep(30)
    raise RuntimeError("LLM unavailable, run the script again later (progress is saved)")


def make_prompt(variant, d, row):
    heads = [h for h in str(row["headlines"]).split(" || ") if h and h != "nan"]
    if not heads:
        return None
    hl = "\n".join("- " + h for h in heads)
    if variant == "A":
        return PROMPT_A.format(price=row["price"], headlines=hl)
    closes = prices[:d].tail(5)
    chg = (closes.iloc[-1] / closes.iloc[0] - 1) * 100
    return PROMPT_B.format(closes=", ".join(f"{c:.0f}" for c in closes), chg=chg, price=row["price"], headlines=hl)


def sample(variant, d, row, k, temp):
    key = f"{variant}|{d.date()}|{k}"
    if key not in cache:
        p = make_prompt(variant, d, row)
        cache[key] = None if p is None else call_llm(p, temp)
        json.dump(cache, open(CACHE_FILE, "w"))
        if not FAKE:
            time.sleep(0.5)
    return cache[key]


def signal(variant, d, row):
    """Returns the final direction for the day ('none' means abstain)."""
    if variant == "A":
        s = sample("A", d, row, 0, 0.0)
        return s["direction"] if s else "none"
    if variant == "B":
        s = sample("B", d, row, 0, 0.0)
        return s["direction"] if s else "none"
    votes = [sample("B", d, row, k + 1, 0.8) for k in range(N_VOTES)]
    if votes[0] is None:
        return "none"
    cnt = Counter(v["direction"] for v in votes).most_common()
    top, n = cnt[0]
    if variant == "C":
        return top if (len(cnt) == 1 or cnt[0][1] > cnt[1][1]) else "neutral"
    return top if n == N_VOTES else "none"    # C2: only when unanimous


VARIANTS = {"A": "A: headlines only", "B": "B: + last 5 closes", "C": "C: B, 3-vote majority",
            "C2": "C2: B, unanimous only"}
records = []
for split_name, frame in (("validation", val), ("test", test)):
    for v in VARIANTS:
        print(f"Running {VARIANTS[v]} on {split_name} ({len(frame)} days)...")
        for d, row in frame.iterrows():
            actual = int(np.sign(row["next_price"] - row["price"]))
            records.append({"date": d.date(), "split": split_name, "variant": v,
                            "direction": signal(v, d, row), "actual": actual})

res = pd.DataFrame(records)
res.to_csv("data/exp_signals.csv", index=False)
mp = {"up": 1, "down": -1}
rows = []
for (split_name, v), g in res.groupby(["split", "variant"]):
    called = g[g["direction"].isin(mp)]
    acc = (called["direction"].map(mp) == called["actual"]).mean() * 100 if len(called) else np.nan
    const = max((g["actual"] > 0).mean(), (g["actual"] < 0).mean()) * 100
    rows.append({"split": split_name, "variant": VARIANTS[v], "days_called": len(called), "of_days": len(g),
                 "coverage %": round(100 * len(called) / len(g), 0), "direction acc %": round(acc, 1),
                 "constant guess %": round(const, 0)})
table = pd.DataFrame(rows).sort_values(["split", "variant"], ascending=[False, True])
table.to_csv("outputs/llm_experiment.csv", index=False)
print("\n", table.to_string(index=False))

# choose from validation only (coverage of at least 50% of days), then read the test number once
vt = table[(table["split"] == "validation") & (table["coverage %"] >= 50)]
if len(vt):
    best = vt.sort_values("direction acc %", ascending=False).iloc[0]["variant"]
    t = table[(table["split"] == "test") & (table["variant"] == best)].iloc[0]
    print(f"\nChosen on validation only: {best}")
    print(f"Its test result, read once: {t['direction acc %']}% on {t['days_called']} days "
          f"(constant guess: {t['constant guess %']:.0f}%)")
print("Report the TEST numbers. If a variant wins on validation but not on test, that is normal with this little data.")
