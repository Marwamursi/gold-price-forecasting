"""Step 5: ask the LLM (Gemini) to read each test day's gold headlines and give a signal.

For every test day it returns: direction (up/down/neutral), magnitude_pct, confidence, reason.
- Automatically tries several models and retries when a model is overloaded (503) or unavailable (404).
- RESUMABLE: results are saved to data/llm_signals.csv after every day; run again to continue.
Needs the environment variable GEMINI_API_KEY.
"""
import json
import os
import time

import pandas as pd

# models are tried in this order; GEMINI_MODEL (if set) goes first
MODELS = ["gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.1-flash-lite", "gemini-3.8-flash",
          "gemini-flash-latest", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]
if os.environ.get("GEMINI_MODEL"):
    MODELS = [os.environ["GEMINI_MODEL"]] + [m for m in MODELS if m != os.environ["GEMINI_MODEL"]]

OUT = "data/llm_signals.csv"
FAKE = bool(os.environ.get("FAKE_LLM"))   # only for testing the script without an API key

PROMPT = """You are a commodities analyst. Below are news headlines about gold published during one trading day.
The gold closing price that day was {price:.0f} USD/oz.
Estimate the effect of this news on the gold price over the NEXT trading day.
Answer ONLY with JSON:
{{"direction": "up" | "down" | "neutral", "magnitude_pct": <float between 0 and 3>, "confidence": <float 0-1>, "reason": "<one short sentence>"}}

Headlines:
{headlines}
"""

if not FAKE:
    from google import genai
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit('Set the key first:  $env:GEMINI_API_KEY="your_key"')
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def clean(out):
    if isinstance(out, list):
        out = out[0]
    d = str(out["direction"]).lower().strip()
    if d not in ("up", "down", "neutral"):
        raise ValueError("bad direction")
    return {"direction": d,
            "magnitude_pct": min(max(float(out["magnitude_pct"]), 0.0), 3.0),
            "confidence": min(max(float(out["confidence"]), 0.0), 1.0),
            "reason": str(out.get("reason", ""))[:200]}


def ask(prompt):
    if FAKE:
        import random
        return clean({"direction": random.choice(["up", "down", "neutral"]), "magnitude_pct": random.random(),
                      "confidence": random.random(), "reason": "fake"}), "fake"
    for round_no in range(1, 4):
        for m in MODELS:
            try:
                r = client.models.generate_content(
                    model=m, contents=prompt,
                    config={"response_mime_type": "application/json", "temperature": 0})
                return clean(json.loads(r.text)), m
            except Exception as e:
                msg = str(e)
                print(f"      {m}: {msg[:70].replace(chr(10), ' ')}")
                time.sleep(1 if ("404" in msg or "NOT_FOUND" in msg) else 3)
        print(f"   all models busy, waiting 30s (round {round_no}/3)")
        time.sleep(30)
    return None, None


data = pd.read_csv("data/dataset.csv", parse_dates=["date"]).set_index("date")
test_days = pd.read_csv("data/baseline_results.csv", parse_dates=["date"])["date"]

done = {}
if os.path.exists(OUT):
    old = pd.read_csv(OUT, parse_dates=["date"])
    done = {d: True for d in old["date"]}
else:
    pd.DataFrame(columns=["date", "direction", "magnitude_pct", "confidence", "reason", "model"]).to_csv(OUT, index=False)

for i, d in enumerate(test_days, 1):
    if d in done:
        continue
    row = data.loc[d]
    heads = [h for h in str(row["headlines"]).split(" || ") if h and h != "nan"]
    if not heads:
        sig, model = {"direction": "neutral", "magnitude_pct": 0.0, "confidence": 0.0, "reason": "no headlines"}, "none"
    else:
        prompt = PROMPT.format(price=row["price"], headlines="\n".join("- " + h for h in heads))
        sig, model = ask(prompt)
        if sig is None:
            print(f"[{i}/{len(test_days)}] {d.date()}: FAILED, run the script again later")
            continue
    pd.DataFrame([{"date": d.date(), **sig, "model": model}]).to_csv(OUT, mode="a", header=False, index=False)
    print(f"[{i}/{len(test_days)}] {d.date()}: {sig['direction']:7s} {sig['magnitude_pct']:.2f}%  "
          f"conf={sig['confidence']:.2f}  ({model})")
    time.sleep(1)

sig = pd.read_csv(OUT)
print(f"\nDone: {len(sig)}/{len(test_days)} days have a signal -> {OUT}")
print(sig["direction"].value_counts().to_string())
