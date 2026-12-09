"""Quick check that the Gemini key works and that the model returns JSON for a gold headline."""
import json
import os

from google import genai

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

if not os.environ.get("GEMINI_API_KEY"):
    raise SystemExit('Set the key first:  $env:GEMINI_API_KEY="your_key"')

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

PROMPT = """You are a commodities analyst. Read the news headline about gold and estimate its effect on the
gold price over the NEXT trading day. Answer ONLY with JSON:
{"direction": "up" | "down" | "neutral", "magnitude_pct": <float between 0 and 3>, "confidence": <0-1>, "reason": "<one short sentence>"}

Headline: """

headline = "Fed signals interest rate cuts as inflation cools, dollar slips"

try:
    r = client.models.generate_content(
        model=MODEL, contents=PROMPT + headline,
        config={"response_mime_type": "application/json", "temperature": 0})
    print("Model:", MODEL)
    print("Raw  :", r.text)
    print("JSON :", json.loads(r.text))
    print("\nOK, the key and the model work.")
except Exception as e:
    print("Failed:", repr(e)[:300])
    print("\nModels available to your key (pick one containing 'flash'):")
    try:
        for m in client.models.list():
            if "flash" in m.name:
                print("  ", m.name)
    except Exception as e2:
        print("Could not list models:", repr(e2)[:200])
    print('\nThen run:  $env:GEMINI_MODEL="the-model-name"   and run this script again.')
