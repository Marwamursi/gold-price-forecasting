# Gold Price Forecasting: Time Series, LLM News Signals and Local ML

Can news headlines help predict the gold price? This project compares three approaches on the same
30-day test period (2026-10-15 → 2026-11-25), predicting the next trading day's closing price:

1. **Time series** – naive (tomorrow = today) and ARIMA(1,1,1), refit every day.
2. **LLM (Gemini API)** – reads each day's gold headlines and returns direction, size of move and confidence;
   used alone and to adjust the ARIMA forecast.
3. **Local machine learning (no API)** – price models (Ridge, Random Forest, Logistic Regression, Gradient Boosting)
   and a news text model (TF-IDF + Logistic Regression trained on ~16,000 headlines), plus their combination.

Everything is evaluated **walk-forward** (each day the model only sees the past). The ML models are chosen on a
separate **validation period** (the 60 trading days before the test) and the test result is read once.

## Results

### Next-day price (test period, 30 days)

| Model | MAE (USD) | Direction accuracy |
|---|---|---|
| Naive (tomorrow = today) | 57.51 | – |
| ARIMA | 57.90 | 40.0% |
| LLM only | 58.59 | 56.7% |
| ARIMA + LLM (x confidence) | **55.48** | 56.7% |
| ML price model | 58.15 | 50.0% |
| ML news model (chosen on validation) | 58.00 | 43.3% |
| ARIMA + ML news (x confidence) | 58.21 | 46.7% |

Gold fell on 60% of the test days, so always guessing "down" would have scored 60%: none of the models beat that.

### Other targets tried with ML

| Target | Result |
|---|---|
| Volatility (size of tomorrow's move) | The chosen ML model did not beat a 20-day average of past moves; its price ranges were too narrow. |
| Weekly direction (price in 5 trading days) | 66.7% on the test days (only ~6 independent weeks), but a longer backtest on 36 independent weeks gave **50%**, below the "training majority" guess (58%). |

### Conclusion

No model, neither the LLM nor the local ML models, beat simple baselines in a way that holds up. This
matches the view that short-term gold prices are close to a random walk and published news is quickly priced in.
The LLM gave the lowest error when combined with ARIMA, but on 30 days that difference can be luck.

## Project structure

| Script | What it does |
|---|---|
| `01_get_prices.py` | Daily gold futures prices (yfinance) → `data/gold_prices.csv` |
| `02_get_news.py` / `02b_get_news_rss.py` | Gold headlines (GDELT / Google News RSS) → `data/gold_news.csv` |
| `03_test_llm.py` | Checks that the Gemini key works |
| `04_prepare_and_baseline.py` | Builds the dataset, test split, naive and ARIMA baselines |
| `05_llm_signals.py` | Gemini signal for each test day |
| `06_combine_and_evaluate.py` | ARIMA + LLM, metrics and chart |
| `07_build_dashboard.py` | Builds `ui/data.js` for the dashboard |
| `08_forecast_future.py` | Next 5 trading days with 80% / 95% ranges, adjusted by the local ML model (no API) |
| `09_improve_llm.py` | Prompt experiment for the LLM (validation then test) |
| `10_ml_model.py` | Local ML models, chosen on validation, evaluated on the test period |
| `11_get_more_news.py` | Downloads one more year of headlines for the ML news model |
| `12_new_targets.py` | Volatility and weekly-direction targets |
| `13_weekly_backtest.py` | Long backtest of the weekly model |
| `ml_common.py` | Shared features and models for steps 8, 10, 12, 13 |

Data is in `data/`, results and charts in `outputs/`, the dashboard in `ui/`.

## How to run

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# local ML pipeline (no API key needed, uses the saved data)
python 10_ml_model.py
python 08_forecast_future.py
python 07_build_dashboard.py
```

Then open `ui/index.html` in a browser.

To rerun the LLM steps (03, 05, 09) set a Gemini key first: `$env:GEMINI_API_KEY="your_key"`.
