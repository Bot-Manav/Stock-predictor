# ProTrade • AI Stock Predictor

An educational Streamlit prototype that fetches stock history from Yahoo Finance, computes basic technical indicators, trains a small LSTM model on the fly, and displays VADER sentiment scores from scraped Yahoo Finance headlines.

> **Disclaimer — Educational Use Only / Not Financial Advice:** This project is strictly for learning and experimentation. Do not use it to make real trading or investment decisions. The LSTM model has no holdout validation or accuracy metrics, and stock price forecasting is inherently unreliable.

---

## Problem Statement

When learning time-series modeling and financial data tooling in Python, it helps to connect data fetching, indicator calculation, sequence modeling, and basic news sentiment in a single interactive script. This prototype bundles those steps into one local Streamlit dashboard (`stock_predict.py`) with a small security helper module (`security_utils.py`) and unit tests (`tests/test_security.py`).

## What It Really Does

All features below are verified directly in `stock_predict.py` and `security_utils.py`:

- **Market Data Fetching (`yfinance`)**: Downloads historical OHLCV data for a validated ticker over a selectable period (`1y`, `2y`, `5y`, or `10y`, default `5y`), cached for 1 hour via `@st.cache_data(ttl=3600)`. Flattens `MultiIndex` columns if returned by `yfinance`.
- **Dashboard Metric Cards**: Displays four top-row metrics from the latest row:
  - Current `Close` price and day-over-day percentage change
  - `RSI (14)`
  - `MACD`
  - `Volume`
- **Technical Indicators (`StockDataProcessor.add_indicators`)**:
  - `EMA_10` and `EMA_50` — computed and plotted on the chart
  - `RSI` (14-period rolling simple average) — computed and shown in metric card
  - `MACD` (12/26 EMA) and `Signal_Line` (9 EMA) — `MACD` shown in metric card; both passed to the LSTM
  - **Bollinger Bands (`MA20`, `STD20`, `Upper_BB`, `Lower_BB`)** — **computed in `stock_predict.py`, NOT plotted on the Technical Chart tab, and NOT fed into the LSTM model**
  - `Volume` — computed/retained, shown in metric card, plotted as a subplot, and passed to the LSTM
- **Tab 1 — Technical Chart (Plotly)**: Renders a dark-themed candlestick chart (`Open`, `High`, `Low`, `Close`) overlaid with `EMA_10` and `EMA_50`, plus a `Volume` bar subplot.
- **Tab 2 — AI Forecast (TensorFlow / Keras LSTM)**:
  - Trains a fresh sequential model on every run: `LSTM(50, return_sequences=True)` → `Dropout(0.2)` → `LSTM(50)` → `Dropout(0.2)` → `Dense(25)` → `Dense(1)`, compiled with `adam` and `mean_squared_error`.
  - Uses a 60-step lookback window (`seq_len = 60`), configurable `epochs` (10–100, default 25), `batch_size` (16–64, default 32), and `future_days` horizon (1–30, default 7).
  - Actual input features (`feature_cols`): `['Close', 'RSI', 'MACD', 'Signal_Line', 'Volume']`. *(Note: an inline comment above `feature_cols` mentions `EMA_10`, and Bollinger Bands are computed earlier, but neither is included in the model inputs.)*
  - Outputs one scalar price forecast and plots a straight dotted line from the last historical `Close` to `last_date + pd.Timedelta(days=future_days)` over the last 90 rows.
- **Tab 3 — Live Sentiment (Display Only)**:
  - Fetches `https://in.finance.yahoo.com/quote/{encoded_ticker}/news?p={ticker}` via `requests` and extracts up to the first 10 `<h3>` elements with BeautifulSoup.
  - Scores each headline's `compound` polarity with VADER (`vaderSentiment`), plots an average sentiment gauge (`-1` to `+1`), and lists the headlines.
  - Sentiment scores are display-only and are **not** used in the LSTM model.
- **Security Helper Module (`security_utils.py`)**: Centralizes ticker validation, URL construction/validation, request timeout constant (`REQUEST_TIMEOUT = 10`), sentiment color allowlisting, and HTML escaping for external headlines.

## Screenshots

No screenshots are currently saved in this repository. The Streamlit UI could not be rendered or captured on the verification host because several runtime packages are not installed there (see [Verification & Test Results](#verification--test-results)).

## Tech Stack

Verified from imports in `stock_predict.py`, `security_utils.py`, and `tests/test_security.py`:

| Layer | Libraries |
| --- | --- |
| Language | Python (uses `from __future__ import annotations`; modern Python 3.9+ recommended) |
| Web UI | `streamlit` |
| Data & Indicators | `yfinance`, `pandas`, `numpy` |
| Charts | `plotly` |
| ML / Forecasting | `tensorflow` (`tensorflow.keras`), `scikit-learn` (`MinMaxScaler`) |
| News & Sentiment | `requests`, `beautifulsoup4` (`bs4`), `vaderSentiment` |
| Security & Tests | Python stdlib (`html`, `re`, `urllib.parse`), `pytest` |

## Setup & Running Locally

There is no `requirements.txt` or `pyproject.toml` in this repository. Install the runtime packages manually (and `pytest` if you want to run the unit tests):

```bash
pip install streamlit yfinance pandas numpy requests beautifulsoup4 vaderSentiment tensorflow scikit-learn plotly pytest
```

Run the dashboard locally:

```bash
streamlit run stock_predict.py
```

Default sidebar inputs: ticker `RELIANCE.NS` (examples: `AAPL`, `GOOGL`, `BRK-B`, `^GSPC`), period `5y`, forecast horizon `7` days, epochs `25`, batch size `32`.

Run the security regression tests (no network access or ML dependencies required):

```bash
python -m pytest
```

## Verification & Test Results

Recorded on the verification host during the `cleanup/recruiter-ready` pass:

- **Syntax check (`py_compile`)**: Passed (`3/3` files: `stock_predict.py`, `security_utils.py`, `tests/test_security.py`).
- **Unit tests (`pytest`)**: **64 passed** (`tests/test_security.py` — covers HTML escaping, XSS payload handling, URL scheme validation, ticker allowlist regex, Yahoo URL encoding, and wiring checks against `stock_predict.py`).
- **Full Streamlit app runtime**: **Not executed** on the verification host because `streamlit`, `yfinance`, `requests`, `beautifulsoup4`, `vaderSentiment`, `tensorflow`, and `plotly` were not installed in that environment (`pandas`, `numpy`, `scikit-learn`, and `pytest` were installed).

## Security Notes

Hardening changes added on branch `cleanup/recruiter-ready`:

- **SEC-22 — XSS escaping & URL scheme validation for scraped headlines**: Previously, scraped Yahoo Finance `<h3>` text was interpolated directly into `st.markdown(..., unsafe_allow_html=True)`. `stock_predict.py` now passes headlines through `security_utils.format_headline_html()`, which:
  - Collapses whitespace inside a single `<div>` and escapes text with `html.escape(..., quote=True)`.
  - Restricts sentiment color styling to an allowlisted hex value (`#00ADB5`, `#FF2E63`, `#A0A0A0`).
  - Supports optional `source` and `source_url` fields that are escaped and restricted to `http`/`https` URLs with a hostname and no control characters or backslashes, emitting `rel="noopener noreferrer"` on anchor tags (`stock_predict.py` currently calls it with `(text, score)` only).
- **SEC-41 — Ticker allowlist, URL encoding, timeout & redirect check**:
  - `validate_ticker()` rejects non-strings and control characters, trims/uppercases input, and enforces `\A[A-Za-z0-9.\-^]{1,15}\Z` before fetching data or building news URLs.
  - `build_yahoo_news_url()` URL-encodes both path and query components and verifies the resulting URL with `is_safe_url()`.
  - `requests.get()` uses `timeout=REQUEST_TIMEOUT` (`10` seconds), calls `response.raise_for_status()`, and checks `is_safe_url(response.url)` after redirects before parsing HTML.
- **Remaining `unsafe_allow_html=True` calls**: Only static CSS (`stock_predict.py`) and static title/subtitle markup (`ProTrade AI` header and sub-header) remain; no user or external content is injected unescaped.
- **Environment variables & secrets**: None required and none stored. No API keys are used.
- **Safe use**: Intended for local execution only; it performs read-only outbound requests to Yahoo Finance endpoints.

## Known Limitations

- **Bollinger Bands not plotted or modeled**: `MA20`, `STD20`, `Upper_BB`, and `Lower_BB` are calculated in `add_indicators()` but are neither rendered in Plotly nor included in the LSTM `feature_cols`.
- **Futures / FX tickers excluded by allowlist**: Symbols containing `=` (such as `GC=F` or `EURUSD=X`) are intentionally rejected by `\A[A-Za-z0-9.\-^]{1,15}\Z`.
- **Fragile news scraper**: `get_sentiment()` scrapes `<h3>` tags from `in.finance.yahoo.com` HTML without an official API or custom headers. Markup changes, consent pages, network errors, or rate limits silently return empty results (`[], 0`).
- **No model evaluation or proper split**: `MinMaxScaler` is fit on the full dataset before creating training sequences (no train/test split, no holdout validation, no RMSE/MAE reporting). The forecast chart draws a straight dotted line to a single predicted point offset by calendar days (`pd.Timedelta(days=future_days)`), not market trading days.
- **No minimum-length guard before training**: Very short ticker histories (fewer rows than `seq_len + future_days` after `dropna()`) will produce empty training arrays.
- **Stale inline comment**: The comment above `feature_cols` lists `EMA_10`, but the code uses only `Close`, `RSI`, `MACD`, `Signal_Line`, and `Volume`.
- **Legacy Streamlit CSS selectors**: The custom stylesheet references generated class names (`css-1d391kg`, `css-1r6slb0`) that may have no effect in newer Streamlit versions.
- **No dependency lockfile**: There is no `requirements.txt` / `pyproject.toml` in the repository.

## My Role & Team

Solo project by **Manav Dedakiya** (`Bot-Manav`).

## License

Provided under the [MIT License](LICENSE).
