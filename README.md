# Brent / Gasoil Cointegration Lab

Interactive Streamlit web app to test cointegration between **ICE Brent** and
**ICE Gasoil**, estimate the hedge ratio, and prototype a z-score mean-reversion
strategy that you can wire into **Trading Technologies (TT)** for execution.

## Features

- Load your own CSV (Eikon export) or run on a built-in synthetic dataset
- Automatic Gasoil USD/mt -> USD/bbl conversion (1 mt = 7.45 bbl)
- ADF stationarity tests on each leg
- Engle-Granger cointegration with OLS hedge ratio
- Johansen cointegration (preferred) with normalised hedge ratio
- Mean-reversion half-life (AR(1) / OU)
- Rolling z-score signal with configurable entry/exit/stop thresholds
- Vectorised backtest (Sharpe, max drawdown, win rate, P&L)
- Hedge-ratio to TT lot-size conversion helper
- Notes on the Eikon -> Python -> TT Autospreader execution pattern

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the printed URL in your browser. Pick "Synthetic (demo)" in the sidebar
to see the model running immediately.

## CSV format

| Column      | Required | Description                                         |
| ----------- | -------- | --------------------------------------------------- |
| `Date`      | yes      | Parseable date, used as index                       |
| `Brent`     | yes      | Brent close in USD/bbl                              |
| `Gasoil`    | one of   | Gasoil close in USD/mt (will be converted)          |
| `Gasoil_bbl`| one of   | Gasoil close already in USD/bbl                     |

A small starter file lives in `sample_data/brent_gasoil_sample.csv`. For real
research data, pull from Eikon:

```python
import eikon as ek
ek.set_app_key("YOUR_APP_KEY")
df, _ = ek.get_data(
    ["LCOc1", "LGOc1"],
    ["TR.CLOSEPRICE.Date", "TR.CLOSEPRICE"],
    {"SDate": "2018-01-01", "EDate": "0D", "Frq": "D"},
)
```

Pivot the result so columns are `Date, Brent, Gasoil` and save as CSV.

## Project layout

```
app.py             # Streamlit UI
cointegration.py   # ADF, Engle-Granger, Johansen, half-life, backtest
data_utils.py      # CSV loader, synthetic generator, unit conversion
requirements.txt
sample_data/
    brent_gasoil_sample.csv
```

## Trading workflow

1. **Research** in this app or in an Eikon Codebook notebook -> get beta and
   confirm cointegration is currently valid.
2. **Round** the beta to integer lots using the "Execution notes" tab.
3. **Build the spread** in TT Autospreader with those leg ratios.
4. **Route the signal** from your Python signal engine to TT ADL or the TT
   REST/FIX API; let Autospreader handle legging risk.
5. **Re-estimate** beta monthly on a rolling 1-2 year window. Flatten if the
   rolling cointegration p-value crosses 0.10.

## Disclaimer

Research and prototyping tool only. Not investment advice. Validate
out-of-sample and on a paper-trading account before deploying capital.
