"""
Brent / Gasoil Cointegration Lab
================================

Interactive Streamlit web app for testing cointegration on a pair of price
series (designed for ICE Brent vs ICE Gasoil) and prototyping a z-score
mean-reversion strategy that can be wired into Trading Technologies for
execution.

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cointegration import (
    adf_test,
    backtest_zscore,
    engle_granger,
    half_life,
    johansen,
    rolling_zscore,
)
from data_utils import generate_synthetic, load_csv, to_csv_bytes

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Brent / Gasoil Cointegration Lab",
    page_icon="chart_with_upwards_trend",
    layout="wide",
)

st.title("Brent / Gasoil Cointegration Lab")
st.caption(
    "Test cointegration, estimate the hedge ratio, and backtest a "
    "z-score mean-reversion signal for the Gasoil-Brent crack."
)

# ---------------------------------------------------------------------------
# Sidebar - data source
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Data")
    source = st.radio(
        "Data source",
        ["Synthetic (demo)", "Upload CSV"],
        help=(
            "CSV format: columns Date, Brent (USD/bbl), Gasoil (USD/mt). "
            "If you already have Gasoil in USD/bbl, name that column "
            "'Gasoil_bbl' instead."
        ),
    )

    if source == "Synthetic (demo)":
        with st.expander("Synthetic settings"):
            n = st.slider("Days", 250, 3000, 1500, step=50)
            seed = st.number_input("Seed", value=42, step=1)
            true_beta = st.slider("True beta", 0.5, 2.0, 1.15, step=0.05)
            spread_hl = st.slider("Spread half-life (days)", 2, 60, 12)
            spread_vol = st.slider("Spread vol", 0.1, 2.0, 0.6, step=0.1)
        df = generate_synthetic(
            n=int(n),
            seed=int(seed),
            true_beta=float(true_beta),
            spread_halflife=float(spread_hl),
            spread_vol=float(spread_vol),
        )
    else:
        upload = st.file_uploader("CSV file", type=["csv"])
        if upload is None:
            st.info("Upload a CSV to continue, or switch to Synthetic.")
            st.stop()
        try:
            df = load_csv(upload)
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")
            st.stop()

    st.divider()
    st.header("2. Settings")
    gasoil_unit = st.radio(
        "Gasoil unit for analysis",
        ["USD/bbl (recommended)", "USD/mt"],
        help=(
            "Brent is in USD/bbl. Convert Gasoil to USD/bbl so the hedge "
            "ratio and crack are economically meaningful."
        ),
    )

    date_min = df.index.min().date()
    date_max = df.index.max().date()
    date_range = st.date_input(
        "Date range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )

# ---------------------------------------------------------------------------
# Filter & prepare series
# ---------------------------------------------------------------------------
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
    df = df.loc[str(start_d) : str(end_d)]

if df.empty or len(df) < 50:
    st.warning("Need at least 50 rows of data after filtering.")
    st.stop()

brent = df["Brent"]
if gasoil_unit.startswith("USD/bbl"):
    gasoil = df["Gasoil_bbl"]
    gasoil_label = "Gasoil (USD/bbl)"
else:
    gasoil = df["Gasoil_mt"]
    gasoil_label = "Gasoil (USD/mt)"

# ---------------------------------------------------------------------------
# Top KPIs
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Observations", f"{len(df):,}")
k2.metric("Brent last", f"${brent.iloc[-1]:.2f}")
k3.metric("Gasoil last", f"${gasoil.iloc[-1]:.2f}")
k4.metric("Crack (Gasoil_bbl - Brent)", f"${(df['Gasoil_bbl'].iloc[-1] - brent.iloc[-1]):.2f}")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_data, tab_coint, tab_signal, tab_exec = st.tabs(
    ["Data", "Cointegration tests", "Signal & backtest", "Execution notes"]
)

# ---------------------------------------------------------------------------
# Tab 1 - Data
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("Price series")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=df.index, y=brent, name="Brent (USD/bbl)", line=dict(color="#1f77b4")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=gasoil, name=gasoil_label, line=dict(color="#ff7f0e")),
        secondary_y=True,
    )
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.1),
    )
    fig.update_yaxes(title_text="Brent", secondary_y=False)
    fig.update_yaxes(title_text=gasoil_label, secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Crack spread (Gasoil_bbl - Brent)")
    crack = df["Gasoil_bbl"] - brent
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=crack.index, y=crack, name="Crack", line=dict(color="#2ca02c")))
    fig2.add_hline(y=crack.mean(), line_dash="dash", line_color="grey",
                   annotation_text=f"mean = {crack.mean():.2f}")
    fig2.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Raw data preview"):
        st.dataframe(df.tail(200))
        st.download_button(
            "Download as CSV",
            data=to_csv_bytes(df),
            file_name="brent_gasoil.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# Tab 2 - Cointegration
# ---------------------------------------------------------------------------
with tab_coint:
    st.subheader("Step 1 - Stationarity (ADF) on each leg")
    st.caption("H0: series has a unit root (non-stationary). Need p > 0.05 here, "
               "i.e. each leg is I(1), before testing cointegration.")

    adf_brent = adf_test(brent)
    adf_gasoil = adf_test(gasoil)
    adf_df = pd.DataFrame(
        {
            "ADF stat": [adf_brent.statistic, adf_gasoil.statistic],
            "p-value": [adf_brent.pvalue, adf_gasoil.pvalue],
            "5% crit": [adf_brent.crit_5pct, adf_gasoil.crit_5pct],
            "Stationary @ 5%?": [adf_brent.is_stationary_5pct, adf_gasoil.is_stationary_5pct],
        },
        index=["Brent", gasoil_label],
    )
    st.dataframe(adf_df.style.format({"ADF stat": "{:.3f}", "p-value": "{:.4f}", "5% crit": "{:.3f}"}))

    if adf_brent.is_stationary_5pct or adf_gasoil.is_stationary_5pct:
        st.warning(
            "At least one leg is already stationary at 5%. "
            "Cointegration analysis assumes both legs are I(1)."
        )
    else:
        st.success("Both legs look I(1). Safe to proceed to cointegration tests.")

    st.divider()
    st.subheader("Step 2 - Engle-Granger cointegration")
    eg = engle_granger(gasoil, brent)
    c1, c2, c3 = st.columns(3)
    c1.metric("Hedge ratio (beta)", f"{eg.beta:.4f}")
    c2.metric("EG p-value", f"{eg.coint_pvalue:.4f}")
    c3.metric(
        "Cointegrated @ 5%?",
        "YES" if eg.is_cointegrated_5pct else "NO",
    )
    st.caption(
        f"OLS: Gasoil = {eg.alpha:.3f} + {eg.beta:.4f} * Brent  |  "
        f"crit 5% = {eg.crit_5pct:.3f}"
    )

    fig_resid = go.Figure()
    fig_resid.add_trace(go.Scatter(x=eg.residuals.index, y=eg.residuals, name="OLS residual"))
    fig_resid.add_hline(y=0, line_color="grey", line_dash="dash")
    fig_resid.update_layout(
        title="Engle-Granger residuals (the spread)",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_resid, use_container_width=True)

    st.divider()
    st.subheader("Step 3 - Johansen cointegration")
    st.caption("Vector approach. Trace stat at rank 0 > 5% critical => at least one cointegrating vector.")
    jh = johansen(gasoil, brent)
    j1, j2, j3 = st.columns(3)
    j1.metric("Hedge ratio (Johansen)", f"{jh.hedge_ratio:.4f}")
    j2.metric("Trace stat (r=0)", f"{jh.trace_stat[0]:.3f}")
    j3.metric(
        "Cointegrated @ 5%?",
        "YES" if jh.is_cointegrated_5pct else "NO",
    )
    jh_df = pd.DataFrame(
        {
            "Trace stat": jh.trace_stat,
            "5% crit": jh.trace_crit_5pct,
        },
        index=[f"r <= {i}" for i in range(len(jh.trace_stat))],
    )
    st.dataframe(jh_df.style.format("{:.3f}"))

    st.divider()
    st.subheader("Step 4 - Mean-reversion diagnostics")
    eg_hl = half_life(eg.residuals)
    jh_spread = gasoil - jh.hedge_ratio * brent
    jh_hl = half_life(jh_spread)
    h1, h2 = st.columns(2)
    h1.metric("Half-life (Engle-Granger spread)", f"{eg_hl:.1f} days" if not np.isnan(eg_hl) else "n/a")
    h2.metric("Half-life (Johansen spread)", f"{jh_hl:.1f} days" if not np.isnan(jh_hl) else "n/a")
    st.caption(
        "Rule of thumb: half-life < 30 days is workable for an active "
        "trader; > 60 days the edge is too slow vs roll cost."
    )

# ---------------------------------------------------------------------------
# Tab 3 - Signal & backtest
# ---------------------------------------------------------------------------
with tab_signal:
    st.subheader("Z-score mean-reversion strategy")

    cfg = st.columns(5)
    method = cfg[0].selectbox("Hedge ratio source", ["Engle-Granger", "Johansen", "Manual"])
    if method == "Engle-Granger":
        beta = eg.beta
    elif method == "Johansen":
        beta = jh.hedge_ratio
    else:
        beta = cfg[0].number_input("Manual beta", value=float(eg.beta), step=0.01)

    window = cfg[1].slider("Z-score window", 10, 250, 60, step=5)
    entry_z = cfg[2].slider("Entry z", 0.5, 4.0, 2.0, step=0.1)
    exit_z = cfg[3].slider("Exit z", 0.0, 2.0, 0.5, step=0.1)
    stop_z = cfg[4].slider("Stop z", 2.0, 6.0, 4.0, step=0.1)

    st.caption(f"Trading spread = Gasoil - {beta:.4f} * Brent")

    bt = backtest_zscore(
        y=gasoil,
        x=brent,
        beta=beta,
        window=int(window),
        entry_z=float(entry_z),
        exit_z=float(exit_z),
        stop_z=float(stop_z),
    )

    m = st.columns(5)
    m[0].metric("Sharpe (annualised)", f"{bt.sharpe:.2f}")
    m[1].metric("Total P&L (USD/spread)", f"{bt.total_return:.2f}")
    m[2].metric("Max drawdown", f"{bt.max_drawdown:.2f}")
    m[3].metric("# Trades", f"{bt.n_trades}")
    m[4].metric("Win rate", f"{bt.win_rate*100:.1f}%")

    fig_bt = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.35, 0.35, 0.30],
        vertical_spacing=0.05,
        subplot_titles=("Spread", "Z-score & signals", "Cumulative P&L"),
    )
    fig_bt.add_trace(
        go.Scatter(x=bt.spread.index, y=bt.spread, name="Spread", line=dict(color="#2ca02c")),
        row=1, col=1,
    )

    fig_bt.add_trace(
        go.Scatter(x=bt.zscore.index, y=bt.zscore, name="Z", line=dict(color="#1f77b4")),
        row=2, col=1,
    )
    for level, color in [(entry_z, "red"), (-entry_z, "red"), (exit_z, "grey"), (-exit_z, "grey")]:
        fig_bt.add_hline(y=level, line_dash="dash", line_color=color, row=2, col=1)

    long_pts = bt.position[bt.position > 0].index
    short_pts = bt.position[bt.position < 0].index
    fig_bt.add_trace(
        go.Scatter(
            x=long_pts, y=bt.zscore.loc[long_pts],
            mode="markers", name="Long spread",
            marker=dict(color="green", size=4, symbol="triangle-up"),
        ),
        row=2, col=1,
    )
    fig_bt.add_trace(
        go.Scatter(
            x=short_pts, y=bt.zscore.loc[short_pts],
            mode="markers", name="Short spread",
            marker=dict(color="red", size=4, symbol="triangle-down"),
        ),
        row=2, col=1,
    )

    fig_bt.add_trace(
        go.Scatter(x=bt.equity.index, y=bt.equity, name="Equity", line=dict(color="#9467bd")),
        row=3, col=1,
    )

    fig_bt.update_layout(
        height=750,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=True,
        legend=dict(orientation="h", y=1.05),
    )
    st.plotly_chart(fig_bt, use_container_width=True)

    with st.expander("Position & P&L table (last 200 rows)"):
        out = pd.DataFrame(
            {
                "Spread": bt.spread,
                "Z": bt.zscore,
                "Position": bt.position,
                "Daily PnL": bt.pnl,
                "Equity": bt.equity,
            }
        ).tail(200)
        st.dataframe(out)

# ---------------------------------------------------------------------------
# Tab 4 - Execution notes
# ---------------------------------------------------------------------------
with tab_exec:
    st.subheader("Wiring this into Trading Technologies (TT)")
    st.markdown(
        """
**Pattern: research in Eikon/Python, execution in TT**

1. **Research / signal** - this app (or your Eikon Codebook notebook) computes
   the hedge ratio and the live z-score. Persist target spread position to a
   shared store: a CSV, Redis key, or a small REST endpoint.

2. **Spread instrument in TT** - build the synthetic spread in
   **TT Autospreader** with leg ratios derived from your hedge ratio.
   Round to integer lots that match contract sizes:
   - Brent (B): 1,000 bbl
   - Gasoil (G): 100 mt (~745 bbl)
   - For a 1:1 economic hedge in USD/bbl, a common starting ratio is
     ~3 Gasoil : 2 Brent. Always recompute against your current beta.

3. **Order routing** - two options:
   - **TT ADL (Algo Design Lab)** reads the target position file/endpoint and
     calls Autospreader to execute. Low-code, easy to audit.
   - **TT REST API** (`ttrestapi`) or **TT FIX** for a fully programmatic
     setup. Use Autospreader SE so the legging risk sits with TT.

4. **Risk controls to enforce in TT, not in Python**:
   - Max position per leg
   - Max order rate
   - Kill switch on connectivity loss
   - Pre-trade price collars

5. **Roll management** - flatten 3-5 business days before contract expiry,
   re-enter on the next month. Re-estimate beta monthly on a rolling
   1-2 year window; do not refit daily.

6. **Regime monitor** - run the cointegration test daily. If the rolling
   p-value crosses 0.10, flatten and pause new entries until it recovers.
        """
    )

    st.subheader("Hedge-ratio to lot conversion helper")
    h1, h2, h3 = st.columns(3)
    cur_beta = h1.number_input("Hedge ratio beta (Gasoil_bbl per Brent)", value=float(eg.beta), step=0.01)
    brent_lots = h2.number_input("Brent lots", value=2, step=1, min_value=1)
    h3.write(" ")
    # Brent 1 lot = 1000 bbl. Gasoil 1 lot = 100 mt = 745 bbl.
    brent_bbl = brent_lots * 1000
    gasoil_bbl_target = cur_beta * brent_bbl
    gasoil_lots_float = gasoil_bbl_target / 745.0
    gasoil_lots_int = int(round(gasoil_lots_float))
    realised_beta = (gasoil_lots_int * 745.0) / brent_bbl if brent_bbl else float("nan")
    slippage_pct = (realised_beta - cur_beta) / cur_beta * 100 if cur_beta else float("nan")

    s1, s2, s3 = st.columns(3)
    s1.metric("Gasoil lots (rounded)", f"{gasoil_lots_int}")
    s2.metric("Realised hedge ratio", f"{realised_beta:.4f}")
    s3.metric("Hedge slippage", f"{slippage_pct:+.2f}%")
    st.caption(
        "Trade {b} Brent vs {g} Gasoil to approximate beta = {beta:.3f}".format(
            b=brent_lots, g=gasoil_lots_int, beta=cur_beta
        )
    )

st.divider()
st.caption(
    "Disclaimer: research tool only. Not investment advice. "
    "Validate every model with out-of-sample data and live paper trading "
    "before deploying capital."
)
