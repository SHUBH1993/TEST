"""
Cointegration & mean-reversion statistics for pair trading.

Designed for Brent / Gasoil but works on any two price series.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen


# ---------------------------------------------------------------------------
# Stationarity
# ---------------------------------------------------------------------------
@dataclass
class ADFResult:
    statistic: float
    pvalue: float
    lags: int
    nobs: int
    crit_1pct: float
    crit_5pct: float
    crit_10pct: float
    is_stationary_5pct: bool


def adf_test(series: pd.Series, regression: str = "c") -> ADFResult:
    """Augmented Dickey-Fuller test. H0: unit root (non-stationary)."""
    series = pd.Series(series).dropna()
    res = adfuller(series, regression=regression, autolag="AIC")
    stat, pvalue, lags, nobs, crit, _ = res
    return ADFResult(
        statistic=float(stat),
        pvalue=float(pvalue),
        lags=int(lags),
        nobs=int(nobs),
        crit_1pct=float(crit["1%"]),
        crit_5pct=float(crit["5%"]),
        crit_10pct=float(crit["10%"]),
        is_stationary_5pct=bool(pvalue < 0.05),
    )


# ---------------------------------------------------------------------------
# Engle-Granger
# ---------------------------------------------------------------------------
@dataclass
class EngleGrangerResult:
    alpha: float
    beta: float
    residuals: pd.Series
    coint_stat: float
    coint_pvalue: float
    crit_1pct: float
    crit_5pct: float
    crit_10pct: float
    is_cointegrated_5pct: bool


def engle_granger(y: pd.Series, x: pd.Series) -> EngleGrangerResult:
    """
    Engle-Granger two-step cointegration:
      1. OLS:  y_t = alpha + beta * x_t + eps_t
      2. ADF on residuals.
    """
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    X = sm.add_constant(df["x"])
    ols = sm.OLS(df["y"], X).fit()
    alpha = float(ols.params["const"])
    beta = float(ols.params["x"])
    resid = df["y"] - (alpha + beta * df["x"])

    stat, pvalue, crit = coint(df["y"], df["x"], trend="c", autolag="AIC")
    return EngleGrangerResult(
        alpha=alpha,
        beta=beta,
        residuals=resid,
        coint_stat=float(stat),
        coint_pvalue=float(pvalue),
        crit_1pct=float(crit[0]),
        crit_5pct=float(crit[1]),
        crit_10pct=float(crit[2]),
        is_cointegrated_5pct=bool(pvalue < 0.05),
    )


# ---------------------------------------------------------------------------
# Johansen
# ---------------------------------------------------------------------------
@dataclass
class JohansenResult:
    hedge_ratio: float          # beta such that spread = y - beta*x
    eigenvalues: np.ndarray
    trace_stat: np.ndarray
    trace_crit_5pct: np.ndarray
    is_cointegrated_5pct: bool  # rank >= 1 at 5%


def johansen(y: pd.Series, x: pd.Series, det_order: int = 0, k_ar_diff: int = 1) -> JohansenResult:
    """
    Johansen cointegration on a 2-variable VAR.
    Returns the hedge ratio derived from the first cointegrating vector,
    normalised so that the y-coefficient is 1.
    """
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    res = coint_johansen(df.values, det_order=det_order, k_ar_diff=k_ar_diff)

    # First cointegrating vector. Normalise on y (column 0).
    vec = res.evec[:, 0]
    if abs(vec[0]) < 1e-12:
        beta = float("nan")
    else:
        # spread = y + (vec[1]/vec[0]) * x  ->  hedge ratio = -vec[1]/vec[0]
        beta = float(-vec[1] / vec[0])

    trace_stat = res.lr1
    trace_crit_5pct = res.cvt[:, 1]
    is_coint = bool(trace_stat[0] > trace_crit_5pct[0])

    return JohansenResult(
        hedge_ratio=beta,
        eigenvalues=res.eig,
        trace_stat=trace_stat,
        trace_crit_5pct=trace_crit_5pct,
        is_cointegrated_5pct=is_coint,
    )


# ---------------------------------------------------------------------------
# Mean-reversion diagnostics
# ---------------------------------------------------------------------------
def half_life(spread: pd.Series) -> float:
    """
    Half-life of mean reversion via AR(1):
      delta s_t = lambda * s_{t-1} + eps
      half_life = -ln(2)/lambda
    Returns NaN if not mean reverting.
    """
    s = pd.Series(spread).dropna()
    s_lag = s.shift(1).dropna()
    delta = (s - s.shift(1)).dropna()
    s_lag = s_lag.loc[delta.index]
    X = sm.add_constant(s_lag.values)
    model = sm.OLS(delta.values, X).fit()
    lam = model.params[1]
    if lam >= 0:
        return float("nan")
    return float(-np.log(2) / lam)


def rolling_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """Rolling z-score of the spread."""
    mu = spread.rolling(window).mean()
    sd = spread.rolling(window).std(ddof=1)
    return (spread - mu) / sd


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
@dataclass
class BacktestResult:
    equity: pd.Series
    pnl: pd.Series
    position: pd.Series
    spread: pd.Series
    zscore: pd.Series
    sharpe: float
    max_drawdown: float
    total_return: float
    n_trades: int
    win_rate: float


def backtest_zscore(
    y: pd.Series,
    x: pd.Series,
    beta: float,
    window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 4.0,
) -> BacktestResult:
    """
    Vectorised z-score mean-reversion backtest on the spread s = y - beta*x.

    Position convention:
      z >  entry_z  -> short spread (-1)  (sell y, buy beta*x)
      z < -entry_z  -> long  spread (+1)  (buy y, sell beta*x)
      |z| < exit_z  -> flat
      |z| > stop_z  -> flat (stop out)

    PnL is computed on price changes of the spread, sized to 1 unit of spread.
    """
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    spread = df["y"] - beta * df["x"]
    z = rolling_zscore(spread, window=window)

    pos = pd.Series(0.0, index=df.index)
    current = 0.0
    for t, zt in z.items():
        if np.isnan(zt):
            pos.loc[t] = 0.0
            continue
        if current == 0.0:
            if zt > entry_z:
                current = -1.0
            elif zt < -entry_z:
                current = 1.0
        else:
            if abs(zt) < exit_z or abs(zt) > stop_z:
                current = 0.0
            elif current > 0 and zt > entry_z:
                current = -1.0
            elif current < 0 and zt < -entry_z:
                current = 1.0
        pos.loc[t] = current

    # Trade on next bar to avoid lookahead.
    pos_eff = pos.shift(1).fillna(0.0)
    spread_chg = spread.diff().fillna(0.0)
    pnl = pos_eff * spread_chg
    equity = pnl.cumsum()

    # Trade stats: count flips from non-zero to different non-zero/zero.
    trades = (pos.diff().abs() > 0).sum()

    # Per-trade win rate: segment by position changes.
    seg_id = (pos != pos.shift()).cumsum()
    seg_pnl = pnl.groupby(seg_id).sum()
    seg_pos_first = pos.groupby(seg_id).first()
    realised = seg_pnl[seg_pos_first != 0]
    win_rate = float((realised > 0).mean()) if len(realised) > 0 else 0.0

    daily = pnl
    sharpe = (
        float(np.sqrt(252) * daily.mean() / daily.std(ddof=1))
        if daily.std(ddof=1) > 0
        else 0.0
    )
    running_max = equity.cummax()
    drawdown = equity - running_max
    max_dd = float(drawdown.min())

    return BacktestResult(
        equity=equity,
        pnl=pnl,
        position=pos,
        spread=spread,
        zscore=z,
        sharpe=sharpe,
        max_drawdown=max_dd,
        total_return=float(equity.iloc[-1]) if len(equity) else 0.0,
        n_trades=int(trades),
        win_rate=win_rate,
    )
