"""
Data loading & synthetic generation for Brent / Gasoil cointegration app.
"""
from __future__ import annotations

import io
from typing import Optional

import numpy as np
import pandas as pd

# 1 metric tonne of gasoil ~ 7.45 barrels (industry convention)
MT_TO_BBL = 7.45


def gasoil_mt_to_bbl(price_mt: pd.Series) -> pd.Series:
    """Convert Gasoil price in USD/mt to USD/bbl."""
    return price_mt / MT_TO_BBL


def load_csv(file_or_buffer) -> pd.DataFrame:
    """
    Load a CSV expected to have columns: Date, Brent, Gasoil.
    - Date: parseable to datetime, used as index
    - Brent: USD/bbl
    - Gasoil: USD/mt (will be converted) OR USD/bbl if column 'Gasoil_bbl' exists
    """
    df = pd.read_csv(file_or_buffer)
    cols = {c.lower(): c for c in df.columns}
    if "date" not in cols:
        raise ValueError("CSV must include a 'Date' column.")
    df[cols["date"]] = pd.to_datetime(df[cols["date"]])
    df = df.set_index(cols["date"]).sort_index()

    out = pd.DataFrame(index=df.index)
    if "brent" in cols:
        out["Brent"] = df[cols["brent"]].astype(float)
    else:
        raise ValueError("CSV must include a 'Brent' column (USD/bbl).")

    if "gasoil_bbl" in cols:
        out["Gasoil_bbl"] = df[cols["gasoil_bbl"]].astype(float)
        out["Gasoil_mt"] = out["Gasoil_bbl"] * MT_TO_BBL
    elif "gasoil" in cols:
        out["Gasoil_mt"] = df[cols["gasoil"]].astype(float)
        out["Gasoil_bbl"] = gasoil_mt_to_bbl(out["Gasoil_mt"])
    else:
        raise ValueError("CSV must include a 'Gasoil' (USD/mt) or 'Gasoil_bbl' column.")

    return out.dropna()


def generate_synthetic(
    n: int = 1500,
    start: str = "2019-01-01",
    seed: int = 42,
    true_beta: float = 1.15,
    true_alpha: float = 4.0,
    spread_halflife: float = 12.0,
    spread_vol: float = 0.6,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic Brent + Gasoil dataset that is cointegrated.

    Brent: random walk drifting around USD 70/bbl.
    Gasoil_bbl = alpha + beta * Brent + spread, where spread is an OU process
    (mean-reverting) -> the pair is cointegrated by construction.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)

    # Brent random walk around 70 with mild drift.
    brent_returns = rng.normal(0.0001, 0.018, size=n)
    brent = 70.0 * np.exp(np.cumsum(brent_returns))

    # OU spread
    theta = np.log(2) / spread_halflife
    sigma = spread_vol
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t - 1] - theta * spread[t - 1] + sigma * rng.normal()

    gasoil_bbl = true_alpha + true_beta * brent + spread
    gasoil_mt = gasoil_bbl * MT_TO_BBL

    df = pd.DataFrame(
        {
            "Brent": brent,
            "Gasoil_bbl": gasoil_bbl,
            "Gasoil_mt": gasoil_mt,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf)
    return buf.getvalue().encode("utf-8")
