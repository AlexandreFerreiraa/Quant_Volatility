"""Volatility indicators: True Range / ATR and annualized realized volatility."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .core import Series, log_returns, rolling_std, wilder_ema


def true_range(high: Sequence[float], low: Sequence[float], close: Sequence[float]) -> Series:
    """True Range. out[0] = high-low (no previous close available)."""
    n = len(close)
    out: Series = [None] * n
    if n == 0:
        return out
    out[0] = high[0] - low[0]
    for i in range(1, n):
        pc = close[i - 1]
        out[i] = max(high[i] - low[i], abs(high[i] - pc), abs(low[i] - pc))
    return out


def atr(high: Sequence[float], low: Sequence[float], close: Sequence[float], window: int = 14) -> Series:
    """Average True Range via Wilder smoothing (the canonical ATR)."""
    tr = true_range(high, low, close)
    # tr has no None except possibly none; feed Wilder smoothing.
    tr_clean = [v if v is not None else 0.0 for v in tr]
    return wilder_ema(tr_clean, window)


def realized_volatility(
    close: Sequence[float], window: int = 20, periods_per_year: int = 252
) -> Series:
    """
    Annualized realized volatility from log returns.

    out[i] = std(log_returns[i-window+1 .. i]) * sqrt(periods_per_year)
    """
    rets = log_returns(close)
    # Replace leading None with 0 for the rolling window machinery, but keep
    # the first `window` outputs as None (warmup) by construction.
    r = [v if v is not None else 0.0 for v in rets]
    std = rolling_std(r, window, ddof=1)
    ann = math.sqrt(periods_per_year)
    out: Series = [None] * len(close)
    # First valid rolling_std is at index window-1, but that window includes the
    # synthetic 0 at index 0; shift validity to window to be safe.
    for i in range(len(close)):
        if i >= window and std[i] is not None:
            out[i] = std[i] * ann
    return out


def parkinson_volatility(
    high: Sequence[float], low: Sequence[float], window: int = 20, periods_per_year: int = 252
) -> Series:
    """
    Parkinson high-low range volatility estimator (annualized). More efficient
    than close-to-close in many markets; uses intrabar range information.
    """
    n = len(high)
    factor = 1.0 / (4.0 * math.log(2.0))
    hl2: List[float] = [0.0] * n
    for i in range(n):
        if high[i] > 0 and low[i] > 0:
            lr = math.log(high[i] / low[i])
            hl2[i] = factor * lr * lr
    out: Series = [None] * n
    running = 0.0
    for i in range(n):
        running += hl2[i]
        if i >= window:
            running -= hl2[i - window]
        if i >= window - 1:
            out[i] = math.sqrt(running / window) * math.sqrt(periods_per_year)
    return out
