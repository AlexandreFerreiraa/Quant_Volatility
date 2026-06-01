"""
Foundational indicators: moving averages, rolling stats, returns.

Conventions used across the whole package:

* Every function takes a list of floats and returns a list of the **same
  length** as the input.
* Positions that cannot yet be computed (the "warmup" period) are ``None``.
* Indexing is causal: ``out[i]`` depends only on ``values[: i + 1]`` - never on
  the future. This is what guarantees the backtester is free of look-ahead bias.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

Series = List[Optional[float]]


def sma(values: Sequence[float], window: int) -> Series:
    """Simple moving average."""
    if window <= 0:
        raise ValueError("window must be > 0")
    out: Series = [None] * len(values)
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= window:
            running -= values[i - window]
        if i >= window - 1:
            out[i] = running / window
    return out


def ema(values: Sequence[float], window: int) -> Series:
    """
    Exponential moving average (Wilder-agnostic, standard 2/(n+1) smoothing).

    Seeded with an SMA over the first ``window`` points so the series is stable
    and reproducible regardless of history length.
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    out: Series = [None] * len(values)
    if len(values) < window:
        return out
    alpha = 2.0 / (window + 1.0)
    seed = sum(values[:window]) / window
    out[window - 1] = seed
    prev = seed
    for i in range(window, len(values)):
        prev = alpha * values[i] + (1.0 - alpha) * prev
        out[i] = prev
    return out


def wilder_ema(values: Sequence[float], window: int) -> Series:
    """
    Wilder's smoothing (RMA), used by ATR/ADX/RSI. alpha = 1/window.

    Seeded with a simple average of the first ``window`` values.
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    out: Series = [None] * len(values)
    if len(values) < window:
        return out
    seed = sum(values[:window]) / window
    out[window - 1] = seed
    prev = seed
    for i in range(window, len(values)):
        prev = (prev * (window - 1) + values[i]) / window
        out[i] = prev
    return out


def rolling_std(values: Sequence[float], window: int, ddof: int = 1) -> Series:
    """Rolling sample standard deviation (population if ddof=0)."""
    if window <= 1:
        raise ValueError("window must be > 1")
    out: Series = [None] * len(values)
    s = 0.0
    s2 = 0.0
    for i, v in enumerate(values):
        s += v
        s2 += v * v
        if i >= window:
            old = values[i - window]
            s -= old
            s2 -= old * old
        if i >= window - 1:
            n = window
            mean = s / n
            var = (s2 - n * mean * mean) / (n - ddof)
            out[i] = math.sqrt(var) if var > 0 else 0.0
    return out


def log_returns(prices: Sequence[float]) -> Series:
    """Per-bar log returns; out[0] is None."""
    out: Series = [None] * len(prices)
    for i in range(1, len(prices)):
        out[i] = math.log(prices[i] / prices[i - 1])
    return out


def pct_returns(prices: Sequence[float]) -> Series:
    out: Series = [None] * len(prices)
    for i in range(1, len(prices)):
        out[i] = prices[i] / prices[i - 1] - 1.0
    return out


def rolling_percentile_rank(values: Sequence[Optional[float]], window: int) -> Series:
    """
    For each i, the percentile rank (in [0, 1]) of ``values[i]`` within the
    trailing ``window`` observations (inclusive). Causal. ``None`` inputs are
    skipped and propagate ``None`` until enough history exists.

    Note: this is a *relative* measure and should not be used alone to detect a
    crisis (a calm, stable market pins to the top of its own range). Pair it
    with ``rolling_median_ratio`` for an absolute volatility-expansion signal.
    """
    if window <= 1:
        raise ValueError("window must be > 1")
    out: Series = [None] * len(values)
    for i in range(len(values)):
        cur = values[i]
        if cur is None:
            continue
        lo = max(0, i - window + 1)
        sample = [v for v in values[lo : i + 1] if v is not None]
        if len(sample) < max(2, window // 2):
            continue
        below = sum(1 for v in sample if v <= cur)
        out[i] = below / len(sample)
    return out


def rolling_median_ratio(values: Sequence[Optional[float]], window: int) -> Series:
    """
    Ratio of each value to the median of the trailing ``window`` (inclusive).

    This is a scale-free **volatility-expansion** measure: ~1.0 means "typical",
    >1 means elevated vs recent norm, <1 means subdued. Robust to the absolute
    level, so it correctly treats a calm-but-stable market as calm (ratio ~ 1)
    rather than as an extreme.
    """
    if window <= 1:
        raise ValueError("window must be > 1")
    out: Series = [None] * len(values)
    for i in range(len(values)):
        cur = values[i]
        if cur is None:
            continue
        lo = max(0, i - window + 1)
        sample = sorted(v for v in values[lo : i + 1] if v is not None)
        if len(sample) < max(2, window // 2):
            continue
        med = _median_sorted(sample)
        if med <= 1e-12:
            out[i] = 1.0  # degenerate (near-zero vol): treat as typical
        else:
            out[i] = cur / med
    return out


def _median_sorted(sorted_vals: Sequence[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
