"""Oscillators / mean-reversion indicators: RSI and Bollinger z-score."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .core import Series, sma, rolling_std, wilder_ema


def rsi(close: Sequence[float], window: int = 14) -> Series:
    """Relative Strength Index (Wilder), in [0, 100]."""
    n = len(close)
    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        chg = close[i] - close[i - 1]
        if chg > 0:
            gains[i] = chg
        else:
            losses[i] = -chg

    # Wilder smoothing of gains/losses (skip the synthetic index 0).
    avg_gain = wilder_ema(gains[1:], window)
    avg_loss = wilder_ema(losses[1:], window)

    out: Series = [None] * n
    for j in range(len(avg_gain)):
        g = avg_gain[j]
        l = avg_loss[j]
        if g is None or l is None:
            continue
        i = j + 1  # shift back to original index
        if l == 0:
            out[i] = 100.0
        else:
            rs = g / l
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def bollinger_zscore(
    close: Sequence[float], window: int = 20
) -> Tuple[Series, Series, Series, Series]:
    """
    Bollinger components and the standardized distance from the mean.

    Returns ``(zscore, mid, upper, lower)`` where ``zscore = (price - mid) / std``
    and the bands are at +/- 2 std. The z-score is the core mean-reversion signal:
    strongly negative = oversold (buy), strongly positive = overbought (sell).
    """
    mid = sma(close, window)
    std = rolling_std(close, window, ddof=1)
    n = len(close)
    z: Series = [None] * n
    upper: Series = [None] * n
    lower: Series = [None] * n
    for i in range(n):
        m = mid[i]
        s = std[i]
        if m is None or s is None:
            continue
        upper[i] = m + 2.0 * s
        lower[i] = m - 2.0 * s
        z[i] = (close[i] - m) / s if s > 0 else 0.0
    return z, mid, upper, lower
