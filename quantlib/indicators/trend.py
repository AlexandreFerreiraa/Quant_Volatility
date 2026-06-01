"""Trend-strength indicators: ADX (+DI/-DI) and Donchian channel."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .core import Series, wilder_ema
from .volatility import true_range


def directional_movement(
    high: Sequence[float], low: Sequence[float]
) -> Tuple[List[float], List[float]]:
    """Compute +DM and -DM series (length n; index 0 = 0)."""
    n = len(high)
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        if up > down and up > 0:
            plus_dm[i] = up
        if down > up and down > 0:
            minus_dm[i] = down
    return plus_dm, minus_dm


def adx(
    high: Sequence[float], low: Sequence[float], close: Sequence[float], window: int = 14
) -> Tuple[Series, Series, Series]:
    """
    Average Directional Index with +DI and -DI.

    Returns ``(adx, plus_di, minus_di)``, each aligned to input length with
    ``None`` warmup. ADX in [0, 100]; > ~25 conventionally indicates a trend.
    """
    n = len(close)
    plus_dm, minus_dm = directional_movement(high, low)
    tr = [v if v is not None else 0.0 for v in true_range(high, low, close)]

    atr_s = wilder_ema(tr, window)
    plus_dm_s = wilder_ema(plus_dm, window)
    minus_dm_s = wilder_ema(minus_dm, window)

    plus_di: Series = [None] * n
    minus_di: Series = [None] * n
    dx: List[Optional[float]] = [None] * n

    for i in range(n):
        a = atr_s[i]
        if a is None or a == 0:
            continue
        pdi = 100.0 * (plus_dm_s[i] / a) if plus_dm_s[i] is not None else None
        mdi = 100.0 * (minus_dm_s[i] / a) if minus_dm_s[i] is not None else None
        plus_di[i] = pdi
        minus_di[i] = mdi
        if pdi is not None and mdi is not None:
            denom = pdi + mdi
            dx[i] = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0

    # ADX = Wilder smoothing of DX. Build a contiguous DX list (0 during warmup)
    # then null out the warmup region of the result.
    dx_clean = [v if v is not None else 0.0 for v in dx]
    first_dx = next((i for i, v in enumerate(dx) if v is not None), None)
    adx_series: Series = [None] * n
    if first_dx is not None:
        smoothed = wilder_ema(dx_clean[first_dx:], window)
        for j, v in enumerate(smoothed):
            adx_series[first_dx + j] = v
    return adx_series, plus_di, minus_di


def donchian(
    high: Sequence[float], low: Sequence[float], window: int = 20
) -> Tuple[Series, Series, Series]:
    """
    Donchian channel: ``(upper, lower, mid)`` over the trailing ``window`` bars.

    To avoid look-ahead the band at bar ``i`` uses bars ``[i-window+1, i]``.
    For breakout *signals* the caller should compare price against the band
    computed on the **prior** bar (the engine handles that via lag).
    """
    n = len(high)
    upper: Series = [None] * n
    lower: Series = [None] * n
    mid: Series = [None] * n
    for i in range(n):
        if i >= window - 1:
            lo = i - window + 1
            hi_val = max(high[lo : i + 1])
            lo_val = min(low[lo : i + 1])
            upper[i] = hi_val
            lower[i] = lo_val
            mid[i] = 0.5 * (hi_val + lo_val)
    return upper, lower, mid
