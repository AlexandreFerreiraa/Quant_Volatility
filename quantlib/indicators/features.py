"""
MarketFeatures: precompute every indicator the strategy & regime detector need,
once, over the full bar series. All series are causal and aligned to len(bars).

Computing features in one place (rather than re-deriving them inside the hot
loop) keeps the backtest O(N) and removes any chance of inconsistent windows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from ..core.config import StrategyConfig
from ..core.types import Bar
from .core import Series, ema, rolling_percentile_rank, rolling_median_ratio
from .oscillators import bollinger_zscore, rsi
from .trend import adx, donchian
from .volatility import atr, realized_volatility


@dataclass
class MarketFeatures:
    timestamps: List[object]
    open: List[float]
    high: List[float]
    low: List[float]
    close: List[float]
    volume: List[float]

    ema_fast: Series
    ema_slow: Series
    atr: Series
    realized_vol: Series
    vol_percentile: Series
    vol_ratio: Series
    adx: Series
    plus_di: Series
    minus_di: Series
    donchian_up: Series
    donchian_lo: Series
    donchian_mid: Series
    rsi: Series
    zscore: Series
    bb_mid: Series
    bb_up: Series
    bb_lo: Series

    def __len__(self) -> int:
        return len(self.close)

    @classmethod
    def from_bars(cls, bars: Sequence[Bar], cfg: StrategyConfig) -> "MarketFeatures":
        ts = [b.timestamp for b in bars]
        o = [b.open for b in bars]
        h = [b.high for b in bars]
        low = [b.low for b in bars]
        c = [b.close for b in bars]
        v = [b.volume for b in bars]

        rvol = realized_volatility(c, cfg.realized_vol_window, cfg.periods_per_year)
        vol_pct = rolling_percentile_rank(rvol, cfg.vol_lookback)
        vol_rat = rolling_median_ratio(rvol, cfg.vol_lookback)
        adx_s, pdi, mdi = adx(h, low, c, cfg.adx_window)
        dc_up, dc_lo, dc_mid = donchian(h, low, cfg.donchian_window)
        z, bb_mid, bb_up, bb_lo = bollinger_zscore(c, cfg.bb_window)

        return cls(
            timestamps=ts, open=o, high=h, low=low, close=c, volume=v,
            ema_fast=ema(c, cfg.ema_fast),
            ema_slow=ema(c, cfg.ema_slow),
            atr=atr(h, low, c, cfg.atr_window),
            realized_vol=rvol,
            vol_percentile=vol_pct,
            vol_ratio=vol_rat,
            adx=adx_s, plus_di=pdi, minus_di=mdi,
            donchian_up=dc_up, donchian_lo=dc_lo, donchian_mid=dc_mid,
            rsi=rsi(c, cfg.rsi_window),
            zscore=z, bb_mid=bb_mid, bb_up=bb_up, bb_lo=bb_lo,
        )

    def is_ready(self, i: int) -> bool:
        """True once the slowest indicator has enough history at bar ``i``."""
        return (
            self.ema_slow[i] is not None
            and self.atr[i] is not None
            and self.adx[i] is not None
            and self.realized_vol[i] is not None
            and self.vol_ratio[i] is not None
            and self.zscore[i] is not None
        )
