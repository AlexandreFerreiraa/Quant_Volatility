"""
Volatility-regime detector.

The market is classified along two independent axes and combined into a single
``Regime`` label that the strategy uses to pick its playbook:

* **Trend axis** (from ADX):
    - ADX >= ``adx_trend_min``        -> TREND
    - ADX <= ``adx_range_max``        -> RANGE
    - in between                      -> NEUTRAL (ambiguous, stand aside)

* **Volatility axis** (from the *expansion ratio* = realized vol / its rolling
  median - a scale-free measure of how stretched current volatility is):
    - ratio <= ``vol_calm_ratio``     -> CALM
    - ratio <  ``vol_stressed_ratio`` -> NORMAL
    - ratio <  ``vol_crisis_ratio``   -> STRESSED
    - ratio >= ``vol_crisis_ratio``   -> CRISIS

CRISIS volatility overrides everything and maps to ``Regime.CRISIS`` (risk-off),
because in the fattest-tail environments both trend and mean-reversion edges
break down and survival (capital preservation) dominates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from ..core.config import StrategyConfig
from ..core.types import Regime, VolBucket
from ..indicators.features import MarketFeatures


@dataclass
class RegimeState:
    """Full diagnostic snapshot of the regime decision at one bar."""

    regime: Regime
    vol_bucket: VolBucket
    trend_label: str          # "TREND" | "RANGE" | "NEUTRAL"
    adx: Optional[float]
    realized_vol: Optional[float]
    vol_percentile: Optional[float]
    vol_ratio: Optional[float]
    trend_direction: int       # +1 up, -1 down, 0 none (from DI / EMA)


class VolatilityRegimeDetector:
    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg

    # -- volatility axis --------------------------------------------- #
    def _vol_bucket(self, ratio: Optional[float]) -> VolBucket:
        cfg = self.cfg
        if ratio is None:
            return VolBucket.NORMAL
        if ratio >= cfg.vol_crisis_ratio:
            return VolBucket.CRISIS
        if ratio >= cfg.vol_stressed_ratio:
            return VolBucket.STRESSED
        if ratio <= cfg.vol_calm_ratio:
            return VolBucket.CALM
        return VolBucket.NORMAL

    # -- trend axis -------------------------------------------------- #
    def _trend_label(self, adx_val: Optional[float]) -> str:
        cfg = self.cfg
        if adx_val is None:
            return "NEUTRAL"
        if adx_val >= cfg.adx_trend_min:
            return "TREND"
        if adx_val <= cfg.adx_range_max:
            return "RANGE"
        return "NEUTRAL"

    @staticmethod
    def _trend_direction(feat: MarketFeatures, i: int) -> int:
        pdi, mdi = feat.plus_di[i], feat.minus_di[i]
        if pdi is not None and mdi is not None and pdi != mdi:
            return 1 if pdi > mdi else -1
        ef, es = feat.ema_fast[i], feat.ema_slow[i]
        if ef is not None and es is not None and ef != es:
            return 1 if ef > es else -1
        return 0

    # -- combine ----------------------------------------------------- #
    def classify(self, feat: MarketFeatures, i: int) -> RegimeState:
        adx_val = feat.adx[i]
        rvol = feat.realized_vol[i]
        pct = feat.vol_percentile[i]
        ratio = feat.vol_ratio[i]
        bucket = self._vol_bucket(ratio)
        trend = self._trend_label(adx_val)
        direction = self._trend_direction(feat, i)

        if bucket is VolBucket.CRISIS:
            regime = Regime.CRISIS
        elif trend == "TREND":
            regime = {
                VolBucket.CALM: Regime.TREND_CALM,
                VolBucket.NORMAL: Regime.TREND_NORMAL,
                VolBucket.STRESSED: Regime.TREND_STRESSED,
            }[bucket]
        elif trend == "RANGE":
            regime = {
                VolBucket.CALM: Regime.RANGE_CALM,
                VolBucket.NORMAL: Regime.RANGE_NORMAL,
                VolBucket.STRESSED: Regime.RANGE_STRESSED,
            }[bucket]
        else:
            regime = Regime.NEUTRAL

        return RegimeState(
            regime=regime,
            vol_bucket=bucket,
            trend_label=trend,
            adx=adx_val,
            realized_vol=rvol,
            vol_percentile=pct,
            vol_ratio=ratio,
            trend_direction=direction,
        )

    def classify_series(self, feat: MarketFeatures) -> List[Optional[RegimeState]]:
        out: List[Optional[RegimeState]] = [None] * len(feat)
        for i in range(len(feat)):
            if feat.is_ready(i):
                out[i] = self.classify(feat, i)
        return out
