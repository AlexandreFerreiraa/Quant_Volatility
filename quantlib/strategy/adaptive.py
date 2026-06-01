"""
AdaptiveVolatilityStrategy
==========================

A single, well-defined strategy that *changes its playbook based on the
prevailing market regime* - which is exactly what is required to survive
markets that swing between calm trends, choppy ranges, and violent crises.

Decision structure
-------------------
* **CRISIS** (extreme realized vol) always wins: be flat. Capital preservation
  dominates; edges are unreliable and tail risk is huge.
* **When flat** -> look for an entry using the *current* regime:
    - **TREND**: trade with the trend (fast EMA vs slow EMA, optionally confirmed
      by a breakout of the prior Donchian channel).
    - **RANGE**: fade extremes (Bollinger z-score beyond a band, RSI confirming).
    - **NEUTRAL**: stand aside.
* **When in a position** -> manage it using the playbook that *opened* it
  (``position.tag``), NOT the instantaneous regime. This prevents a transient
  regime flip from prematurely ejecting a good trade:
    - trend trades exit on a trend flip (EMA cross);
    - range trades exit on mean reversion (|z| small) or a flip to the opposite
      extreme.
  The ATR/chandelier stop in the engine is the always-on disaster backstop.

Conviction (``strength`` in [0, 1]) feeds position sizing downstream.
All reads are causal.
"""
from __future__ import annotations

from ..core.config import StrategyConfig
from ..core.types import Action, Position, Regime, Side, Signal
from ..indicators.features import MarketFeatures
from ..regime.detector import RegimeState
from .base import Strategy


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


class AdaptiveVolatilityStrategy(Strategy):
    name = "AdaptiveVolatilityRegime"

    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    def decide(self, feat: MarketFeatures, i: int, regime: RegimeState, position: Position) -> Signal:
        if not feat.is_ready(i):
            return self._maintain(position, regime, "warmup: indicators not ready")

        # Crisis risk-off overrides everything.
        if regime.regime.is_crisis:
            if position.is_open:
                return Signal(Action.CLOSE, Side.FLAT, 1.0, regime.regime,
                              f"CRISIS risk-off (vol pct={_fmt(regime.vol_percentile)})")
            return self._maintain(position, regime, "CRISIS: stay flat")

        if position.is_open:
            return self._manage_open(feat, i, regime, position)
        return self._seek_entry(feat, i, regime, position)

    # ------------------------------------------------------------------ #
    # Entries (only evaluated when flat) - keyed on the CURRENT regime.
    # ------------------------------------------------------------------ #
    def _seek_entry(self, feat: MarketFeatures, i: int, regime: RegimeState, position: Position) -> Signal:
        if regime.regime.is_trending:
            return self._trend_entry(feat, i, regime, position)
        if regime.regime.is_ranging:
            return self._range_entry(feat, i, regime, position)
        return self._maintain(position, regime, "NEUTRAL: no new entries")

    def _trend_entry(self, feat: MarketFeatures, i: int, regime: RegimeState, position: Position) -> Signal:
        cfg = self.cfg
        ef, es, close = feat.ema_fast[i], feat.ema_slow[i], feat.close[i]
        direction = 1 if ef > es else (-1 if ef < es else 0)
        if direction == 0:
            return self._maintain(position, regime, "trend: flat EMAs")

        # Optional breakout confirmation using the PRIOR bar's Donchian band.
        up_break = dn_break = True
        if cfg.trend_confirm_donchian and i >= 1:
            du, dl = feat.donchian_up[i - 1], feat.donchian_lo[i - 1]
            up_break = du is None or close >= du
            dn_break = dl is None or close <= dl

        # Trend-slope filter: the slow EMA must have moved at least
        # ``trend_min_slope_atr`` ATRs over the lookback, in the trade
        # direction. This is scale-free (ATR adapts to the instrument) and is
        # the single most effective filter against whipsaw losses in choppy,
        # non-trending markets where the fast/slow EMAs cross on noise.
        slope_ok_up = slope_ok_dn = False
        j = i - cfg.trend_slope_lookback
        atr_v = feat.atr[i]
        if j >= 0 and feat.ema_slow[j] is not None and es is not None and atr_v and atr_v > 0:
            slope_atrs = (es - feat.ema_slow[j]) / atr_v
            slope_ok_up = slope_atrs >= cfg.trend_min_slope_atr
            slope_ok_dn = slope_atrs <= -cfg.trend_min_slope_atr

        adx_val = regime.adx or 0.0
        adx_score = _clamp01((adx_val - cfg.adx_trend_min) / max(1e-9, (50.0 - cfg.adx_trend_min)))
        sep = abs(ef - es) / close if close > 0 else 0.0
        strength = _clamp01(0.5 + 0.3 * adx_score + 0.2 * _clamp01(sep / 0.03))

        if direction > 0 and up_break and slope_ok_up:
            return Signal(Action.BUY, Side.LONG, strength, regime.regime,
                          f"trend-follow long (ADX={_fmt(adx_val)})")
        if direction < 0 and dn_break and slope_ok_dn:
            return Signal(Action.SELL, Side.SHORT, strength, regime.regime,
                          f"trend-follow short (ADX={_fmt(adx_val)})")
        return self._maintain(position, regime, "trend: unconfirmed (slope/breakout filter)")

    def _range_entry(self, feat: MarketFeatures, i: int, regime: RegimeState, position: Position) -> Signal:
        cfg = self.cfg
        z, r = feat.zscore[i], feat.rsi[i]
        if z is None:
            return self._maintain(position, regime, "range: zscore not ready")
        strength = _clamp01((abs(z) - cfg.mr_entry_z) / max(1e-9, cfg.mr_entry_z) * 0.5 + 0.5)
        oversold = r is None or r <= cfg.rsi_oversold
        overbought = r is None or r >= cfg.rsi_overbought
        if z <= -cfg.mr_entry_z and oversold:
            return Signal(Action.BUY, Side.LONG, strength, regime.regime,
                          f"mean-revert long: oversold (z={_fmt(z)}, RSI={_fmt(r)})")
        if z >= cfg.mr_entry_z and overbought:
            return Signal(Action.SELL, Side.SHORT, strength, regime.regime,
                          f"mean-revert short: overbought (z={_fmt(z)}, RSI={_fmt(r)})")
        return self._maintain(position, regime, "range: no extreme")

    # ------------------------------------------------------------------ #
    # Position management (when in a trade) - keyed on the OPENING playbook.
    # ------------------------------------------------------------------ #
    def _manage_open(self, feat: MarketFeatures, i: int, regime: RegimeState, position: Position) -> Signal:
        tag = position.tag or ("trend" if regime.regime.is_trending else "range")
        if tag == "trend":
            ef, es = feat.ema_fast[i], feat.ema_slow[i]
            direction = 1 if ef > es else (-1 if ef < es else 0)
            if position.side is Side.LONG and direction < 0:
                return Signal(Action.CLOSE, Side.FLAT, 0.8, regime.regime, "trend flip: exit long")
            if position.side is Side.SHORT and direction > 0:
                return Signal(Action.CLOSE, Side.FLAT, 0.8, regime.regime, "trend flip: exit short")
            return self._maintain(position, regime, "trend: ride position")

        # range-managed position
        z = feat.zscore[i]
        if z is not None:
            if abs(z) <= self.cfg.mr_exit_z:
                return Signal(Action.CLOSE, Side.FLAT, 0.6, regime.regime,
                              f"mean-revert exit: reverted (z={_fmt(z)})")
            # Reverted past the opposite extreme -> thesis invalidated, exit.
            if position.side is Side.LONG and z >= self.cfg.mr_entry_z:
                return Signal(Action.CLOSE, Side.FLAT, 0.6, regime.regime, "mean-revert: flipped extreme, exit long")
            if position.side is Side.SHORT and z <= -self.cfg.mr_entry_z:
                return Signal(Action.CLOSE, Side.FLAT, 0.6, regime.regime, "mean-revert: flipped extreme, exit short")
        return self._maintain(position, regime, "range: hold for reversion")


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"
