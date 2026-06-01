"""
Strategy / system configuration.

All tunable parameters live here in a single dataclass so they can be
version-controlled, serialized to JSON, and overridden per market/asset.
Defaults are sensible starting points for a daily-bar equity/crypto/FX
strategy; tune them per instrument with the backtester before going live.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class StrategyConfig:
    # ------------------------------------------------------------------ #
    # Annualization
    # ------------------------------------------------------------------ #
    # Number of bars per year. 252 = trading days, 365 = daily crypto,
    # 252*6.5*60 ~ intraday minute bars, etc.
    periods_per_year: int = 252

    # ------------------------------------------------------------------ #
    # Indicator windows
    # ------------------------------------------------------------------ #
    ema_fast: int = 20
    ema_slow: int = 50
    atr_window: int = 14
    adx_window: int = 14
    rsi_window: int = 14
    bb_window: int = 20            # Bollinger / z-score window
    realized_vol_window: int = 20  # short window for current realized vol
    vol_lookback: int = 120        # long window for vol-percentile ranking
    donchian_window: int = 20

    # ------------------------------------------------------------------ #
    # Regime thresholds
    # ------------------------------------------------------------------ #
    adx_trend_min: float = 25.0    # ADX above -> trending
    adx_range_max: float = 20.0    # ADX below -> ranging (between = neutral)
    # Volatility axis = expansion ratio (current realized vol / its rolling
    # median). Scale-free, so it flags genuine vol spikes rather than a calm
    # market that is merely at the top of its own (tiny) range.
    vol_calm_ratio: float = 0.80      # ratio <= -> CALM
    vol_stressed_ratio: float = 1.50  # ratio >= -> STRESSED
    vol_crisis_ratio: float = 2.20    # ratio >= -> CRISIS (risk-off)

    # ------------------------------------------------------------------ #
    # Trend-following entry/exit
    # ------------------------------------------------------------------ #
    trend_confirm_donchian: bool = True  # require breakout confirmation
    trend_slope_lookback: int = 10       # bars over which the slow EMA must slope
    trend_min_slope_atr: float = 0.75    # slow EMA must move >= this many ATRs over the lookback

    # ------------------------------------------------------------------ #
    # Mean-reversion (range) entry/exit
    # ------------------------------------------------------------------ #
    mr_entry_z: float = 2.0        # enter when |zscore| >= this
    mr_exit_z: float = 0.5         # exit when |zscore| <= this
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0

    # ------------------------------------------------------------------ #
    # Risk management
    # ------------------------------------------------------------------ #
    target_annual_vol: float = 0.15    # volatility-targeting objective
    max_leverage: float = 1.0          # cap on gross exposure / equity
    risk_per_trade: float = 0.02       # fraction of equity risked to stop (the "2% rule")
    atr_stop_mult: float = 3.0         # initial stop distance = mult * ATR
    atr_trail_mult: float = 3.5        # chandelier trail distance from extreme price
    atr_take_profit_mult: float = 0.0  # take-profit distance = mult * ATR (0 disables; let winners run)
    trailing_stop: bool = True         # ratchet stop in the trade's favor (chandelier)
    max_drawdown_halt: float = 0.25    # halt new entries if DD exceeds this
    crisis_exposure: float = 0.0       # exposure multiplier while in CRISIS regime
    min_strength: float = 0.10         # ignore signals weaker than this

    # ------------------------------------------------------------------ #
    # Execution / costs (realistic frictions)
    # ------------------------------------------------------------------ #
    commission_bps: float = 1.0    # per-side commission in basis points of notional
    slippage_bps: float = 2.0      # per-side slippage in basis points
    initial_capital: float = 100_000.0

    # ------------------------------------------------------------------ #
    # Serialization helpers
    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StrategyConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path: str) -> "StrategyConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def validate(self) -> None:
        """Fail fast on obviously broken configuration."""
        errors = []
        if self.ema_fast >= self.ema_slow:
            errors.append("ema_fast must be < ema_slow")
        if not (0 < self.vol_calm_ratio < self.vol_stressed_ratio < self.vol_crisis_ratio):
            errors.append("vol ratio thresholds must satisfy 0 < calm < stressed < crisis")
        if self.adx_range_max > self.adx_trend_min:
            errors.append("adx_range_max must be <= adx_trend_min")
        if self.target_annual_vol <= 0:
            errors.append("target_annual_vol must be > 0")
        if not (0 < self.risk_per_trade < 1):
            errors.append("risk_per_trade must be in (0, 1)")
        if self.max_leverage <= 0:
            errors.append("max_leverage must be > 0")
        if self.atr_stop_mult <= 0:
            errors.append("atr_stop_mult must be > 0")
        if self.atr_trail_mult <= 0:
            errors.append("atr_trail_mult must be > 0")
        if self.initial_capital <= 0:
            errors.append("initial_capital must be > 0")
        if errors:
            raise ValueError("Invalid StrategyConfig: " + "; ".join(errors))
