"""
Core domain types shared across the whole system.

These are deliberately small, immutable-ish value objects built on
``dataclasses`` so they are easy to reason about, serialize, and test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Side(str, Enum):
    """Direction of a position or order."""

    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"

    @property
    def sign(self) -> int:
        if self is Side.LONG:
            return 1
        if self is Side.SHORT:
            return -1
        return 0


class Action(str, Enum):
    """Discrete trading decision emitted by a strategy / risk layer."""

    BUY = "BUY"            # open or increase a long
    SELL = "SELL"          # open or increase a short
    CLOSE = "CLOSE"        # flatten an existing position
    HOLD = "HOLD"          # do nothing
    REBALANCE = "REBALANCE"  # adjust size of existing position


class Regime(str, Enum):
    """Combined market regime label (trend axis x volatility axis)."""

    TREND_CALM = "TREND_CALM"
    TREND_NORMAL = "TREND_NORMAL"
    TREND_STRESSED = "TREND_STRESSED"
    RANGE_CALM = "RANGE_CALM"
    RANGE_NORMAL = "RANGE_NORMAL"
    RANGE_STRESSED = "RANGE_STRESSED"
    NEUTRAL = "NEUTRAL"
    CRISIS = "CRISIS"      # extreme volatility -> risk-off, overrides everything

    @property
    def is_trending(self) -> bool:
        return self in (Regime.TREND_CALM, Regime.TREND_NORMAL, Regime.TREND_STRESSED)

    @property
    def is_ranging(self) -> bool:
        return self in (Regime.RANGE_CALM, Regime.RANGE_NORMAL, Regime.RANGE_STRESSED)

    @property
    def is_crisis(self) -> bool:
        return self is Regime.CRISIS


class VolBucket(str, Enum):
    """Volatility level bucket derived from realized-vol percentile."""

    CALM = "CALM"
    NORMAL = "NORMAL"
    STRESSED = "STRESSED"
    CRISIS = "CRISIS"


@dataclass(frozen=True)
class Bar:
    """A single OHLCV market data bar."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def __post_init__(self) -> None:
        # Basic structural validation - guards against corrupt real-world feeds.
        if not (self.low <= self.open <= self.high):
            raise ValueError(
                f"Bar @ {self.timestamp}: open {self.open} outside [low {self.low}, high {self.high}]"
            )
        if not (self.low <= self.close <= self.high):
            raise ValueError(
                f"Bar @ {self.timestamp}: close {self.close} outside [low {self.low}, high {self.high}]"
            )
        if self.low <= 0 or self.high <= 0:
            raise ValueError(f"Bar @ {self.timestamp}: non-positive price")


@dataclass
class Signal:
    """Raw directional intent emitted by a strategy before risk sizing."""

    action: Action
    target_side: Side
    # strength in [0, 1] - confidence / conviction used for sizing & ranking
    strength: float
    regime: Regime
    reason: str = ""

    def __post_init__(self) -> None:
        self.strength = max(0.0, min(1.0, self.strength))


@dataclass
class Order:
    """An order to be sent to a broker. Quantity is always positive; side gives direction."""

    timestamp: datetime
    side: Side
    quantity: float
    # Reference price the decision was based on (e.g. last close). Execution
    # price may differ due to slippage / next-bar fill.
    reference_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    reason: str = ""

    @property
    def signed_quantity(self) -> float:
        return self.side.sign * self.quantity


@dataclass
class Position:
    """Current open position state."""

    side: Side = Side.FLAT
    quantity: float = 0.0          # always >= 0
    avg_price: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    opened_at: Optional[datetime] = None
    bars_held: int = 0
    # Playbook that opened this position ("trend" | "range" | ""). Keeps exit
    # logic consistent even if the detected regime flips mid-trade.
    tag: str = ""
    # Most favorable price reached since entry (peak for longs, trough for
    # shorts). Drives the chandelier trailing stop.
    extreme_price: Optional[float] = None

    @property
    def is_open(self) -> bool:
        return self.side is not Side.FLAT and self.quantity > 0

    @property
    def signed_quantity(self) -> float:
        return self.side.sign * self.quantity

    def market_value(self, price: float) -> float:
        return self.signed_quantity * price

    def unrealized_pnl(self, price: float) -> float:
        if not self.is_open:
            return 0.0
        return self.side.sign * (price - self.avg_price) * self.quantity


@dataclass
class Trade:
    """A completed (round-trip) trade, recorded when a position is closed/reduced."""

    side: Side
    quantity: float
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    pnl: float
    return_pct: float
    bars_held: int
    commission: float = 0.0
    exit_reason: str = ""

    @property
    def is_win(self) -> bool:
        return self.pnl > 0
