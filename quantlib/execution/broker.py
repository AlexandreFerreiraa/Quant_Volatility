"""
Broker abstraction + a realistic paper/simulation broker.

``PaperBroker`` models the two frictions that matter most in real trading:

* **Commission** - charged per side as ``commission_bps`` of traded notional.
* **Slippage** - the fill price is worse than the reference by ``slippage_bps``
  (you buy a touch higher, sell a touch lower).

Fills happen at the *next bar's open* (the engine enforces this), which removes
the single most common backtest mistake: filling at the same close you used to
make the decision (look-ahead).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..core.config import StrategyConfig
from ..core.types import Side


@dataclass
class Fill:
    side: Side
    quantity: float
    price: float          # slippage-adjusted execution price
    commission: float


class Broker(ABC):
    @abstractmethod
    def execute(self, side: Side, quantity: float, reference_price: float) -> Fill:
        raise NotImplementedError


class PaperBroker(Broker):
    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg
        self.slippage = cfg.slippage_bps / 10_000.0
        self.commission_rate = cfg.commission_bps / 10_000.0

    def execute(self, side: Side, quantity: float, reference_price: float) -> Fill:
        if quantity <= 0 or side is Side.FLAT:
            return Fill(side, 0.0, reference_price, 0.0)
        # Adverse slippage: buys fill higher, sells fill lower.
        if side is Side.LONG:
            price = reference_price * (1.0 + self.slippage)
        else:
            price = reference_price * (1.0 - self.slippage)
        notional = price * quantity
        commission = notional * self.commission_rate
        return Fill(side=side, quantity=quantity, price=price, commission=commission)
