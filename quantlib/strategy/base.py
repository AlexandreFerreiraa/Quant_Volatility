"""Strategy interface.

A strategy is a pure function of (features, index, regime, current position) ->
``Signal``. It expresses the *desired exposure* (``target_side``) and conviction
(``strength``); it does NOT size positions or place orders - that separation of
concerns lives in the risk manager and execution engine.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.types import Action, Position, Side, Signal
from ..indicators.features import MarketFeatures
from ..regime.detector import RegimeState


class Strategy(ABC):
    name: str = "Strategy"

    @abstractmethod
    def decide(
        self,
        feat: MarketFeatures,
        i: int,
        regime: RegimeState,
        position: Position,
    ) -> Signal:
        """Return the desired exposure for the *next* bar given info up to bar i."""
        raise NotImplementedError

    @staticmethod
    def _maintain(position: Position, regime: RegimeState, reason: str) -> Signal:
        """Keep the current exposure unchanged (no new orders)."""
        return Signal(
            action=Action.HOLD,
            target_side=position.side,
            strength=0.0,
            regime=regime.regime,
            reason=reason,
        )
