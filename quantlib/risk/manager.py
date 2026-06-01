"""
RiskManager
===========

Turns a directional intent into an actual, risk-controlled position size and
protective stops. This is where most real-world trading systems live or die.

Sizing combines three independent constraints and takes the **most
conservative** of them:

1. **Volatility targeting** - scale exposure so the position's expected annual
   volatility equals ``target_annual_vol``. In calm markets you hold more; in
   stressed markets you automatically hold less.
       weight_vol = target_annual_vol / realized_vol      (capped at max_leverage)

2. **Per-trade risk cap** - never risk more than ``risk_per_trade`` of equity
   between entry and the protective stop.
       qty_risk = (risk_per_trade * equity) / stop_distance

3. **Leverage cap** - gross notional never exceeds ``max_leverage * equity``.

The final size is also scaled by the strategy's conviction (``strength``).

Protective levels are ATR-based (adapt to current volatility), with an optional
trailing stop that ratchets in the trade's favor. A portfolio-level drawdown
circuit breaker blocks new entries after a configurable equity drawdown.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..core.config import StrategyConfig
from ..core.types import Position, Regime, Side


@dataclass
class SizingResult:
    quantity: float                 # >= 0, in instrument units
    stop_loss: Optional[float]
    take_profit: Optional[float]
    target_leverage: float          # gross notional / equity
    rationale: str


class RiskManager:
    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    def size(
        self,
        *,
        side: Side,
        price: float,
        atr: Optional[float],
        realized_vol: Optional[float],
        equity: float,
        strength: float,
        regime: Regime,
        drawdown: float,
    ) -> SizingResult:
        cfg = self.cfg

        # --- hard blocks ------------------------------------------------ #
        if side is Side.FLAT or equity <= 0 or price <= 0:
            return SizingResult(0.0, None, None, 0.0, "no position requested")
        if strength < cfg.min_strength:
            return SizingResult(0.0, None, None, 0.0, f"strength {strength:.2f} < min")
        if drawdown >= cfg.max_drawdown_halt:
            return SizingResult(
                0.0, None, None, 0.0,
                f"DRAWDOWN HALT ({drawdown:.1%} >= {cfg.max_drawdown_halt:.0%})",
            )

        notes = []

        # --- 1. volatility targeting ----------------------------------- #
        if realized_vol and realized_vol > 0:
            weight_vol = cfg.target_annual_vol / realized_vol
        else:
            weight_vol = cfg.max_leverage
        weight_vol = min(weight_vol, cfg.max_leverage)
        qty_vol = weight_vol * equity / price

        # --- 2. per-trade risk cap (needs a stop distance) -------------- #
        stop_distance = None
        if atr and atr > 0:
            stop_distance = cfg.atr_stop_mult * atr
        if stop_distance and stop_distance > 0:
            risk_capital = cfg.risk_per_trade * equity
            qty_risk = risk_capital / stop_distance
        else:
            qty_risk = qty_vol
            notes.append("no ATR; risk-cap skipped")

        # --- combine: most conservative, scaled by conviction ---------- #
        qty = min(qty_vol, qty_risk) * _conviction_scale(strength)

        # --- crisis exposure throttle (defensive; strategy usually flat) #
        if regime.is_crisis:
            qty *= cfg.crisis_exposure
            notes.append(f"crisis throttle x{cfg.crisis_exposure:.2f}")

        # --- 3. leverage cap (final safety) ----------------------------- #
        max_qty = cfg.max_leverage * equity / price
        if qty > max_qty:
            qty = max_qty
            notes.append("capped at max leverage")

        if qty <= 0:
            return SizingResult(0.0, None, None, 0.0, "; ".join(notes) or "size rounded to zero")

        stop_loss, take_profit = self._levels(side, price, atr)
        leverage = qty * price / equity
        notes.append(
            f"volW={weight_vol:.2f} qVol={qty_vol:.2f} qRisk={qty_risk:.2f} -> lev={leverage:.2f}"
        )
        return SizingResult(qty, stop_loss, take_profit, leverage, "; ".join(notes))

    # ------------------------------------------------------------------ #
    def _levels(self, side: Side, price: float, atr: Optional[float]):
        cfg = self.cfg
        if not atr or atr <= 0:
            return None, None
        stop_dist = cfg.atr_stop_mult * atr
        tp_dist = cfg.atr_take_profit_mult * atr
        if side is Side.LONG:
            stop = price - stop_dist
            tp = price + tp_dist if cfg.atr_take_profit_mult > 0 else None
        else:  # SHORT
            stop = price + stop_dist
            tp = price - tp_dist if cfg.atr_take_profit_mult > 0 else None
        return stop, tp

    # ------------------------------------------------------------------ #
    def update_trailing_stop(self, position: Position, price: float, atr: Optional[float]) -> Optional[float]:
        """Chandelier trailing stop: trail from the best price reached since entry.

        Trailing from the extreme (rather than the current close) means normal
        pullbacks within a trend do not stop us out, while still locking in the
        bulk of a move once it reverses. The stop only ever moves in our favor.
        """
        cfg = self.cfg
        if not cfg.trailing_stop or not position.is_open or not atr or atr <= 0:
            return position.stop_loss
        dist = cfg.atr_trail_mult * atr
        extreme = position.extreme_price if position.extreme_price is not None else price
        if position.side is Side.LONG:
            candidate = extreme - dist
            if position.stop_loss is None or candidate > position.stop_loss:
                return candidate
        else:  # SHORT
            candidate = extreme + dist
            if position.stop_loss is None or candidate < position.stop_loss:
                return candidate
        return position.stop_loss


def _conviction_scale(strength: float) -> float:
    """Map conviction in [0,1] to a sizing multiplier in [0.5, 1.0].

    Even low-conviction (but above-threshold) signals get a meaningful base
    allocation; high conviction gets full size. Avoids dust-sized trades.
    """
    return 0.5 + 0.5 * max(0.0, min(1.0, strength))
