"""
Portfolio
=========

Single-instrument cash-and-position accounting with full mark-to-market equity
tracking and a round-trip trade ledger. Supports long *and* short positions and
correctly handles increasing, reducing, flipping, and closing.

Accounting model (cash account, supports shorting):
* Opening/increasing a position moves cash by ``-signed_qty * price`` and pays
  commission.
* Reducing/closing realizes PnL into cash and records a ``Trade``.
* Equity = cash + position.market_value(price).
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from ..core.types import Position, Side, Trade


class Portfolio:
    def __init__(self, initial_capital: float):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.position = Position()
        self.trades: List[Trade] = []
        # running counters for the open leg, used when computing trade PnL
        self._entry_commission = 0.0

    # ------------------------------------------------------------------ #
    def equity(self, price: float) -> float:
        return self.cash + self.position.market_value(price)

    def unrealized_pnl(self, price: float) -> float:
        return self.position.unrealized_pnl(price)

    # ------------------------------------------------------------------ #
    def apply_fill(
        self,
        *,
        timestamp: datetime,
        side: Side,           # direction of THIS fill (LONG=buy, SHORT=sell)
        quantity: float,      # > 0
        price: float,
        commission: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        tag: str = "",
        reason: str = "",
    ) -> None:
        """Apply an executed fill to cash and position, recording trades on reductions."""
        if quantity <= 0:
            return
        signed = side.sign * quantity
        pos = self.position

        # Cash impact of the trade + commission.
        self.cash -= signed * price
        self.cash -= commission

        if not pos.is_open:
            # Opening a fresh position.
            self.position = Position(
                side=side,
                quantity=quantity,
                avg_price=price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                opened_at=timestamp,
                bars_held=0,
                tag=tag,
                extreme_price=price,
            )
            self._entry_commission = commission
            return

        same_dir = (pos.side is side)
        if same_dir:
            # Increase existing position; update weighted-average entry price.
            total_qty = pos.quantity + quantity
            pos.avg_price = (pos.avg_price * pos.quantity + price * quantity) / total_qty
            pos.quantity = total_qty
            if stop_loss is not None:
                pos.stop_loss = stop_loss
            if take_profit is not None:
                pos.take_profit = take_profit
            self._entry_commission += commission
            return

        # Opposite direction: reduce / close / flip.
        closing_qty = min(quantity, pos.quantity)
        self._record_trade(
            timestamp=timestamp, exit_price=price, qty=closing_qty,
            exit_commission=commission * (closing_qty / quantity), reason=reason,
        )
        remaining_close = pos.quantity - closing_qty
        if remaining_close > 0:
            # Partially reduced; position stays on same side.
            pos.quantity = remaining_close
            return

        # Fully closed; possibly flip into the new direction with the remainder.
        flip_qty = quantity - closing_qty
        if flip_qty > 0:
            self.position = Position(
                side=side,
                quantity=flip_qty,
                avg_price=price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                opened_at=timestamp,
                bars_held=0,
                tag=tag,
                extreme_price=price,
            )
            self._entry_commission = commission * (flip_qty / quantity)
        else:
            self.position = Position()  # flat
            self._entry_commission = 0.0

    # ------------------------------------------------------------------ #
    def _record_trade(
        self, *, timestamp: datetime, exit_price: float, qty: float,
        exit_commission: float, reason: str,
    ) -> None:
        pos = self.position
        gross = pos.side.sign * (exit_price - pos.avg_price) * qty
        entry_comm_alloc = self._entry_commission * (qty / pos.quantity) if pos.quantity else 0.0
        commission = entry_comm_alloc + exit_commission
        pnl = gross - commission
        cost_basis = pos.avg_price * qty
        ret = (pnl / cost_basis) if cost_basis > 0 else 0.0
        self.trades.append(
            Trade(
                side=pos.side,
                quantity=qty,
                entry_time=pos.opened_at or timestamp,
                entry_price=pos.avg_price,
                exit_time=timestamp,
                exit_price=exit_price,
                pnl=pnl,
                return_pct=ret,
                bars_held=pos.bars_held,
                commission=commission,
                exit_reason=reason,
            )
        )
        # Reduce the tracked entry commission proportionally.
        self._entry_commission -= entry_comm_alloc

    def advance_bar(self) -> None:
        if self.position.is_open:
            self.position.bars_held += 1
