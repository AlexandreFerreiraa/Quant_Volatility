"""
Live signal generator
======================

This is the "ready to use" entry point for real trading. Feed it the most
recent bars (the same ones you'd pull from your broker/exchange) plus your
current position, and it returns a single, fully specified ``TradingDecision``:

    action, side, quantity, notional, entry reference, stop-loss, take-profit,
    target leverage, regime, conviction, and a human-readable rationale.

It reuses the *exact same* strategy, regime detector and risk manager as the
backtester, so what you test is what you trade. Wiring it to a real broker is
then just: take ``decision`` -> place the corresponding order via your broker's
API. No part of this module sends live orders itself (by design).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import List, Optional, Sequence

from ..core.config import StrategyConfig
from ..core.types import Action, Bar, Position, Regime, Side
from ..indicators.features import MarketFeatures
from ..regime.detector import RegimeState, VolatilityRegimeDetector
from ..risk.manager import RiskManager
from ..strategy.adaptive import AdaptiveVolatilityStrategy
from ..strategy.base import Strategy


@dataclass
class TradingDecision:
    timestamp: str
    action: str                 # BUY | SELL | CLOSE | HOLD
    side: str                   # resulting target side: LONG | SHORT | FLAT
    quantity: float             # units to trade to reach the target (>= 0)
    target_quantity: float      # desired absolute position size after the trade
    notional: float             # quantity * reference_price
    reference_price: float      # last close (decision price)
    stop_loss: Optional[float]
    take_profit: Optional[float]
    target_leverage: float
    regime: str
    strength: float             # strategy conviction [0, 1]
    realized_vol: Optional[float]
    adx: Optional[float]
    zscore: Optional[float]
    rsi: Optional[float]
    rationale: str
    sizing_notes: str
    warnings: List[str]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def pretty(self) -> str:
        emoji = {"BUY": "[+] BUY ", "SELL": "[-] SELL", "CLOSE": "[x] CLOSE", "HOLD": "[=] HOLD"}
        head = emoji.get(self.action, self.action)
        lines = [
            "+" + "-" * 60 + "+",
            f"  TRADING DECISION @ {self.timestamp}",
            "+" + "-" * 60 + "+",
            f"  ACTION         : {head}  (target side: {self.side})",
            f"  Regime         : {self.regime}",
            f"  Conviction     : {self.strength:.0%}",
            "-" * 62,
            f"  Reference price: {self.reference_price:,.4f}",
            f"  Trade quantity : {self.quantity:,.4f} units",
            f"  Target position: {self.target_quantity:,.4f} units",
            f"  Notional       : {self.notional:,.2f}",
            f"  Target leverage: {self.target_leverage:.2f}x",
            f"  Stop-loss      : {self._fmt(self.stop_loss)}",
            f"  Take-profit    : {self._fmt(self.take_profit)}",
            "-" * 62,
            f"  Realized vol   : {self._fmtp(self.realized_vol)}",
            f"  ADX            : {self._fmt(self.adx)}",
            f"  Z-score        : {self._fmt(self.zscore)}",
            f"  RSI            : {self._fmt(self.rsi)}",
            "-" * 62,
            f"  Rationale      : {self.rationale}",
            f"  Sizing         : {self.sizing_notes}",
        ]
        for w in self.warnings:
            lines.append(f"  ! WARNING      : {w}")
        lines.append("+" + "-" * 60 + "+")
        return "\n".join(lines)

    @staticmethod
    def _fmt(x) -> str:
        return "-" if x is None else f"{x:,.4f}"

    @staticmethod
    def _fmtp(x) -> str:
        return "-" if x is None else f"{x:.2%}"


class SignalGenerator:
    """Produce a single actionable decision from the latest bars."""

    def __init__(self, cfg: StrategyConfig, strategy: Optional[Strategy] = None):
        cfg.validate()
        self.cfg = cfg
        self.strategy = strategy or AdaptiveVolatilityStrategy(cfg)
        self.detector = VolatilityRegimeDetector(cfg)
        self.risk = RiskManager(cfg)

    def generate(
        self,
        bars: Sequence[Bar],
        *,
        equity: Optional[float] = None,
        current_position: Optional[Position] = None,
        peak_equity: Optional[float] = None,
    ) -> TradingDecision:
        if len(bars) < self.cfg.ema_slow + 5:
            raise ValueError(
                f"Need at least {self.cfg.ema_slow + 5} bars for a reliable signal; got {len(bars)}"
            )
        equity = equity if equity is not None else self.cfg.initial_capital
        position = current_position or Position()
        peak = peak_equity if peak_equity is not None else max(equity, self.cfg.initial_capital)

        feat = MarketFeatures.from_bars(bars, self.cfg)
        i = len(bars) - 1
        warnings: List[str] = []

        if not feat.is_ready(i):
            return self._hold_decision(bars[i], position, "Indicators still warming up", warnings)

        rs: RegimeState = self.detector.classify(feat, i)
        signal = self.strategy.decide(feat, i, rs, position)
        ref_price = feat.close[i]
        drawdown = (peak - equity) / peak if peak > 0 else 0.0
        if drawdown >= self.cfg.max_drawdown_halt:
            warnings.append(
                f"Drawdown {drawdown:.1%} >= halt {self.cfg.max_drawdown_halt:.0%}: new entries blocked"
            )

        target_side = signal.target_side
        action = signal.action

        # Decide resulting trade given current position vs target.
        if target_side is position.side:
            # No directional change requested.
            return TradingDecision(
                timestamp=str(bars[i].timestamp),
                action="HOLD",
                side=position.side.value,
                quantity=0.0,
                target_quantity=position.quantity,
                notional=0.0,
                reference_price=ref_price,
                stop_loss=position.stop_loss,
                take_profit=position.take_profit,
                target_leverage=abs(position.signed_quantity) * ref_price / equity if equity > 0 else 0.0,
                regime=rs.regime.value,
                strength=signal.strength,
                realized_vol=feat.realized_vol[i],
                adx=feat.adx[i],
                zscore=feat.zscore[i],
                rsi=feat.rsi[i],
                rationale=signal.reason or "maintain current exposure",
                sizing_notes="no change",
                warnings=warnings,
            )

        if target_side is Side.FLAT:
            # Close existing position.
            return TradingDecision(
                timestamp=str(bars[i].timestamp),
                action="CLOSE",
                side="FLAT",
                quantity=position.quantity,
                target_quantity=0.0,
                notional=position.quantity * ref_price,
                reference_price=ref_price,
                stop_loss=None,
                take_profit=None,
                target_leverage=0.0,
                regime=rs.regime.value,
                strength=signal.strength,
                realized_vol=feat.realized_vol[i],
                adx=feat.adx[i],
                zscore=feat.zscore[i],
                rsi=feat.rsi[i],
                rationale=signal.reason or "exit signal",
                sizing_notes="flatten position",
                warnings=warnings,
            )

        # Opening / flipping into a new direction: size it.
        sizing = self.risk.size(
            side=target_side, price=ref_price, atr=feat.atr[i],
            realized_vol=feat.realized_vol[i], equity=equity,
            strength=signal.strength, regime=rs.regime, drawdown=drawdown,
        )
        # Quantity to trade = close any opposite position + open the new target.
        trade_qty = sizing.quantity + (position.quantity if position.is_open else 0.0)
        resolved_action = "BUY" if target_side is Side.LONG else "SELL"
        if sizing.quantity <= 0:
            resolved_action = "CLOSE" if position.is_open else "HOLD"

        return TradingDecision(
            timestamp=str(bars[i].timestamp),
            action=resolved_action,
            side=target_side.value if sizing.quantity > 0 else ("FLAT" if position.is_open else position.side.value),
            quantity=trade_qty if sizing.quantity > 0 else position.quantity,
            target_quantity=sizing.quantity,
            notional=sizing.quantity * ref_price,
            reference_price=ref_price,
            stop_loss=sizing.stop_loss,
            take_profit=sizing.take_profit,
            target_leverage=sizing.target_leverage,
            regime=rs.regime.value,
            strength=signal.strength,
            realized_vol=feat.realized_vol[i],
            adx=feat.adx[i],
            zscore=feat.zscore[i],
            rsi=feat.rsi[i],
            rationale=signal.reason,
            sizing_notes=sizing.rationale,
            warnings=warnings,
        )

    # ------------------------------------------------------------------ #
    def _hold_decision(self, bar: Bar, position: Position, reason: str, warnings: List[str]) -> TradingDecision:
        return TradingDecision(
            timestamp=str(bar.timestamp), action="HOLD", side=position.side.value,
            quantity=0.0, target_quantity=position.quantity, notional=0.0,
            reference_price=bar.close, stop_loss=position.stop_loss,
            take_profit=position.take_profit, target_leverage=0.0,
            regime="WARMUP", strength=0.0, realized_vol=None, adx=None,
            zscore=None, rsi=None, rationale=reason, sizing_notes="-", warnings=warnings,
        )
