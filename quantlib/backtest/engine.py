"""
Event-driven backtest engine
============================

Design goals: realism and the *absence of look-ahead bias*.

Timeline for every bar ``i``:

1. **Execute** the order decided on the *previous* bar, filled at bar ``i``'s
   **open** (with slippage + commission). This is the key anti-look-ahead rule:
   a decision made from bar ``i-1``'s close can only be acted on at ``i``'s open.
2. **Protective exits** - check stop-loss / take-profit against bar ``i``'s
   high/low (gap-aware: a gap through a stop fills at the open, not the level).
3. **Trailing stop** - ratchet the stop using bar ``i``'s close.
4. **Mark-to-market** - record equity, peak, and drawdown at the close.
5. **Decide** - run the strategy on bar ``i`` (close) to produce the intent that
   will be executed at bar ``i+1``'s open. The ATR/vol used to size that order
   are snapshotted at bar ``i`` so the fill uses only past information.

The result captures the equity curve, per-bar diagnostics, the trade ledger and
the regime path for downstream analytics.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence

from ..core.config import StrategyConfig
from ..core.types import Bar, Regime, Side
from ..execution.broker import PaperBroker
from ..execution.portfolio import Portfolio
from ..indicators.features import MarketFeatures
from ..regime.detector import VolatilityRegimeDetector
from ..risk.manager import RiskManager
from ..strategy.base import Strategy


@dataclass
class _Intent:
    """A decision made at bar i, to be executed at bar i+1's open."""
    target_side: Side
    strength: float
    regime: Regime
    reason: str
    atr: Optional[float]      # snapshot at decision bar (no look-ahead)
    realized_vol: Optional[float]
    tag: str                  # playbook that produced this intent


@dataclass
class BarRecord:
    timestamp: datetime
    close: float
    equity: float
    drawdown: float
    regime: str
    position_side: str
    position_qty: float
    leverage: float


@dataclass
class BacktestResult:
    config: StrategyConfig
    bars: List[Bar]
    records: List[BarRecord]
    trades: list
    equity_curve: List[float]
    timestamps: List[datetime]
    regime_path: List[str]
    final_equity: float
    initial_capital: float
    features: MarketFeatures


class BacktestEngine:
    def __init__(self, cfg: StrategyConfig, strategy: Strategy):
        cfg.validate()
        self.cfg = cfg
        self.strategy = strategy
        self.detector = VolatilityRegimeDetector(cfg)
        self.risk = RiskManager(cfg)
        self.broker = PaperBroker(cfg)

    # ------------------------------------------------------------------ #
    def run(self, bars: Sequence[Bar]) -> BacktestResult:
        if len(bars) < self.cfg.ema_slow + 5:
            raise ValueError(f"Need at least {self.cfg.ema_slow + 5} bars; got {len(bars)}")

        feat = MarketFeatures.from_bars(bars, self.cfg)
        regimes = self.detector.classify_series(feat)
        pf = Portfolio(self.cfg.initial_capital)

        records: List[BarRecord] = []
        equity_curve: List[float] = []
        regime_path: List[str] = []
        peak_equity = self.cfg.initial_capital
        pending: Optional[_Intent] = None
        n = len(bars)

        for i in range(n):
            bar = bars[i]

            # (1) Execute the previous bar's intent at THIS bar's open.
            if pending is not None:
                peak_equity = self._reconcile(pending, pf, bar, peak_equity)
                pending = None

            # (2) Protective exits using this bar's range.
            self._check_protective_exits(pf, bar)

            # (3) Trailing stop: first update the favorable extreme, then trail.
            # Trailing is for TREND trades only - mean-reversion trades are
            # managed to their target (the mean) and a fixed catastrophic stop,
            # so a chandelier trail would eject them on the normal adverse swing.
            if pf.position.is_open:
                self._update_extreme(pf, bar)
                if self.cfg.trailing_stop and pf.position.tag == "trend":
                    pf.position.stop_loss = self.risk.update_trailing_stop(
                        pf.position, bar.close, feat.atr[i]
                    )

            # (4) Mark-to-market at the close.
            equity = pf.equity(bar.close)
            peak_equity = max(peak_equity, equity)
            drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0

            rs = regimes[i]
            regime_label = rs.regime.value if rs else "WARMUP"
            leverage = abs(pf.position.market_value(bar.close)) / equity if equity > 0 else 0.0
            records.append(BarRecord(
                timestamp=bar.timestamp, close=bar.close, equity=equity,
                drawdown=drawdown, regime=regime_label,
                position_side=pf.position.side.value,
                position_qty=pf.position.quantity, leverage=leverage,
            ))
            equity_curve.append(equity)
            regime_path.append(regime_label)

            # (5) Decide for the next bar.
            if i < n - 1 and rs is not None and feat.is_ready(i):
                signal = self.strategy.decide(feat, i, rs, pf.position)
                tag = "trend" if rs.regime.is_trending else ("range" if rs.regime.is_ranging else "")
                pending = _Intent(
                    target_side=signal.target_side, strength=signal.strength,
                    regime=rs.regime, reason=signal.reason,
                    atr=feat.atr[i], realized_vol=feat.realized_vol[i], tag=tag,
                )

            pf.advance_bar()

        return BacktestResult(
            config=self.cfg, bars=list(bars), records=records, trades=pf.trades,
            equity_curve=equity_curve, timestamps=[b.timestamp for b in bars],
            regime_path=regime_path, final_equity=equity_curve[-1],
            initial_capital=self.cfg.initial_capital, features=feat,
        )

    # ------------------------------------------------------------------ #
    def _reconcile(self, intent: _Intent, pf: Portfolio, bar: Bar, peak_equity: float) -> float:
        """Translate a desired target exposure into fills at this bar's open.

        Returns the (possibly updated) peak equity.
        """
        target = intent.target_side
        current = pf.position.side
        open_price = bar.open

        if target is current:
            return peak_equity  # maintain

        # Flatten any opposing/existing exposure first.
        if pf.position.is_open:
            self._close_position(pf, bar.timestamp, open_price, reason="flip/close")

        if target is Side.FLAT:
            return peak_equity

        equity = pf.equity(open_price)
        peak_equity = max(peak_equity, equity)
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
        sizing = self.risk.size(
            side=target, price=open_price, atr=intent.atr,
            realized_vol=intent.realized_vol, equity=equity,
            strength=intent.strength, regime=intent.regime, drawdown=drawdown,
        )
        if sizing.quantity <= 0:
            return peak_equity
        fill = self.broker.execute(target, sizing.quantity, open_price)
        pf.apply_fill(
            timestamp=bar.timestamp, side=fill.side, quantity=fill.quantity,
            price=fill.price, commission=fill.commission,
            stop_loss=sizing.stop_loss, take_profit=sizing.take_profit,
            tag=intent.tag, reason=intent.reason,
        )
        return peak_equity

    # ------------------------------------------------------------------ #
    @staticmethod
    def _update_extreme(pf: Portfolio, bar: Bar) -> None:
        """Track the most favorable price reached since entry (for chandelier stop)."""
        pos = pf.position
        if not pos.is_open:
            return
        if pos.side is Side.LONG:
            pos.extreme_price = bar.high if pos.extreme_price is None else max(pos.extreme_price, bar.high)
        else:  # SHORT
            pos.extreme_price = bar.low if pos.extreme_price is None else min(pos.extreme_price, bar.low)

    # ------------------------------------------------------------------ #
    def _check_protective_exits(self, pf: Portfolio, bar: Bar) -> None:
        pos = pf.position
        if not pos.is_open:
            return
        stop, tp = pos.stop_loss, pos.take_profit

        if pos.side is Side.LONG:
            if stop is not None and bar.low <= stop:
                fill_ref = min(stop, bar.open)  # gap-aware
                self._close_position(pf, bar.timestamp, fill_ref, reason="stop-loss")
            elif tp is not None and bar.high >= tp:
                fill_ref = max(tp, bar.open)
                self._close_position(pf, bar.timestamp, fill_ref, reason="take-profit")
        else:  # SHORT
            if stop is not None and bar.high >= stop:
                fill_ref = max(stop, bar.open)
                self._close_position(pf, bar.timestamp, fill_ref, reason="stop-loss")
            elif tp is not None and bar.low <= tp:
                fill_ref = min(tp, bar.open)
                self._close_position(pf, bar.timestamp, fill_ref, reason="take-profit")

    def _close_position(self, pf: Portfolio, timestamp: datetime, ref_price: float, reason: str) -> None:
        pos = pf.position
        if not pos.is_open:
            return
        exit_side = Side.SHORT if pos.side is Side.LONG else Side.LONG
        fill = self.broker.execute(exit_side, pos.quantity, ref_price)
        pf.apply_fill(
            timestamp=timestamp, side=fill.side, quantity=fill.quantity,
            price=fill.price, commission=fill.commission, reason=reason,
        )
