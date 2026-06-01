"""
Performance analytics.

Computes the metrics a real allocator looks at before trusting a strategy:
risk-adjusted returns (Sharpe, Sortino, Calmar), drawdown, trade statistics
(win rate, profit factor, expectancy), exposure, and a per-regime PnL breakdown.

All return-based stats are derived from the bar-by-bar equity curve, so they
include the impact of commissions, slippage, and time spent in cash.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..core.types import Trade
from .engine import BacktestResult


@dataclass
class PerformanceMetrics:
    initial_capital: float
    final_equity: float
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    exposure: float                 # fraction of bars with an open position
    num_trades: int
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    expectancy: float               # avg PnL per trade
    best_trade: float
    worst_trade: float
    avg_bars_held: float
    periods_per_year: int
    regime_breakdown: Dict[str, int] = field(default_factory=dict)
    regime_pnl: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        from dataclasses import asdict
        return asdict(self)


def _returns_from_equity(equity: List[float]) -> List[float]:
    rets: List[float] = []
    for i in range(1, len(equity)):
        prev = equity[i - 1]
        rets.append((equity[i] / prev - 1.0) if prev > 0 else 0.0)
    return rets


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: List[float], ddof: int = 1) -> float:
    if len(xs) <= ddof:
        return 0.0
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - ddof)
    return math.sqrt(var) if var > 0 else 0.0


def compute_metrics(result: BacktestResult) -> PerformanceMetrics:
    cfg = result.config
    ppy = cfg.periods_per_year
    equity = result.equity_curve
    init = result.initial_capital
    final = result.final_equity

    rets = _returns_from_equity(equity)
    mean_r = _mean(rets)
    std_r = _std(rets)
    downside = [r for r in rets if r < 0]
    dstd = _std(downside) if len(downside) > 1 else 0.0

    ann_vol = std_r * math.sqrt(ppy)
    sharpe = (mean_r / std_r * math.sqrt(ppy)) if std_r > 0 else 0.0
    sortino = (mean_r / dstd * math.sqrt(ppy)) if dstd > 0 else 0.0

    total_return = (final / init - 1.0) if init > 0 else 0.0
    years = len(equity) / ppy if ppy > 0 else 0.0
    if years > 0 and final > 0 and init > 0:
        cagr = (final / init) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    max_dd = _max_drawdown(equity)
    calmar = (cagr / max_dd) if max_dd > 0 else 0.0

    open_bars = sum(1 for r in result.records if r.position_side != "FLAT")
    exposure = open_bars / len(result.records) if result.records else 0.0

    trades: List[Trade] = result.trades
    trade_stats = _trade_stats(trades)

    regime_breakdown: Dict[str, int] = {}
    for label in result.regime_path:
        regime_breakdown[label] = regime_breakdown.get(label, 0) + 1

    regime_pnl: Dict[str, float] = {}
    for t in trades:
        # attribute trade PnL to the regime at entry time (best-effort)
        key = _regime_at(result, t.entry_time)
        regime_pnl[key] = regime_pnl.get(key, 0.0) + t.pnl

    return PerformanceMetrics(
        initial_capital=init,
        final_equity=final,
        total_return=total_return,
        cagr=cagr,
        annual_volatility=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
        exposure=exposure,
        periods_per_year=ppy,
        regime_breakdown=regime_breakdown,
        regime_pnl=regime_pnl,
        **trade_stats,
    )


def _max_drawdown(equity: List[float]) -> float:
    peak = -float("inf")
    max_dd = 0.0
    for v in equity:
        peak = max(peak, v)
        if peak > 0:
            dd = (peak - v) / peak
            max_dd = max(max_dd, dd)
    return max_dd


def _trade_stats(trades: List[Trade]) -> Dict[str, float]:
    n = len(trades)
    if n == 0:
        return dict(
            num_trades=0, win_rate=0.0, profit_factor=0.0, avg_win=0.0,
            avg_loss=0.0, expectancy=0.0, best_trade=0.0, worst_trade=0.0,
            avg_bars_held=0.0,
        )
    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl <= 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    return dict(
        num_trades=n,
        win_rate=len(wins) / n,
        profit_factor=profit_factor,
        avg_win=(sum(wins) / len(wins)) if wins else 0.0,
        avg_loss=(sum(losses) / len(losses)) if losses else 0.0,
        expectancy=sum(t.pnl for t in trades) / n,
        best_trade=max(t.pnl for t in trades),
        worst_trade=min(t.pnl for t in trades),
        avg_bars_held=sum(t.bars_held for t in trades) / n,
    )


def _regime_at(result: BacktestResult, ts) -> str:
    # Linear scan is fine for report-time use; timestamps are sorted.
    for rec in result.records:
        if rec.timestamp == ts:
            return rec.regime
    return "UNKNOWN"


def format_report(result: BacktestResult, metrics: Optional[PerformanceMetrics] = None) -> str:
    m = metrics or compute_metrics(result)
    pf = "inf" if m.profit_factor == float("inf") else f"{m.profit_factor:.2f}"
    lines = [
        "=" * 64,
        f"  BACKTEST REPORT  -  {result.config.__class__.__name__}",
        "=" * 64,
        f"  Period            : {result.timestamps[0].date()} -> {result.timestamps[-1].date()}  ({len(result.bars)} bars)",
        f"  Initial capital   : {m.initial_capital:,.2f}",
        f"  Final equity      : {m.final_equity:,.2f}",
        "-" * 64,
        f"  Total return      : {m.total_return:>10.2%}",
        f"  CAGR              : {m.cagr:>10.2%}",
        f"  Annual volatility : {m.annual_volatility:>10.2%}",
        f"  Sharpe ratio      : {m.sharpe:>10.2f}",
        f"  Sortino ratio     : {m.sortino:>10.2f}",
        f"  Max drawdown      : {m.max_drawdown:>10.2%}",
        f"  Calmar ratio      : {m.calmar:>10.2f}",
        f"  Market exposure   : {m.exposure:>10.2%}",
        "-" * 64,
        f"  Trades            : {m.num_trades:>10d}",
        f"  Win rate          : {m.win_rate:>10.2%}",
        f"  Profit factor     : {pf:>10}",
        f"  Avg win / loss    : {m.avg_win:>10.2f} / {m.avg_loss:.2f}",
        f"  Expectancy/trade  : {m.expectancy:>10.2f}",
        f"  Best / worst      : {m.best_trade:>10.2f} / {m.worst_trade:.2f}",
        f"  Avg bars held     : {m.avg_bars_held:>10.1f}",
        "-" * 64,
        "  Time spent per regime:",
    ]
    total = sum(m.regime_breakdown.values()) or 1
    for label in sorted(m.regime_breakdown, key=lambda k: -m.regime_breakdown[k]):
        cnt = m.regime_breakdown[label]
        pnl = m.regime_pnl.get(label, 0.0)
        lines.append(f"    {label:<16} {cnt/total:>6.1%}  ({cnt} bars)   PnL: {pnl:>12.2f}")
    lines.append("=" * 64)
    return "\n".join(lines)
