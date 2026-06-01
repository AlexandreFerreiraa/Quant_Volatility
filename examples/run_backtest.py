#!/usr/bin/env python3
"""
Backtest CLI
============

Run the adaptive volatility-regime strategy over real CSV data or a built-in
synthetic stress scenario, and print a full performance report.

Examples
--------
    # Built-in scenarios (no data needed): calm | bull | bear | chop | crisis | mixed
    python examples/run_backtest.py --scenario mixed --bars 1500

    # Your own data (any OHLCV CSV; columns auto-detected)
    python examples/run_backtest.py --csv data/MYTICKER.csv --capital 50000

    # Crypto (365 trading periods/yr) with a custom config and JSON output
    python examples/run_backtest.py --csv btc.csv --periods-per-year 365 --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Make 'quantlib' importable when run as a plain script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlib.core.config import StrategyConfig
from quantlib.data.feed import CSVFeed
from quantlib.data.synthetic import make_scenario
from quantlib.strategy.adaptive import AdaptiveVolatilityStrategy
from quantlib.backtest.engine import BacktestEngine
from quantlib.backtest.metrics import compute_metrics, format_report


def build_config(args) -> StrategyConfig:
    cfg = StrategyConfig.load(args.config) if args.config else StrategyConfig()
    if args.capital is not None:
        cfg.initial_capital = args.capital
    if args.periods_per_year is not None:
        cfg.periods_per_year = args.periods_per_year
    cfg.validate()
    return cfg


def load_bars(args):
    if args.csv:
        return CSVFeed(args.csv).load()
    return make_scenario(args.scenario, n_bars=args.bars, seed=args.seed)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Backtest the adaptive volatility-regime strategy.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--csv", help="Path to an OHLCV CSV file (real data).")
    src.add_argument("--scenario", default="mixed",
                     help="Synthetic scenario: calm|bull|bear|chop|crisis|mixed (default: mixed).")
    p.add_argument("--bars", type=int, default=1500, help="Synthetic bar count (default 1500).")
    p.add_argument("--seed", type=int, default=7, help="Synthetic RNG seed.")
    p.add_argument("--config", help="Path to a StrategyConfig JSON file.")
    p.add_argument("--capital", type=float, help="Override initial capital.")
    p.add_argument("--periods-per-year", type=int, help="Annualization factor (252 stocks, 365 crypto).")
    p.add_argument("--json", action="store_true", help="Emit metrics as JSON instead of a report.")
    p.add_argument("--save-equity", help="Optional path to write the equity curve as CSV.")
    args = p.parse_args(argv)

    cfg = build_config(args)
    bars = load_bars(args)

    engine = BacktestEngine(cfg, AdaptiveVolatilityStrategy(cfg))
    result = engine.run(bars)
    metrics = compute_metrics(result)

    if args.json:
        print(json.dumps(metrics.to_dict(), indent=2, default=str))
    else:
        print(format_report(result, metrics))

    if args.save_equity:
        with open(args.save_equity, "w", encoding="utf-8") as fh:
            fh.write("timestamp,equity,drawdown,regime,position\n")
            for rec in result.records:
                fh.write(f"{rec.timestamp.isoformat()},{rec.equity:.2f},"
                         f"{rec.drawdown:.6f},{rec.regime},{rec.position_side}\n")
        print(f"\nEquity curve written to {args.save_equity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
