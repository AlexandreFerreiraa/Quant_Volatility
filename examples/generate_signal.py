#!/usr/bin/env python3
"""
Live signal CLI  (the "ready to use" decision tool)
===================================================

Given the latest market data, print the single trade you should place right now:
action, size, stop-loss, take-profit, target leverage, regime and rationale.

This is what you would run on a schedule (e.g. once per bar / per day) and then
forward the output to your broker's order API.

Examples
--------
    # Decision on the latest bar of your data, starting flat with 100k:
    python examples/generate_signal.py --csv data/MYTICKER.csv --capital 100000

    # Tell it your current open position so it can decide to hold/flip/close:
    python examples/generate_signal.py --csv data/MYTICKER.csv \
        --position LONG:120:101.50 --equity 105000

    # Machine-readable output to pipe into an execution script:
    python examples/generate_signal.py --csv data/MYTICKER.csv --json
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlib.core.config import StrategyConfig
from quantlib.core.types import Position, Side
from quantlib.data.feed import CSVFeed
from quantlib.data.synthetic import make_scenario
from quantlib.live.signal import SignalGenerator


def parse_position(spec: str) -> Position:
    """Parse 'SIDE:QTY[:AVG_PRICE[:STOP]]' e.g. 'LONG:120:101.5'."""
    if not spec:
        return Position()
    parts = spec.split(":")
    side = Side[parts[0].strip().upper()]
    if side is Side.FLAT:
        return Position()
    qty = float(parts[1]) if len(parts) > 1 else 0.0
    avg = float(parts[2]) if len(parts) > 2 else 0.0
    stop = float(parts[3]) if len(parts) > 3 else None
    return Position(side=side, quantity=qty, avg_price=avg, stop_loss=stop)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate a live trading decision from the latest bars.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--csv", help="Path to an OHLCV CSV file (real data).")
    src.add_argument("--scenario", default="mixed",
                     help="Synthetic scenario for a demo signal (default: mixed).")
    p.add_argument("--bars", type=int, default=400, help="Synthetic bar count.")
    p.add_argument("--seed", type=int, default=7, help="Synthetic RNG seed.")
    p.add_argument("--config", help="Path to a StrategyConfig JSON file.")
    p.add_argument("--capital", type=float, help="Account capital (used if --equity omitted).")
    p.add_argument("--equity", type=float, help="Current account equity (mark-to-market).")
    p.add_argument("--peak-equity", type=float, help="All-time-high equity (for drawdown halt).")
    p.add_argument("--periods-per-year", type=int, help="Annualization factor.")
    p.add_argument("--position", default="", help="Current position 'SIDE:QTY[:AVG[:STOP]]'.")
    p.add_argument("--json", action="store_true", help="Emit the decision as JSON.")
    args = p.parse_args(argv)

    cfg = StrategyConfig.load(args.config) if args.config else StrategyConfig()
    if args.capital is not None:
        cfg.initial_capital = args.capital
    if args.periods_per_year is not None:
        cfg.periods_per_year = args.periods_per_year
    cfg.validate()

    bars = CSVFeed(args.csv).load() if args.csv else make_scenario(args.scenario, n_bars=args.bars, seed=args.seed)
    position = parse_position(args.position)

    gen = SignalGenerator(cfg)
    decision = gen.generate(
        bars,
        equity=args.equity,
        current_position=position,
        peak_equity=args.peak_equity,
    )

    print(decision.to_json() if args.json else decision.pretty())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
