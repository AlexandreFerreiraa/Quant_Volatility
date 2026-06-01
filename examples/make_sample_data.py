#!/usr/bin/env python3
"""Generate sample OHLCV CSV files (one per scenario) under ./data/.

Useful as a template for the CSV format the system expects, and to demo the
backtester/signal tools without external data.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlib.data.feed import write_csv
from quantlib.data.synthetic import make_scenario


def main() -> int:
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    for scenario in ("mixed", "calm", "bull", "bear", "chop", "crisis"):
        bars = make_scenario(scenario, n_bars=1500, seed=7)
        path = os.path.join(out_dir, f"sample_{scenario}.csv")
        write_csv(path, bars)
        print(f"wrote {len(bars):5d} bars -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
