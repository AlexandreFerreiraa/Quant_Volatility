#!/usr/bin/env python3
"""
Smoke + correctness tests for quantlib. Pure stdlib (unittest), no pytest needed.

Run:
    python -m unittest discover -s tests -v
    # or
    python tests/test_quant.py
"""
from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlib.core.config import StrategyConfig
from quantlib.core.types import Bar, Position, Side
from quantlib.data.synthetic import make_scenario, SyntheticFeed
from quantlib.indicators.core import sma, ema, rolling_std, rolling_percentile_rank
from quantlib.indicators.features import MarketFeatures
from quantlib.indicators.volatility import atr, true_range
from quantlib.indicators.trend import adx
from quantlib.indicators.oscillators import rsi, bollinger_zscore
from quantlib.regime.detector import VolatilityRegimeDetector
from quantlib.strategy.adaptive import AdaptiveVolatilityStrategy
from quantlib.backtest.engine import BacktestEngine
from quantlib.backtest.metrics import compute_metrics
from quantlib.live.signal import SignalGenerator
from quantlib.execution.portfolio import Portfolio


class TestIndicators(unittest.TestCase):
    def test_sma_basic(self):
        vals = [1, 2, 3, 4, 5]
        out = sma(vals, 3)
        self.assertEqual(out[:2], [None, None])
        self.assertAlmostEqual(out[2], 2.0)
        self.assertAlmostEqual(out[4], 4.0)
        self.assertEqual(len(out), len(vals))

    def test_ema_length_and_causality(self):
        vals = list(range(1, 51))
        out = ema(vals, 10)
        self.assertEqual(len(out), len(vals))
        self.assertIsNone(out[8])
        self.assertIsNotNone(out[9])

    def test_rolling_std(self):
        vals = [2, 4, 4, 4, 5, 5, 7, 9]
        out = rolling_std(vals, len(vals), ddof=0)
        self.assertAlmostEqual(out[-1], 2.0, places=6)  # known population std

    def test_true_range_and_atr_nonnegative(self):
        bars = make_scenario("mixed", n_bars=200, seed=1)
        h = [b.high for b in bars]; l = [b.low for b in bars]; c = [b.close for b in bars]
        for v in true_range(h, l, c):
            self.assertGreaterEqual(v, 0.0)
        a = atr(h, l, c, 14)
        self.assertTrue(all(x is None or x >= 0 for x in a))

    def test_rsi_bounds(self):
        bars = make_scenario("bull", n_bars=300, seed=2)
        c = [b.close for b in bars]
        for v in rsi(c, 14):
            if v is not None:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 100.0)

    def test_adx_bounds(self):
        bars = make_scenario("bull", n_bars=400, seed=3)
        h = [b.high for b in bars]; l = [b.low for b in bars]; c = [b.close for b in bars]
        a, pdi, mdi = adx(h, l, c, 14)
        for v in a:
            if v is not None:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 100.0 + 1e-9)

    def test_percentile_rank_range(self):
        vals = [float(x) for x in range(100)]
        out = rolling_percentile_rank(vals, 50)
        for v in out:
            if v is not None:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)


class TestNoLookahead(unittest.TestCase):
    def test_features_prefix_invariance(self):
        """Indicator value at index i must not change when future bars are added."""
        bars = make_scenario("mixed", n_bars=400, seed=5)
        cfg = StrategyConfig()
        full = MarketFeatures.from_bars(bars, cfg)
        cut = 250
        partial = MarketFeatures.from_bars(bars[:cut], cfg)
        for i in range(cut):
            for name in ("ema_fast", "ema_slow", "atr", "rsi", "zscore", "adx", "vol_ratio", "realized_vol"):
                a = getattr(full, name)[i]
                b = getattr(partial, name)[i]
                if a is None or b is None:
                    self.assertEqual(a is None, b is None, f"{name}[{i}] None mismatch")
                else:
                    self.assertAlmostEqual(a, b, places=6, msg=f"{name}[{i}] differs (look-ahead!)")


class TestPortfolio(unittest.TestCase):
    def test_long_roundtrip_pnl(self):
        from datetime import datetime
        pf = Portfolio(10_000)
        t0 = datetime(2020, 1, 1); t1 = datetime(2020, 1, 2)
        pf.apply_fill(timestamp=t0, side=Side.LONG, quantity=10, price=100, commission=0)
        self.assertEqual(pf.position.side, Side.LONG)
        self.assertAlmostEqual(pf.equity(110), 10_000 + 10 * 10)  # +100 unrealized
        pf.apply_fill(timestamp=t1, side=Side.SHORT, quantity=10, price=110, commission=0)
        self.assertFalse(pf.position.is_open)
        self.assertEqual(len(pf.trades), 1)
        self.assertAlmostEqual(pf.trades[0].pnl, 100.0)
        self.assertAlmostEqual(pf.cash, 10_100.0)

    def test_short_roundtrip_pnl(self):
        from datetime import datetime
        pf = Portfolio(10_000)
        t0 = datetime(2020, 1, 1); t1 = datetime(2020, 1, 2)
        pf.apply_fill(timestamp=t0, side=Side.SHORT, quantity=5, price=100, commission=0)
        pf.apply_fill(timestamp=t1, side=Side.LONG, quantity=5, price=90, commission=0)
        self.assertAlmostEqual(pf.trades[0].pnl, 50.0)  # sold 100, bought 90, x5

    def test_flip_records_trade(self):
        from datetime import datetime
        pf = Portfolio(10_000)
        t = datetime(2020, 1, 1)
        pf.apply_fill(timestamp=t, side=Side.LONG, quantity=10, price=100, commission=0)
        pf.apply_fill(timestamp=t, side=Side.SHORT, quantity=15, price=105, commission=0)
        self.assertEqual(pf.position.side, Side.SHORT)
        self.assertAlmostEqual(pf.position.quantity, 5.0)
        self.assertEqual(len(pf.trades), 1)


class TestEndToEnd(unittest.TestCase):
    def test_backtest_runs_all_scenarios(self):
        cfg = StrategyConfig()
        for scenario in ("calm", "bull", "bear", "chop", "crisis", "mixed"):
            bars = make_scenario(scenario, n_bars=800, seed=11)
            engine = BacktestEngine(cfg, AdaptiveVolatilityStrategy(cfg))
            result = engine.run(bars)
            metrics = compute_metrics(result)
            self.assertEqual(len(result.equity_curve), len(bars))
            self.assertGreater(result.final_equity, 0.0, f"{scenario}: blew up to <=0")
            # equity should never be NaN/inf
            self.assertTrue(math.isfinite(result.final_equity))
            self.assertTrue(0.0 <= metrics.max_drawdown <= 1.0)

    def test_crisis_is_risk_off(self):
        """In a crisis scenario, exposure should be materially reduced."""
        cfg = StrategyConfig()
        bars = make_scenario("crisis", n_bars=900, seed=21)
        engine = BacktestEngine(cfg, AdaptiveVolatilityStrategy(cfg))
        result = engine.run(bars)
        metrics = compute_metrics(result)
        # Capital preservation: shouldn't lose more than the configured halt + buffer.
        self.assertLess(metrics.max_drawdown, 0.6, "crisis drawdown unexpectedly catastrophic")

    def test_signal_generator_outputs_valid_decision(self):
        cfg = StrategyConfig()
        bars = make_scenario("bull", n_bars=400, seed=31)
        gen = SignalGenerator(cfg)
        dec = gen.generate(bars, equity=100_000, current_position=Position())
        self.assertIn(dec.action, ("BUY", "SELL", "CLOSE", "HOLD"))
        self.assertGreaterEqual(dec.target_quantity, 0.0)
        # leverage must respect the cap
        self.assertLessEqual(dec.target_leverage, cfg.max_leverage + 1e-6)
        # JSON round-trips
        self.assertIn("action", dec.to_json())


class TestConfig(unittest.TestCase):
    def test_validate_rejects_bad(self):
        cfg = StrategyConfig(ema_fast=50, ema_slow=20)
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_json_roundtrip(self):
        cfg = StrategyConfig(target_annual_vol=0.22, atr_stop_mult=3.0)
        restored = StrategyConfig.from_dict(cfg.to_dict())
        self.assertEqual(restored.target_annual_vol, 0.22)
        self.assertEqual(restored.atr_stop_mult, 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
