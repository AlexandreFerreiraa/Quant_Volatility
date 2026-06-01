# Adaptive Volatility-Regime Trading System

A **production-ready, dependency-free** quantitative trading system written in
pure Python (standard library only — no numpy, pandas, or third-party packages).
It detects the prevailing market regime, switches between a trend-following and a
mean-reversion playbook accordingly, sizes positions with real risk management,
and produces concrete **BUY / SELL / CLOSE / HOLD** decisions you can route to a
broker.

It runs anywhere Python ≥ 3.9 runs, with zero install step.

```
                         ┌──────────────────────────┐
   OHLCV bars  ─────────▶│   MarketFeatures (causal) │   EMA, ATR, ADX, RSI,
   (CSV / live feed)     │   no look-ahead, O(N)     │   Bollinger z, realized
                         └────────────┬─────────────┘   vol, vol-expansion ratio
                                      │
                         ┌────────────▼─────────────┐
                         │  VolatilityRegimeDetector │   trend axis  (ADX)
                         │  trend × volatility       │   vol axis    (vol ratio)
                         └────────────┬─────────────┘
                                      │ Regime
                         ┌────────────▼─────────────┐
                         │ AdaptiveVolatilityStrategy│   CRISIS → flat
                         │  (regime-switching rules) │   TREND  → momentum
                         └────────────┬─────────────┘   RANGE  → mean-reversion
                                      │ Signal (intent + conviction)
                         ┌────────────▼─────────────┐
                         │       RiskManager         │   vol targeting,
                         │  sizing · stops · halts   │   per-trade risk cap,
                         └────────────┬─────────────┘   ATR / chandelier stops
                                      │ Order
              ┌───────────────────────┼───────────────────────┐
              ▼                                               ▼
   ┌────────────────────┐                         ┌────────────────────────┐
   │  BacktestEngine     │  next-bar fills,        │   SignalGenerator       │
   │  + PaperBroker      │  slippage + commission, │   (live decision on the │
   │  + PerformanceMetrics│  intrabar stop/TP       │    latest bar)          │
   └────────────────────┘                         └────────────────────────┘
```

---

## Why "adaptive"?

No single edge works in every market. Trend-following gets chopped up in ranges;
mean-reversion gets run over by trends; both get destroyed in crises. This system
**classifies the regime first**, then applies the right tool — and stands aside
(goes flat) when volatility explodes:

| Detected regime         | Playbook                                              |
|-------------------------|-------------------------------------------------------|
| **CRISIS** (vol spike)  | **Flat.** Capital preservation; exit everything.      |
| **TREND** (high ADX)    | Trend-follow: EMA cross + slow-EMA slope + breakout.  |
| **RANGE** (low ADX)     | Mean-revert: fade Bollinger z-score extremes, RSI-confirmed. |
| **NEUTRAL** (ambiguous) | Stand aside for new entries; hold open positions.     |

The **volatility axis** is measured as a *volatility-expansion ratio*
(current realized vol ÷ its rolling median), which is scale-free and only flags
a genuine crisis when volatility actually spikes — unlike a naive percentile,
which mislabels a calm-but-stable market as extreme.

---

## Quick start

No installation. From the `quant_system/` directory:

```bash
# 1) Backtest on a built-in stress scenario (calm|bull|bear|chop|crisis|mixed)
python examples/run_backtest.py --scenario crisis --bars 1500

# 2) Backtest on YOUR data (any OHLCV CSV — columns auto-detected)
python examples/run_backtest.py --csv data/sample_bull.csv --capital 100000

# 3) Generate a live trade decision from the latest bars
python examples/generate_signal.py --csv data/sample_bull.csv --capital 100000

# 4) Tell it your current open position so it can hold / flip / close
python examples/generate_signal.py --csv data/sample_bull.csv \
    --position LONG:120:101.5 --equity 105000

# 5) Run the test suite
python -m unittest discover -s tests -v
```

### Using real market data

The system consumes **CSV** — the universal export format from Binance,
Interactive Brokers, Yahoo Finance, Alpha Vantage, MetaTrader, TradingView, etc.
Headers are detected case-insensitively; these all work:

```
timestamp,open,high,low,close,volume
2023-01-03,130.28,130.90,124.17,125.07,112117500
```

* Accepted timestamp formats: ISO 8601, common date/datetime layouts, or epoch
  seconds / milliseconds.
* Required columns: `open, high, low, close` + a time column. `volume` optional.
* Rows are sorted and de-duplicated automatically; malformed bars are rejected.

For non-daily data, set the annualization factor: `--periods-per-year 365`
(daily crypto), or e.g. `98280` for 1-minute US-equity bars.

---

## The live decision (what you actually trade)

`generate_signal.py` prints a fully specified, broker-ready order:

```
+------------------------------------------------------------+
  TRADING DECISION @ 2021-08-19 00:00:00
+------------------------------------------------------------+
  ACTION         : [+] BUY   (target side: LONG)
  Regime         : TREND_NORMAL
  Conviction     : 68%
--------------------------------------------------------------
  Reference price: 218.4500
  Trade quantity : 84.1200 units
  Target position: 84.1200 units
  Notional       : 18,372.10
  Target leverage: 0.55x
  Stop-loss      : 205.1100
  Take-profit    : -
--------------------------------------------------------------
  Realized vol   : 17.40%
  ADX            : 31.20
  Z-score        : 1.05
  RSI            : 61.30
--------------------------------------------------------------
  Rationale      : trend-follow long (ADX=31.20)
  Sizing         : volW=0.86 qVol=393 qRisk=84 -> lev=0.55
+------------------------------------------------------------+
```

Use `--json` for machine-readable output to pipe into your execution script.
**This module never sends orders itself** — wiring it to a broker API is a
deliberate, separate step you control.

---

## Risk management (the part that keeps you solvent)

Position size is the **most conservative** of three independent constraints,
then scaled by signal conviction:

1. **Volatility targeting** — scale exposure so the position's expected annual
   volatility ≈ `target_annual_vol`. Bigger in calm markets, smaller in stressed.
2. **Per-trade risk cap** — never risk more than `risk_per_trade` of equity
   between entry and the protective stop (the classic "2% rule").
3. **Leverage cap** — gross notional ≤ `max_leverage × equity`.

Plus:

* **ATR-based stops** that adapt to current volatility.
* **Chandelier trailing stop** for trend trades (trails from the best price
  since entry, so normal pullbacks don't eject you). Mean-reversion trades exit
  at the mean instead.
* **Drawdown circuit breaker** — blocks new entries once equity drawdown exceeds
  `max_drawdown_halt`.
* **Crisis risk-off** — flat during volatility crises.

---

## No look-ahead bias

Backtest realism is enforced structurally, not by convention:

* Every indicator is **causal** — value at bar *i* uses only bars `0..i`. This is
  verified by a *prefix-invariance* unit test (adding future bars must not change
  past indicator values).
* Decisions are made on bar *i*'s **close** and filled at bar *i+1*'s **open**.
* Fills include **slippage** and **commission**; stops/targets are checked
  **intrabar** and are gap-aware (a gap through a stop fills at the open).

---

## Performance profile (honest)

Backtested on the six built-in synthetic regimes, averaged across 7 random seeds
(default config). These are *random* stress scenarios, not real data — the point
is the **risk-adjusted behavior**, not the absolute numbers:

| Scenario | Sharpe | Character                                                    |
|----------|:------:|--------------------------------------------------------------|
| crisis   |  ~1.1  | **Grows capital while a crashing asset goes to zero.**       |
| chop     |  ~0.7  | Mean-reversion + slope-filtered trend keeps it positive.     |
| bull     |  ~0.2+ | Participates in trends with small drawdowns.                 |
| bear     |  ~0.2  | Profits modestly from the short side; avoids the worst.      |
| calm/mixed | ~0    | Near-flat in low-signal noise (correctly does little).       |

The edge is strongest exactly where it matters for the stated goal — **volatile
and crisis markets** — and the system stays near-flat (rather than bleeding) when
there is no signal. Max drawdowns are a few percent versus buy-and-hold's −75% to
−100% in the bear/crisis scenarios. This is the classic, defensible trend +
crisis-avoidance profile. **A system that looked great on random noise would be
overfit.**

> Tune the parameters to *your* instrument and timeframe with the backtester
> before trading. Defaults are sensible starting points, not magic numbers.

---

## Configuration

All parameters live in `StrategyConfig` (`quantlib/core/config.py`) and can be
loaded from / saved to JSON (`configs/default.json` is provided):

```bash
python examples/run_backtest.py --csv mydata.csv --config configs/default.json
```

Key dials: `target_annual_vol`, `risk_per_trade`, `max_leverage`,
`atr_stop_mult`, `atr_trail_mult`, `max_drawdown_halt`, the regime thresholds
(`adx_trend_min`, `vol_*_ratio`), and the trend-quality filter
(`trend_min_slope_atr`). The config self-validates and rejects inconsistent
settings.

---

## Project layout

```
quant_system/
├── quantlib/
│   ├── core/         types (Bar, Signal, Order, Position, Trade) + config
│   ├── data/         CSVFeed (real data) + regime-switching synthetic generator
│   ├── indicators/   causal EMA/ATR/ADX/RSI/Bollinger + MarketFeatures bundle
│   ├── regime/       VolatilityRegimeDetector
│   ├── strategy/     AdaptiveVolatilityStrategy
│   ├── risk/         RiskManager (sizing, stops, circuit breaker)
│   ├── execution/    Portfolio accounting + PaperBroker (slippage/commission)
│   ├── backtest/     event-driven engine + performance metrics
│   └── live/         SignalGenerator (the live decision)
├── examples/         run_backtest.py · generate_signal.py · make_sample_data.py
├── configs/          default.json
├── data/             sample_*.csv (generated)
└── tests/            test_quant.py (unittest, incl. no-look-ahead test)
```

---

## Going live (integration checklist)

1. Pull your latest bars into a CSV (or adapt `quantlib/data/feed.py` to your API).
2. Run `SignalGenerator.generate(bars, equity=..., current_position=...)`.
3. Translate the returned `TradingDecision` into your broker's order
   (market/limit), attaching the provided `stop_loss` / `take_profit`.
4. Schedule it once per bar. Persist your position + peak equity between runs so
   the drawdown circuit breaker and trailing stops carry state.

---

## Disclaimer

This software is provided for research and educational purposes only. It is not
financial advice. Trading involves substantial risk of loss. Backtested results
do not guarantee future performance. Validate thoroughly on your own data and
risk-test before deploying any capital.
