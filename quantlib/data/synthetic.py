"""
Synthetic market data generator.

Produces realistic OHLCV series using a Markov **regime-switching** model with
**stochastic volatility** and crisis **jumps**. This lets us validate that the
strategy behaves sensibly across the full spectrum of volatile-market scenarios
(calm drift, strong trends, choppy ranges, and crashes) before risking capital.

Pure ``random`` (Mersenne Twister) - no numpy required. Seedable & reproducible.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Sequence, Tuple

from ..core.types import Bar


@dataclass
class RegimeParams:
    """Per-regime daily (per-bar) dynamics, expressed in *log* terms."""

    name: str
    drift: float           # mean per-bar log return
    vol: float             # per-bar log-return volatility (std)
    jump_prob: float = 0.0  # probability of a discrete jump on a bar
    jump_vol: float = 0.0   # std of the jump size (log)
    mean_revert: float = 0.0  # pull toward a slow anchor (0 = none, ~0.05 = choppy)


# A compact but expressive regime set.
DEFAULT_REGIMES: Dict[str, RegimeParams] = {
    "CALM":   RegimeParams("CALM", drift=0.0003, vol=0.007),
    "BULL":   RegimeParams("BULL", drift=0.0012, vol=0.013),
    "BEAR":   RegimeParams("BEAR", drift=-0.0010, vol=0.018),
    "CHOP":   RegimeParams("CHOP", drift=0.0, vol=0.011, mean_revert=0.05),
    "CRISIS": RegimeParams("CRISIS", drift=-0.0035, vol=0.045, jump_prob=0.10, jump_vol=0.06),
}

# Row-stochastic transition matrix. High diagonal => regimes persist (realistic).
# Order must match DEFAULT_REGIMES keys.
DEFAULT_TRANSITIONS: Dict[str, Dict[str, float]] = {
    "CALM":   {"CALM": 0.94, "BULL": 0.03, "BEAR": 0.01, "CHOP": 0.015, "CRISIS": 0.005},
    "BULL":   {"CALM": 0.04, "BULL": 0.90, "BEAR": 0.02, "CHOP": 0.03, "CRISIS": 0.01},
    "BEAR":   {"CALM": 0.03, "BULL": 0.02, "BEAR": 0.88, "CHOP": 0.04, "CRISIS": 0.03},
    "CHOP":   {"CALM": 0.05, "BULL": 0.03, "BEAR": 0.03, "CHOP": 0.88, "CRISIS": 0.01},
    "CRISIS": {"CALM": 0.04, "BULL": 0.02, "BEAR": 0.14, "CHOP": 0.05, "CRISIS": 0.75},
}


class SyntheticFeed:
    """Generate a regime-switching synthetic price series."""

    def __init__(
        self,
        n_bars: int = 1500,
        start_price: float = 100.0,
        start: datetime = datetime(2018, 1, 1),
        bar_delta: timedelta = timedelta(days=1),
        seed: int = 7,
        regimes: Dict[str, RegimeParams] = None,
        transitions: Dict[str, Dict[str, float]] = None,
        initial_regime: str = "CALM",
    ):
        self.n_bars = n_bars
        self.start_price = start_price
        self.start = start
        self.bar_delta = bar_delta
        self.rng = random.Random(seed)
        self.regimes = regimes or DEFAULT_REGIMES
        self.transitions = transitions or DEFAULT_TRANSITIONS
        self.initial_regime = initial_regime
        # Realized regime path (handy for diagnostics / labeling).
        self.regime_path: List[str] = []

    def _next_regime(self, current: str) -> str:
        row = self.transitions[current]
        r = self.rng.random()
        cum = 0.0
        for name, p in row.items():
            cum += p
            if r <= cum:
                return name
        return current  # numerical safety

    def generate(self) -> List[Bar]:
        bars: List[Bar] = []
        price = self.start_price
        log_anchor = math.log(price)  # slow anchor for mean-reverting (CHOP) regimes
        regime = self.initial_regime
        ts = self.start

        for _ in range(self.n_bars):
            params = self.regimes[regime]

            # Slow-moving anchor follows price with inertia; used by mean reversion.
            log_price = math.log(price)
            log_anchor += 0.02 * (log_price - log_anchor)

            # Core diffusion term.
            shock = self.rng.gauss(0.0, params.vol)
            mr_term = params.mean_revert * (log_anchor - log_price)
            ret = params.drift + mr_term + shock

            # Discrete jump (crashes / gaps) - jumps skew negative in this design.
            if params.jump_prob > 0 and self.rng.random() < params.jump_prob:
                ret += -abs(self.rng.gauss(0.0, params.jump_vol))

            new_price = price * math.exp(ret)

            bar = self._make_bar(ts, price, new_price, params.vol)
            bars.append(bar)
            self.regime_path.append(regime)

            price = new_price
            regime = self._next_regime(regime)
            ts += self.bar_delta

        return bars

    def _make_bar(self, ts: datetime, prev_close: float, close: float, vol: float) -> Bar:
        """Build a plausible OHLC bar around the open->close move."""
        # Open gaps slightly from previous close.
        open_ = prev_close * math.exp(self.rng.gauss(0.0, vol * 0.25))
        hi = max(open_, close)
        lo = min(open_, close)
        # Intrabar extension proportional to vol.
        wick = abs(self.rng.gauss(0.0, vol)) + abs(self.rng.gauss(0.0, vol))
        high = hi * math.exp(wick * 0.6)
        low = lo * math.exp(-wick * 0.6)
        # Volume loosely scales with volatility.
        base_vol = 1_000_000.0
        volume = base_vol * math.exp(self.rng.gauss(0.0, 0.4)) * (1.0 + 20.0 * vol)
        return Bar(
            timestamp=ts,
            open=round(open_, 6),
            high=round(high, 6),
            low=round(low, 6),
            close=round(close, 6),
            volume=round(volume, 2),
        )


def make_scenario(name: str, n_bars: int = 600, seed: int = 7) -> List[Bar]:
    """
    Convenience factory for canonical stress scenarios.

    Scenarios: ``calm``, ``bull``, ``bear``, ``chop``, ``crisis``, ``mixed``.
    """
    name = name.lower()
    common = dict(n_bars=n_bars, seed=seed)

    if name == "mixed":
        return SyntheticFeed(initial_regime="CALM", **common).generate()

    if name not in ("calm", "bull", "bear", "chop", "crisis"):
        raise ValueError(f"Unknown scenario {name!r}")

    initial = name.upper()
    # For a genuinely "pure" scenario, make the target regime dominant from
    # *every* state (not just its own row), so the series actually expresses
    # that regime's dynamics instead of wandering off into other regimes.
    leak = 0.01
    names = list(DEFAULT_REGIMES.keys())
    transitions = {
        state: {tgt: leak for tgt in names} for state in names
    }
    for state in names:
        transitions[state][initial] = 1.0 - leak * (len(names) - 1)
    return SyntheticFeed(initial_regime=initial, transitions=transitions, **common).generate()
