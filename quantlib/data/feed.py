"""
Data feeds.

``CSVFeed`` is the production entry point: point it at a CSV exported from any
broker / exchange / data vendor (Binance, Interactive Brokers, Yahoo, Alpha
Vantage, MetaTrader, ...) and it returns a clean, time-sorted list of ``Bar``
objects with validation. Column names are auto-detected case-insensitively.

The interface is intentionally a plain ``Iterable[Bar]`` so the same code path
serves backtests, paper trading and live trading.
"""
from __future__ import annotations

import csv
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence

from ..core.types import Bar


# Common header aliases seen across vendors -> canonical field.
_ALIASES: Dict[str, str] = {
    "timestamp": "timestamp", "time": "timestamp", "date": "timestamp",
    "datetime": "timestamp", "date/time": "timestamp", "open_time": "timestamp",
    "open": "open", "o": "open",
    "high": "high", "h": "high",
    "low": "low", "l": "low",
    "close": "close", "c": "close", "adj close": "close", "adj_close": "close",
    "price": "close", "last": "close",
    "volume": "volume", "vol": "volume", "v": "volume", "qty": "volume",
}

# Timestamp formats tried in order (covers ISO, common date, and epoch handled separately).
_TS_FORMATS: Sequence[str] = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y",
)


def parse_timestamp(raw: str) -> datetime:
    """Parse a timestamp from a string, supporting ISO strings and epoch seconds/ms."""
    raw = raw.strip()
    # Epoch (seconds or milliseconds)?
    if raw.isdigit():
        val = int(raw)
        if val > 10_000_000_000:  # milliseconds
            val //= 1000
        return datetime.utcfromtimestamp(val)
    # Try ISO 8601 first (handles offsets / fractional seconds on 3.7+).
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        pass
    for fmt in _TS_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized timestamp format: {raw!r}")


class CSVFeed:
    """Load OHLCV bars from a CSV file with header auto-detection and validation."""

    def __init__(self, path: str):
        self.path = path

    def load(self) -> List[Bar]:
        with open(self.path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError(f"Empty CSV file: {self.path}")

            col_index = self._map_columns(header)
            bars: List[Bar] = []
            for line_no, row in enumerate(reader, start=2):
                if not row or all(not c.strip() for c in row):
                    continue
                try:
                    bar = self._row_to_bar(row, col_index)
                except (ValueError, IndexError) as exc:
                    raise ValueError(f"{self.path}:{line_no}: {exc}") from exc
                bars.append(bar)

        if not bars:
            raise ValueError(f"No data rows found in {self.path}")

        bars.sort(key=lambda b: b.timestamp)
        _assert_strictly_increasing(bars, self.path)
        return bars

    # -- internals ---------------------------------------------------- #
    @staticmethod
    def _map_columns(header: Sequence[str]) -> Dict[str, int]:
        mapping: Dict[str, int] = {}
        for idx, name in enumerate(header):
            canon = _ALIASES.get(name.strip().lower())
            if canon and canon not in mapping:
                mapping[canon] = idx
        missing = [c for c in ("timestamp", "open", "high", "low", "close") if c not in mapping]
        if missing:
            raise ValueError(
                f"CSV missing required columns {missing}. Found header: {list(header)}"
            )
        return mapping

    @staticmethod
    def _row_to_bar(row: Sequence[str], cols: Dict[str, int]) -> Bar:
        ts = parse_timestamp(row[cols["timestamp"]])
        volume = 0.0
        if "volume" in cols:
            v = row[cols["volume"]].strip()
            volume = float(v) if v else 0.0
        return Bar(
            timestamp=ts,
            open=float(row[cols["open"]]),
            high=float(row[cols["high"]]),
            low=float(row[cols["low"]]),
            close=float(row[cols["close"]]),
            volume=volume,
        )


def write_csv(path: str, bars: Iterable[Bar]) -> None:
    """Persist bars to a canonical CSV (useful for saving generated/sample data)."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for b in bars:
            writer.writerow([
                b.timestamp.isoformat(),
                f"{b.open:.6f}", f"{b.high:.6f}", f"{b.low:.6f}",
                f"{b.close:.6f}", f"{b.volume:.4f}",
            ])


def _assert_strictly_increasing(bars: Sequence[Bar], path: str) -> None:
    prev: Optional[datetime] = None
    for b in bars:
        if prev is not None and b.timestamp == prev:
            raise ValueError(f"{path}: duplicate timestamp {b.timestamp}")
        prev = b.timestamp
