"""Historical candle sources for backtest.py.

KCEX may not keep old 5-minute history. As a fallback (and as an independent check on
a different exchange) candles come from Binance's public data dump
(https://data.binance.vision, USD-M futures monthly klines). Only public files are read.
"""
from __future__ import annotations

import csv
import io
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from typing import Any, Callable

VISION_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
    "DOTUSDT", "LTCUSDT", "BCHUSDT", "ATOMUSDT", "UNIUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT",
    "OPUSDT", "INJUSDT", "FILUSDT", "SUIUSDT", "ETCUSDT", "TRXUSDT", "AAVEUSDT", "1000PEPEUSDT",
    "XLMUSDT", "ALGOUSDT", "HBARUSDT", "ICPUSDT", "RUNEUSDT", "MKRUSDT",
]
VISION_INTERVALS = {"Min5": "5m", "Min15": "15m", "Min60": "1h"}
VISION_URL = "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/{iv}/{sym}-{iv}-{y}-{m:02d}.zip"


def month_range(start_ts: float, end_ts: float) -> list[tuple[int, int]]:
    """All (year, month) pairs that touch [start_ts, end_ts] (UTC)."""
    a = datetime.fromtimestamp(start_ts, tz=timezone.utc)
    b = datetime.fromtimestamp(end_ts, tz=timezone.utc)
    out, y, m = [], a.year, a.month
    while (y, m) <= (b.year, b.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _to_seconds(value: float) -> float:
    if value > 1e14:      # microseconds
        return value / 1e6
    if value > 1e11:      # milliseconds
        return value / 1e3
    return value


def parse_vision_zip(blob: bytes) -> list[dict[str, float]]:
    """Parse one monthly kline zip (CSV inside, with or without header)."""
    rows: list[dict[str, float]] = []
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            for line in csv.reader(io.TextIOWrapper(handle, encoding="utf-8")):
                if len(line) < 6:
                    continue
                try:
                    rows.append({
                        "time": _to_seconds(float(line[0])), "open": float(line[1]), "high": float(line[2]),
                        "low": float(line[3]), "close": float(line[4]), "volume": float(line[5]),
                    })
                except ValueError:
                    continue  # header row
    return rows


def fetch_vision_month(symbol: str, interval: str, year: int, month: int, retries: int = 3) -> list[dict[str, float]] | None:
    """Download one month. Returns None if the file does not exist (symbol not listed yet)."""
    url = VISION_URL.format(sym=symbol, iv=interval, y=year, m=month)
    delay = 2.0
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "kcex-backtest/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return parse_vision_zip(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return None
            if attempt >= retries:
                raise
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile):
            if attempt >= retries:
                raise
        time.sleep(delay)
        delay *= 2
    return None


def load_vision_symbol(symbol: str, start: int, end: int, warm_days: float = 12.0,
                       fetch: Callable[..., Any] = fetch_vision_month) -> dict[str, list[dict[str, float]]] | None:
    """Return {"Min5": rows, "Min15": rows, "Min60": rows} covering [start - warm, end]."""
    first = start - int(warm_days * 86400)
    out: dict[str, list[dict[str, float]]] = {}
    for key, interval in VISION_INTERVALS.items():
        collected: dict[float, dict[str, float]] = {}
        for year, month in month_range(first, end):
            rows = fetch(symbol, interval, year, month)
            if rows:
                for row in rows:
                    if first <= row["time"] <= end:
                        collected[row["time"]] = row
        ordered = sorted(collected.values(), key=lambda r: r["time"])
        if len(ordered) < 80:
            return None
        out[key] = ordered
    return out
