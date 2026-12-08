"""Read-only public market-data client for KCEX futures.

Only HTTP GET market-data routes are used. No order endpoints or API keys.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import config


class KcexAPIError(RuntimeError):
    """Raised when a public KCEX market-data response cannot be used."""


class KcexClient:
    def __init__(self) -> None:
        self.bases = config.API_BASES
        self.last_base = ""
        self._rate_lock = threading.Lock()
        self._next_slot = 0.0

    def _throttle(self) -> None:
        """Shared limiter so parallel threads never exceed MAX_REQUESTS_PER_SECOND."""
        gap = 1.0 / max(0.5, config.MAX_REQUESTS_PER_SECOND)
        with self._rate_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + gap
        if wait > 0:
            time.sleep(wait)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        errors: list[str] = []
        for attempt in range(config.HTTP_RETRIES):
            for base in self.bases:
                url = base + path
                if params:
                    url = f"{url}?{urllib.parse.urlencode(params)}"
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "KCEX-Futures-Signal-Scanner/2.0", "Accept": "application/json"},
                    method="GET",
                )
                self._throttle()
                try:
                    with urllib.request.urlopen(request, timeout=config.HTTP_TIMEOUT_SECONDS) as response:
                        payload = json.loads(response.read().decode("utf-8", "replace"))
                    if isinstance(payload, dict) and payload.get("success") is False:
                        errors.append(
                            f"{base}{path}: code={payload.get('code')} "
                            f"message={payload.get('message') or payload.get('msg')}"
                        )
                        continue
                    self.last_base = base
                    return payload
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", "replace")[:150]
                    errors.append(f"{base}{path}: HTTP {exc.code} {body}")
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    errors.append(f"{base}{path}: {type(exc).__name__}: {exc}")
            if attempt < config.HTTP_RETRIES - 1:
                time.sleep(min(8.0, 0.8 * (2 ** attempt)))
        raise KcexAPIError(" | ".join(errors[-3:]) or f"No API base configured for {path}")

    @staticmethod
    def _unwrap(payload: Any) -> Any:
        # Handle one or more common response envelopes without discarding rows.
        for _ in range(4):
            if not isinstance(payload, dict):
                break
            next_payload = None
            for key in ("data", "result"):
                if key in payload and payload[key] is not None:
                    next_payload = payload[key]
                    break
            if next_payload is None or next_payload is payload:
                break
            payload = next_payload
        return payload

    @staticmethod
    def _extract_rows(payload: Any, collection_keys: tuple[str, ...], label: str) -> list[dict[str, Any]]:
        payload = KcexClient._unwrap(payload)
        if isinstance(payload, dict):
            for key in collection_keys:
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
            else:
                # Some ticker endpoints return {SYMBOL: {...}, ...}.
                if "symbol" in payload:
                    payload = [payload]
                else:
                    converted: list[dict[str, Any]] = []
                    for symbol, value in payload.items():
                        if isinstance(value, dict):
                            item = dict(value)
                            item.setdefault("symbol", symbol)
                            converted.append(item)
                    payload = converted
        if not isinstance(payload, list):
            raise KcexAPIError(f"Unexpected {label} response: {str(payload)[:300]}")
        rows = [row for row in payload if isinstance(row, dict)]
        if not rows:
            raise KcexAPIError(f"KCEX returned an empty or unrecognized {label} list")
        return rows

    def get_contracts(self) -> list[dict[str, Any]]:
        payload = self._get("/contract/detail")
        return self._extract_rows(
            payload,
            ("list", "contracts", "items", "rows", "symbols"),
            "contracts",
        )

    def get_tickers(self) -> list[dict[str, Any]]:
        payload = self._get("/contract/ticker")
        return self._extract_rows(
            payload,
            ("list", "tickers", "items", "rows"),
            "tickers",
        )

    def get_orderbook(self, symbol: str, limit: int = 20) -> Any:
        """Best-effort KCEX public depth snapshot; unsupported routes return None."""
        encoded = urllib.parse.quote(str(symbol), safe="_")
        try:
            return self._unwrap(self._get(f"/contract/depth_commits/{encoded}/{int(limit)}"))
        except KcexAPIError:
            return None

    def get_recent_trades(self, symbol: str) -> Any:
        """Best-effort KCEX public recent-trades tape; unsupported routes return None."""
        encoded = urllib.parse.quote(str(symbol), safe="_")
        try:
            return self._unwrap(self._get(f"/contract/deals/{encoded}"))
        except KcexAPIError:
            return None

    def get_klines(self, symbol: str, interval: str, limit: int) -> list[dict[str, float]]:
        """Fetch and normalize completed candles (1m, 5m, 15m or 1h)."""
        interval_seconds = {"Min1": 60, "Min5": 300, "Min15": 900, "Min60": 3600}[interval]
        now = int(time.time())
        start = now - interval_seconds * (limit + 3)
        path = f"/contract/kline/{urllib.parse.quote(symbol, safe='_')}"
        payload = self._unwrap(
            self._get(path, {"interval": interval, "start": start, "end": now})
        )

        rows: list[dict[str, float]] = []
        if isinstance(payload, dict) and all(
            key in payload for key in ("time", "open", "high", "low", "close")
        ):
            arrays = [payload.get(key, []) for key in ("time", "open", "high", "low", "close")]
            volume = payload.get("vol", payload.get("volume", []))
            count = min(len(values) for values in arrays)
            for i in range(count):
                try:
                    rows.append({
                        "time": float(arrays[0][i]),
                        "open": float(arrays[1][i]),
                        "high": float(arrays[2][i]),
                        "low": float(arrays[3][i]),
                        "close": float(arrays[4][i]),
                        "volume": float(volume[i]) if i < len(volume) else 0.0,
                    })
                except (TypeError, ValueError):
                    continue
        elif isinstance(payload, list):
            for item in payload:
                try:
                    if isinstance(item, dict):
                        row = {
                            "time": float(item.get("time", item.get("t"))),
                            "open": float(item.get("open", item.get("o"))),
                            "high": float(item.get("high", item.get("h"))),
                            "low": float(item.get("low", item.get("l"))),
                            "close": float(item.get("close", item.get("c"))),
                            "volume": float(item.get("vol", item.get("volume", item.get("v", 0)))),
                        }
                    elif isinstance(item, list) and len(item) >= 6:
                        row = {
                            "time": float(item[0]), "open": float(item[1]),
                            "high": float(item[2]), "low": float(item[3]),
                            "close": float(item[4]), "volume": float(item[5]),
                        }
                    else:
                        continue
                    rows.append(row)
                except (TypeError, ValueError):
                    continue
        else:
            raise KcexAPIError(
                f"Unexpected kline response for {symbol}: {str(payload)[:300]}"
            )

        for row in rows:
            if row["time"] > 10_000_000_000:
                row["time"] /= 1000.0
        rows.sort(key=lambda row: row["time"])
        rows = [row for row in rows if row["time"] + interval_seconds <= now]
        if len(rows) < 80:
            raise KcexAPIError(
                f"Only {len(rows)} completed {interval} candles for {symbol}; at least 80 required"
            )
        return rows[-limit:]

    def get_klines_range(self, symbol: str, interval: str, start: int, end: int,
                         chunk: int = 900) -> list[dict[str, float]]:
        """Historical candles in [start, end] (unix seconds), fetched in chunks. Used by backtest.py."""
        step = {"Min1": 60, "Min5": 300, "Min15": 900, "Min60": 3600}[interval]
        path = f"/contract/kline/{urllib.parse.quote(symbol, safe='_')}"
        collected: dict[float, dict[str, float]] = {}
        cursor = int(start)
        while cursor < end:
            chunk_end = min(int(end), cursor + step * chunk)
            payload = self._unwrap(self._get(path, {"interval": interval, "start": cursor, "end": chunk_end}))
            rows = self._parse_kline_payload(payload, symbol)
            for row in rows:
                collected[row["time"]] = row
            cursor = chunk_end + step
        return sorted(collected.values(), key=lambda r: r["time"])

    @staticmethod
    def _parse_kline_payload(payload: Any, symbol: str) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        if isinstance(payload, dict) and all(k in payload for k in ("time", "open", "high", "low", "close")):
            arrays = [payload.get(k, []) for k in ("time", "open", "high", "low", "close")]
            volume = payload.get("vol", payload.get("volume", []))
            for i in range(min(len(v) for v in arrays)):
                try:
                    rows.append({"time": float(arrays[0][i]), "open": float(arrays[1][i]),
                                 "high": float(arrays[2][i]), "low": float(arrays[3][i]),
                                 "close": float(arrays[4][i]),
                                 "volume": float(volume[i]) if i < len(volume) else 0.0})
                except (TypeError, ValueError):
                    continue
        elif isinstance(payload, list):
            for item in payload:
                try:
                    if isinstance(item, dict):
                        rows.append({"time": float(item.get("time", item.get("t"))),
                                     "open": float(item.get("open", item.get("o"))),
                                     "high": float(item.get("high", item.get("h"))),
                                     "low": float(item.get("low", item.get("l"))),
                                     "close": float(item.get("close", item.get("c"))),
                                     "volume": float(item.get("vol", item.get("volume", item.get("v", 0))))})
                    elif isinstance(item, list) and len(item) >= 6:
                        rows.append({"time": float(item[0]), "open": float(item[1]), "high": float(item[2]),
                                     "low": float(item[3]), "close": float(item[4]), "volume": float(item[5])})
                except (TypeError, ValueError):
                    continue
        else:
            raise KcexAPIError(f"Unexpected kline response for {symbol}: {str(payload)[:300]}")
        for row in rows:
            if row["time"] > 10_000_000_000:
                row["time"] /= 1000.0
        return rows


def number(row: dict[str, Any], *keys: str, default: float | None = None) -> float | None:
    for key in keys:
        value = row.get(key)
        if value is None or value == "":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return default


def normalize_symbol(value: Any) -> str:
    """Normalize forms such as BTC_USDT, BTC/USDT and BTCUSDT/USDT."""
    symbol = str(value or "").upper().strip().replace(" ", "")
    if not symbol:
        return ""
    if symbol.endswith(":USDT"):
        symbol = symbol[:-5]
    for separator in ("_", "/", "-", ":"):
        symbol = symbol.replace(separator, "")
    # Some feeds report contract notation like APTUSDT/USDT.
    while symbol.endswith("USDTUSDT"):
        symbol = symbol[:-4]
    return symbol


def normalize_change_pct(ticker: dict[str, Any]) -> float | None:
    # KCEX/MEXC riseFallRate is a fraction; the explicit *Percent fields are
    # already percentage values. Never guess based on magnitude: +1.0% must
    # not accidentally become +100%.
    for key in ("riseFallRate", "rise_fall_rate"):
        value = number(ticker, key)
        if value is not None:
            return value * 100.0
    return number(ticker, "priceChangePercent", "changePercent", "change_pct")


def normalize_ticker(ticker: dict[str, Any]) -> dict[str, Any] | None:
    raw_symbol = str(ticker.get("symbol", "")).strip()
    symbol = normalize_symbol(raw_symbol)
    if not symbol:
        return None

    # amount24 is the quote-turnover field used by the existing KCEX route.
    # Do not use volume24: that is contract/base quantity, not USDT turnover.
    turnover = number(
        ticker,
        "amount24", "quoteVolume", "quote_volume", "quoteVolume24h",
        "turnover24", "turnover", "quoteTurnover",
    )
    last = number(ticker, "lastPrice", "last", "price")
    if last is not None and last <= 0:
        last = None

    funding = number(ticker, "fundingRate", "funding_rate")
    return {
        "symbol": symbol,
        "exchange_symbol": raw_symbol,
        "last_price": last,
        "change_pct": normalize_change_pct(ticker),
        "turnover_usdt": turnover,
        "high_24h": number(ticker, "high24Price", "high", "highPrice"),
        "low_24h": number(ticker, "lower24Price", "low", "lowPrice"),
        "funding_rate": funding,
        "open_interest": number(ticker, "holdVol", "openInterest", "open_interest"),
        "bid": number(ticker, "bid1", "bidPrice", "bid"),
        "ask": number(ticker, "ask1", "askPrice", "ask"),
        "bid_size": number(ticker, "bid1Vol", "bidQty", "bidVolume", "bid_size"),
        "ask_size": number(ticker, "ask1Vol", "askQty", "askVolume", "ask_size"),
        "timestamp": number(ticker, "timestamp", "ts"),
    }
