"""Read-only public futures client with MEXC default and KCEX optional source.

MEXC is used by default because KCEX can return HTTP 403 to cloud runners.
Both integrations use public GET endpoints only; no trading keys or order
endpoints are used. The return shapes remain normalized for the scanner.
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


# Internal interval names used across the project -> KCEX kline interval names.
INTERVALS = {
    "Min1": ("1m", 60),
    "Min5": ("5m", 300),
    "Min15": ("15m", 900),
    "Min30": ("30m", 1800),
    "Min60": ("60m", 3600),
    "Hour4": ("4h", 14400),
}

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def api_symbol_of(symbol: str) -> str:
    """KCEX public API symbols look like BTCUSDT (no separator)."""
    return normalize_symbol(symbol)


class KcexClient:
    def __init__(self) -> None:
        self.bases = config.API_BASES
        self.last_base = ""
        self._rate_lock = threading.Lock()
        self._next_slot = 0.0
        # MEXC public futures data is the default source. Set MARKET_DATA_PROVIDER=KCEX
        # to try KCEX first, or AUTO to use KCEX with automatic MEXC fallback.
        self._primary_down = config.MARKET_DATA_PROVIDER == "MEXC"
        self.using_fallback = self._primary_down

    def _throttle(self) -> None:
        """Shared limiter so parallel threads never exceed MAX_REQUESTS_PER_SECOND."""
        gap = 1.0 / max(0.5, config.MAX_REQUESTS_PER_SECOND)
        with self._rate_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + gap
        if wait > 0:
            time.sleep(wait)

    @staticmethod
    def _is_error_payload(payload: Any) -> str | None:
        """KCEX errors look like {"code": 700004, "msg": "..."}."""
        if not isinstance(payload, dict):
            return None
        if payload.get("success") is False:
            return f"code={payload.get('code')} message={payload.get('message') or payload.get('msg')}"
        if "code" in payload and ("msg" in payload or "message" in payload):
            code = payload.get("code")
            if str(code) not in {"0", "200", "None", ""}:
                return f"code={code} message={payload.get('msg') or payload.get('message')}"
        return None

    def _get(self, path: str, params: dict[str, Any] | None = None, bases: list[str] | None = None) -> Any:
        errors: list[str] = []
        for attempt in range(config.HTTP_RETRIES):
            for base in (bases or self.bases):
                url = base + path
                if params:
                    url = f"{url}?{urllib.parse.urlencode(params)}"
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
                    method="GET",
                )
                self._throttle()
                try:
                    with urllib.request.urlopen(request, timeout=config.HTTP_TIMEOUT_SECONDS) as response:
                        payload = json.loads(response.read().decode("utf-8", "replace"))
                    problem = self._is_error_payload(payload)
                    if problem:
                        errors.append(f"{base}{path}: {problem}")
                        continue
                    self.last_base = base
                    return payload
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", "replace")[:150].replace("\n", " ")
                    hint = " (blocked by KCEX firewall: see CONNECTION_FA.txt)" if exc.code in (403, 451) else ""
                    errors.append(f"{base}{path}: HTTP {exc.code}{hint} {body}")
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    errors.append(f"{base}{path}: {type(exc).__name__}: {exc}")
            if attempt < config.HTTP_RETRIES - 1:
                time.sleep(min(8.0, 0.8 * (2 ** attempt)))
        raise KcexAPIError(" | ".join(errors[-3:]) or f"No API base configured for {path}")

    @staticmethod
    def _unwrap(payload: Any) -> Any:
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

    def ping(self) -> bool:
        self._get("/ping")
        return True

    # ------------------------------------------------------------------ lists
    @staticmethod
    def _contract_from_symbol_info(info: dict[str, Any]) -> dict[str, Any] | None:
        raw = str(info.get("symbol", "")).strip()
        symbol = normalize_symbol(raw)
        if not symbol:
            return None
        status = str(info.get("status", "")).strip().upper()
        active = status in {"", "ENABLED", "ENABLE", "TRADING", "ONLINE", "1", "TRUE"}
        quote = str(info.get("quoteAsset") or info.get("targetCurrency") or "").upper().strip()
        base = str(info.get("baseAsset") or info.get("baseCurrency") or "").upper().strip()
        if not quote and symbol.endswith("USDT"):
            quote = "USDT"
        if not base and quote and symbol.endswith(quote):
            base = symbol[: -len(quote)]
        return {
            "symbol": symbol, "baseCoin": base, "quoteCoin": quote, "settleCoin": quote,
            "state": 0 if active else 1, "status": status or "ENABLED",
        }

    def _get_contracts_kcex(self) -> list[dict[str, Any]]:
        """All tradable USDT markets. Falls back to the ticker list if exchangeInfo fails."""
        contracts: list[dict[str, Any]] = []
        try:
            payload = self._get("/exchangeInfo")
            symbols = payload.get("symbols") if isinstance(payload, dict) else None
            if isinstance(symbols, dict):
                symbols = [symbols]
            for info in symbols or []:
                if isinstance(info, dict):
                    item = self._contract_from_symbol_info(info)
                    if item:
                        contracts.append(item)
        except KcexAPIError as exc:
            print(f"KCEX exchangeInfo unavailable, using ticker list instead: {exc}")
        if contracts:
            return contracts
        for row in self._get_tickers_kcex():
            item = self._contract_from_symbol_info({"symbol": row.get("symbol")})
            if item:
                contracts.append(item)
        if not contracts:
            raise KcexAPIError("KCEX returned no markets")
        return contracts

    def _get_tickers_kcex(self) -> list[dict[str, Any]]:
        payload = self._unwrap(self._get("/ticker/24hr"))
        if isinstance(payload, dict):
            payload = [payload] if "symbol" in payload else [
                {**v, "symbol": k} for k, v in payload.items() if isinstance(v, dict)
            ]
        if not isinstance(payload, list):
            raise KcexAPIError(f"Unexpected tickers response: {str(payload)[:300]}")
        rows = [row for row in payload if isinstance(row, dict)]
        if not rows:
            raise KcexAPIError("KCEX returned an empty ticker list")
        return rows

    # ------------------------------------------------------- order flow (best effort)
    def _get_orderbook_kcex(self, symbol: str, limit: int = 20) -> Any:
        try:
            return self._unwrap(self._get("/depth", {"symbol": api_symbol_of(symbol), "limit": int(limit)}))
        except KcexAPIError:
            return None

    def _get_recent_trades_kcex(self, symbol: str) -> Any:
        try:
            return self._unwrap(self._get("/trades", {"symbol": api_symbol_of(symbol), "limit": 500}))
        except KcexAPIError:
            return None

    # ------------------------------------------------------------------ candles
    @staticmethod
    def _parse_kline_payload(payload: Any, symbol: str) -> list[dict[str, float]]:
        """KCEX row: [openTime, open, high, low, close, volume, closeTime, quoteVolume]."""
        if isinstance(payload, dict) and all(k in payload for k in ("time", "open", "high", "low", "close")):
            arrays = [payload[k] for k in ("time", "open", "high", "low", "close")]
            vol = payload.get("vol", payload.get("volume", []))
            out: list[dict[str, float]] = []
            for i in range(min(len(a) for a in arrays)):
                try:
                    out.append({"time": float(arrays[0][i]), "open": float(arrays[1][i]), "high": float(arrays[2][i]),
                                "low": float(arrays[3][i]), "close": float(arrays[4][i]),
                                "volume": float(vol[i]) if i < len(vol) else 0.0})
                except (TypeError, ValueError):
                    continue
            for row in out:
                if row["time"] > 10_000_000_000:
                    row["time"] /= 1000.0
            return out
        if isinstance(payload, dict):
            for key in ("klines", "list", "rows", "items"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise KcexAPIError(f"Unexpected kline response for {symbol}: {str(payload)[:300]}")
        rows: list[dict[str, float]] = []
        for item in payload:
            try:
                if isinstance(item, (list, tuple)) and len(item) >= 6:
                    row = {"time": float(item[0]), "open": float(item[1]), "high": float(item[2]),
                           "low": float(item[3]), "close": float(item[4]), "volume": float(item[5])}
                elif isinstance(item, dict):
                    row = {
                        "time": float(item.get("time", item.get("t", item.get("openTime")))),
                        "open": float(item.get("open", item.get("o"))),
                        "high": float(item.get("high", item.get("h"))),
                        "low": float(item.get("low", item.get("l"))),
                        "close": float(item.get("close", item.get("c"))),
                        "volume": float(item.get("vol", item.get("volume", item.get("v", 0)))),
                    }
                else:
                    continue
            except (TypeError, ValueError):
                continue
            if row["time"] > 10_000_000_000:  # milliseconds -> seconds
                row["time"] /= 1000.0
            rows.append(row)
        return rows

    def _get_klines_kcex(self, symbol: str, interval: str, limit: int) -> list[dict[str, float]]:
        """Fetch and normalize completed candles."""
        name, seconds = INTERVALS[interval]
        sym = api_symbol_of(symbol)
        payload = self._unwrap(self._get("/klines", {
            "symbol": sym, "interval": name, "limit": min(1000, int(limit) + 3),
        }))
        rows = self._parse_kline_payload(payload, symbol)
        rows.sort(key=lambda row: row["time"])
        now = int(time.time())
        rows = [row for row in rows if row["time"] + seconds <= now]  # drop the still-open candle
        if len(rows) < 80:
            raise KcexAPIError(f"Only {len(rows)} completed {interval} candles for {symbol}; at least 80 required")
        return rows[-limit:]

    def _get_klines_range_kcex(self, symbol: str, interval: str, start: int, end: int,
                              chunk: int = 900) -> list[dict[str, float]]:
        """Historical candles in [start, end] (unix seconds), fetched in chunks. Used by backtest.py."""
        name, seconds = INTERVALS[interval]
        sym = api_symbol_of(symbol)
        collected: dict[float, dict[str, float]] = {}
        cursor = int(start)
        chunk = min(chunk, 1000)
        while cursor < end:
            chunk_end = min(int(end), cursor + seconds * chunk)
            payload = self._unwrap(self._get("/klines", {
                "symbol": sym, "interval": name,
                "startTime": cursor * 1000, "endTime": chunk_end * 1000, "limit": 1000,
            }))
            for row in self._parse_kline_payload(payload, symbol):
                collected[row["time"]] = row
            cursor = chunk_end + seconds
        return sorted(collected.values(), key=lambda r: r["time"])


    # ------------------------------------------------------------------ fallback
    # Used only when every KCEX host is unreachable (HTTP 403/451 from a US runner).
    # MEXC futures public API has the same data format as the original KCEX futures routes.
    @staticmethod
    def _fb_symbol(symbol: str) -> str:
        n = normalize_symbol(symbol)
        return n[:-4] + "_USDT" if n.endswith("USDT") else n

    @staticmethod
    def _fb_rows(payload: Any, label: str) -> list[dict[str, Any]]:
        payload = KcexClient._unwrap(payload)
        if isinstance(payload, dict):
            payload = [dict(v, symbol=v.get("symbol", k)) for k, v in payload.items() if isinstance(v, dict)] \
                if "symbol" not in payload else [payload]
        rows = [r for r in payload if isinstance(r, dict)] if isinstance(payload, list) else []
        if not rows:
            raise KcexAPIError(f"fallback source returned no {label}")
        return rows

    def _get_contracts_fb(self) -> list[dict[str, Any]]:
        # Current MEXC documentation exposes /detail/country. Keep the legacy
        # /detail endpoint as a compatibility fallback for older deployments.
        try:
            payload = self._get("/contract/detail/country", bases=config.FALLBACK_API_BASES)
            return self._fb_rows(payload, "contracts")
        except KcexAPIError as current_error:
            try:
                payload = self._get("/contract/detail", bases=config.FALLBACK_API_BASES)
                return self._fb_rows(payload, "contracts")
            except KcexAPIError as legacy_error:
                raise KcexAPIError(
                    f"MEXC contract list unavailable: current={current_error}; legacy={legacy_error}"
                ) from legacy_error

    def _get_tickers_fb(self) -> list[dict[str, Any]]:
        return self._fb_rows(self._get("/contract/ticker", bases=config.FALLBACK_API_BASES), "tickers")

    def _get_orderbook_fb(self, symbol: str, limit: int = 20) -> Any:
        try:
            return self._unwrap(self._get(f"/contract/depth_commits/{self._fb_symbol(symbol)}/{int(limit)}",
                                          bases=config.FALLBACK_API_BASES))
        except KcexAPIError:
            return None

    def _get_recent_trades_fb(self, symbol: str) -> Any:
        try:
            return self._unwrap(self._get(f"/contract/deals/{self._fb_symbol(symbol)}", bases=config.FALLBACK_API_BASES))
        except KcexAPIError:
            return None

    def _get_klines_range_fb(self, symbol: str, interval: str, start: int, end: int, chunk: int = 240) -> list[dict[str, float]]:
        _, seconds = INTERVALS[interval]
        path = f"/contract/kline/{self._fb_symbol(symbol)}"
        got: dict[float, dict[str, float]] = {}
        cursor = int(start)
        while cursor < end:
            chunk_end = min(int(end), cursor + seconds * min(chunk, 240))
            payload = self._unwrap(self._get(path, {"interval": interval, "start": cursor, "end": chunk_end},
                                             bases=config.FALLBACK_API_BASES))
            for row in self._parse_kline_payload(payload, symbol):
                got[row["time"]] = row
            cursor = chunk_end + seconds
        return sorted(got.values(), key=lambda r: r["time"])

    def _get_klines_fb(self, symbol: str, interval: str, limit: int) -> list[dict[str, float]]:
        _, seconds = INTERVALS[interval]
        now = int(time.time())
        rows = self._get_klines_range_fb(symbol, interval, now - seconds * (limit + 3), now)
        rows = [row for row in rows if row["time"] + seconds <= now]
        if len(rows) < 80:
            raise KcexAPIError(f"Only {len(rows)} completed {interval} candles for {symbol}; at least 80 required")
        return rows[-limit:]

    # ------------------------------------------------------------ public methods
    def _dispatch(self, name: str, *args: Any) -> Any:
        if not self._primary_down:
            try:
                return getattr(self, f"_{name}_kcex")(*args)
            except KcexAPIError as exc:
                if not config.FALLBACK_API_BASES:
                    raise
                print(f"KCEX UNREACHABLE, switching to fallback source {config.FALLBACK_NAME}: {str(exc)[:250]}")
                self._primary_down = True
        elif not config.FALLBACK_API_BASES:
            raise KcexAPIError("KCEX public API unavailable")
        self.using_fallback = True
        return getattr(self, f"_{name}_fb")(*args)

    def get_contracts(self): return self._dispatch("get_contracts")
    def get_tickers(self): return self._dispatch("get_tickers")
    def get_orderbook(self, symbol: str, limit: int = 20): return self._dispatch("get_orderbook", symbol, limit)
    def get_recent_trades(self, symbol: str): return self._dispatch("get_recent_trades", symbol)
    def get_klines(self, symbol: str, interval: str, limit: int): return self._dispatch("get_klines", symbol, interval, limit)
    def get_klines_range(self, symbol: str, interval: str, start: int, end: int, chunk: int = 900):
        return self._dispatch("get_klines_range", symbol, interval, start, end, chunk)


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
    while symbol.endswith("USDTUSDT"):
        symbol = symbol[:-4]
    return symbol


def normalize_change_pct(ticker: dict[str, Any]) -> float | None:
    # 1) Explicit fraction fields (e.g. riseFallRate=0.05 -> +5%).
    for key in ("riseFallRate", "rise_fall_rate"):
        value = number(ticker, key)
        if value is not None:
            return value * 100.0
    # 2) KCEX 24hr ticker: compute from open/last (unambiguous).
    open_price = number(ticker, "openPrice", "open")
    last = number(ticker, "lastPrice", "last", "price")
    if open_price and open_price > 0 and last and last > 0:
        return (last - open_price) / open_price * 100.0
    # 3) KCEX priceChangePercent is a FRACTION (0.0779 = +7.79%).
    value = number(ticker, "priceChangePercent")
    if value is not None:
        return value * 100.0
    return number(ticker, "changePercent", "change_pct")


def normalize_ticker(ticker: dict[str, Any]) -> dict[str, Any] | None:
    raw_symbol = str(ticker.get("symbol", "")).strip()
    symbol = normalize_symbol(raw_symbol)
    if not symbol:
        return None

    # quoteVolume = 24h turnover in USDT. Never use base-asset `volume`.
    turnover = number(
        ticker,
        "quoteVolume", "amount24", "quote_volume", "quoteVolume24h",
        "turnover24", "turnover", "quoteTurnover",
    )
    last = number(ticker, "lastPrice", "last", "price")
    if last is not None and last <= 0:
        last = None

    return {
        "symbol": symbol,
        "exchange_symbol": raw_symbol,
        "last_price": last,
        "change_pct": normalize_change_pct(ticker),
        "turnover_usdt": turnover,
        "high_24h": number(ticker, "highPrice", "high24Price", "high"),
        "low_24h": number(ticker, "lowPrice", "lower24Price", "low"),
        "funding_rate": number(ticker, "fundingRate", "funding_rate"),   # not in KCEX public spot data
        "open_interest": number(ticker, "holdVol", "openInterest", "open_interest"),
        "bid": number(ticker, "bidPrice", "bid1", "bid"),
        "ask": number(ticker, "askPrice", "ask1", "ask"),
        "bid_size": number(ticker, "bidQty", "bid1Vol", "bidVolume", "bid_size"),
        "ask_size": number(ticker, "askQty", "ask1Vol", "askVolume", "ask_size"),
        "timestamp": number(ticker, "closeTime", "timestamp", "ts"),
    }
