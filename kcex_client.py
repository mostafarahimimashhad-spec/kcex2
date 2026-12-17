"""Read-only public market-data client for KCEX (official public REST API).

Free, no API key, GET only, no order routes. Endpoints used (api.kcex.com/api/v1):
exchangeInfo, ticker/24hr, klines. 4h candles are built from 1h candles.
"""
from __future__ import annotations

import threading
import time

import requests

from config import API_BASES, FALLBACK_API_BASES, HTTP_RETRIES, HTTP_TIMEOUT, MAX_REQUESTS_PER_SECOND

STEP = {"Min1": 60, "Min5": 300, "Min15": 900, "Min60": 3600, "Hour1": 3600, "Hour4": 14400}
KCEX_INTERVAL = {"Min1": "1m", "Min5": "5m", "Min15": "15m", "Min60": "60m", "Hour1": "60m", "Hour4": "4h"}
CHUNK_CANDLES = 900  # candles per kline request (KCEX max is 1000)
FALLBACK_INTERVAL = {"Min1": "Min1", "Min5": "Min5", "Min15": "Min15", "Min60": "Min60", "Hour1": "Min60", "Hour4": "Hour4"}
FALLBACK_NAME = "MEXC"


class KCEXError(RuntimeError):
    pass


def normalize_symbol(value) -> str:
    s = str(value or "").upper().strip().replace(" ", "")
    if s.endswith(":USDT"):
        s = s[:-5]
    for sep in ("_", "/", "-", ":"):
        s = s.replace(sep, "")
    while s.endswith("USDTUSDT"):
        s = s[:-4]
    return s


def num(row, *keys, default=None):
    for key in keys:
        v = row.get(key)
        if v in (None, ""):
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return default


def contract_is_active(c) -> bool:
    if c.get("state") not in (None, ""):
        try:
            return int(c["state"]) == 0
        except (TypeError, ValueError):
            pass
    status = str(c.get("status", c.get("contractStatus", "")) or "").strip().lower()
    return status not in {"inactive", "disabled", "disable", "offline", "closed", "suspended", "delisted", "0"}


def unwrap(payload):
    for _ in range(4):
        if not isinstance(payload, dict):
            break
        nxt = None
        for key in ("data", "result"):
            if payload.get(key) is not None:
                nxt = payload[key]
                break
        if nxt is None:
            break
        payload = nxt
    return payload


def rows_of(payload, keys=("list", "tickers", "items", "rows", "contracts", "symbols")):
    payload = unwrap(payload)
    if isinstance(payload, dict):
        for key in keys:
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            if "symbol" in payload:
                payload = [payload]
            else:
                payload = [dict(v, symbol=v.get("symbol", k)) for k, v in payload.items() if isinstance(v, dict)]
    if not isinstance(payload, list):
        raise KCEXError(f"Unexpected response: {str(payload)[:200]}")
    return [r for r in payload if isinstance(r, dict)]


def parse_klines(payload) -> list[dict]:
    payload = unwrap(payload)
    out = []
    if isinstance(payload, dict) and all(k in payload for k in ("time", "open", "high", "low", "close")):
        arrays = [payload[k] for k in ("time", "open", "high", "low", "close")]
        vol = payload.get("vol", payload.get("volume", []))
        for i in range(min(len(a) for a in arrays)):
            try:
                out.append({"time": float(arrays[0][i]), "open": float(arrays[1][i]),
                            "high": float(arrays[2][i]), "low": float(arrays[3][i]),
                            "close": float(arrays[4][i]),
                            "volume": float(vol[i]) if i < len(vol) else 0.0})
            except (TypeError, ValueError):
                continue
    elif isinstance(payload, list):
        for item in payload:
            try:
                if isinstance(item, dict):
                    out.append({"time": float(item.get("time", item.get("t", item.get("idx", item.get("timestamp"))))),
                                "open": float(item.get("open", item.get("o"))),
                                "high": float(item.get("high", item.get("h"))),
                                "low": float(item.get("low", item.get("l"))),
                                "close": float(item.get("close", item.get("c"))),
                                "volume": float(item.get("vol", item.get("volume", item.get("v", 0))) or 0)})
                elif isinstance(item, (list, tuple)) and len(item) >= 6:
                    out.append({"time": float(item[0]), "open": float(item[1]), "high": float(item[2]),
                                "low": float(item[3]), "close": float(item[4]), "volume": float(item[5])})
            except (TypeError, ValueError):
                continue
    else:
        raise KCEXError(f"Unexpected kline response: {str(payload)[:200]}")
    for r in out:
        if r["time"] > 10_000_000_000:
            r["time"] /= 1000.0
    out.sort(key=lambda r: r["time"])
    return out


def aggregate_4h(rows_1h: list[dict]) -> list[dict]:
    """Build 4h candles (UTC 00/04/08/...) from 1h candles. Only the newest bucket may be partial."""
    buckets: dict[int, list[dict]] = {}
    for r in rows_1h:
        buckets.setdefault(int(r["time"] // 14400) * 14400, []).append(r)
    keys = sorted(buckets)
    out = []
    for key in keys:
        rows = sorted(buckets[key], key=lambda r: r["time"])
        if len(rows) < 4 and key != keys[-1]:
            continue
        out.append({"time": float(key), "open": rows[0]["open"],
                    "high": max(r["high"] for r in rows), "low": min(r["low"] for r in rows),
                    "close": rows[-1]["close"], "volume": sum(r["volume"] for r in rows)})
    return out


class KCEXClient:
    def __init__(self):
        self.session = requests.Session()
        # Present as a normal browser-originated public-data request. Some edge
        # layers reject custom bot user-agent strings before the API is reached.
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Cache-Control": "no-cache",
        })
        self._lock = threading.Lock()
        self._next = 0.0
        self._api_symbols: dict[str, str] | None = None
        self._primary_down = False

    def _throttle(self):
        gap = 1.0 / max(0.5, MAX_REQUESTS_PER_SECOND)
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + gap
        if wait > 0:
            time.sleep(wait)

    def _get(self, path, params=None, bases=None):
        errors = []
        bases = bases or API_BASES or ["https://api.kcex.com/api/v1"]
        for attempt in range(max(1, HTTP_RETRIES)):
            for base in bases:
                self._throttle()
                url = base + path
                try:
                    resp = self.session.get(url, params=params, timeout=HTTP_TIMEOUT)
                    if resp.status_code == 403:
                        # A 403 is usually an edge/IP policy response. Do not
                        # waste all retries on the same host; immediately try
                        # the next configured KCEX API host.
                        errors.append(f"{url}: HTTP 403 Forbidden")
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    if isinstance(payload, dict):
                        code = payload.get("code")
                        if payload.get("success") is False or (
                                code is not None and ("msg" in payload or "message" in payload)
                                and str(code) not in {"0", "200"}):
                            safe_params = dict(params or {})
                            errors.append(
                                f"{url}: API code={code} {payload.get('msg') or payload.get('message')} "
                                f"params={safe_params}"
                            )
                            continue
                    return payload
                except requests.RequestException as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    detail = f"HTTP {status}" if status else f"{type(exc).__name__}: {str(exc)[:100]}"
                    errors.append(f"{url}: {detail}")
                except ValueError as exc:
                    errors.append(f"{url}: invalid JSON: {str(exc)[:80]}")
            if attempt < max(1, HTTP_RETRIES) - 1:
                time.sleep(min(6.0, 0.8 * (2 ** attempt)))
        detail = " | ".join(errors[-6:]) or "no endpoint configured"
        if errors and all("HTTP 403" in item for item in errors):
            raise KCEXError(
                "KCEX denied public API access (HTTP 403) from this runner. "
                "Use the free Cloudflare relay (see CONNECTION_FA.txt): " + detail
            )
        raise KCEXError("KCEX public API unavailable: " + detail)

    def _contracts(self) -> dict[str, str]:
        """normalized symbol -> API symbol for enabled USDT markets (exchangeInfo)."""
        if self._api_symbols is None:
            result: dict[str, str] = {}
            try:
                payload = self._get("/exchangeInfo")
                info = payload.get("symbols") if isinstance(payload, dict) else None
                if isinstance(info, dict):
                    info = [info]
                for c in info or []:
                    if not isinstance(c, dict):
                        continue
                    raw = str(c.get("symbol", "")).strip()
                    sym = normalize_symbol(raw)
                    quote = str(c.get("quoteAsset", c.get("quoteCoin", ""))).upper().strip() or "USDT"
                    status = str(c.get("status", "ENABLED")).strip().upper()
                    if sym.endswith("USDT") and quote == "USDT" and status in {"", "ENABLED", "ENABLE", "TRADING", "1"}:
                        result[sym] = sym
            except KCEXError as exc:
                print("MARKET LIST UNAVAILABLE, using ticker symbols:", exc)
            self._api_symbols = result
        return self._api_symbols

    def _tickers_kcex(self) -> list[dict]:
        contracts = self._contracts()
        allow = _futures_allowlist()
        out = []
        for row in rows_of(self._get("/ticker/24hr")):
            raw = str(row.get("symbol", "")).strip()
            sym = normalize_symbol(raw)
            if not sym.endswith("USDT") or (contracts and sym not in contracts):
                continue
            if allow and sym not in allow:
                continue
            last = num(row, "lastPrice", "last", "price")
            if not last or last <= 0:
                continue
            turnover = num(row, "quoteVolume", "amount24", "turnover24", "turnover", default=0.0)
            open_price = num(row, "openPrice", "open")
            if open_price and open_price > 0:
                change = (last - open_price) / open_price * 100.0
            else:
                frac = num(row, "priceChangePercent", default=0.0)  # KCEX gives a fraction (0.05 = 5%)
                change = frac * 100.0
            out.append({"symbol": sym, "api_symbol": sym, "last": last,
                        "change_pct": change, "turnover": turnover or 0.0, "price_source": "KCEX"})
        if not out:
            raise KCEXError("KCEX returned no usable tickers")
        return out

    def _range_kcex(self, api_symbol, interval, start, end) -> list[dict]:
        step = STEP[interval]
        sym = normalize_symbol(api_symbol)
        got: dict[float, dict] = {}
        cursor = int(start)
        while cursor < end:
            chunk_end = min(int(end), cursor + step * CHUNK_CANDLES)
            payload = self._get("/klines", {"symbol": sym, "interval": KCEX_INTERVAL[interval],
                                            "startTime": cursor * 1000, "endTime": chunk_end * 1000,
                                            "limit": 1000})
            for row in parse_klines(payload):
                got[row["time"]] = row
            cursor = chunk_end  # boundary candle is re-requested and de-duplicated by timestamp
        return sorted(got.values(), key=lambda r: r["time"])


    # ---------------------------------------------------------------- fallback
    # Used only when every KCEX host is unreachable (e.g. HTTP 403/451 from a US runner).
    def _tickers_fallback(self) -> list[dict]:
        out = []
        for row in rows_of(self._get("/contract/ticker", bases=FALLBACK_API_BASES)):
            raw = str(row.get("symbol", "")).strip()
            sym = normalize_symbol(raw)
            last = num(row, "lastPrice", "last", "price")
            if not sym.endswith("USDT") or not last or last <= 0:
                continue
            rate = num(row, "riseFallRate", "rise_fall_rate")
            out.append({"symbol": sym, "api_symbol": sym, "last": last,
                        "change_pct": rate * 100.0 if rate is not None else 0.0,
                        "turnover": num(row, "amount24", "quoteVolume", "turnover24", default=0.0) or 0.0,
                        "price_source": FALLBACK_NAME})
        if not out:
            raise KCEXError("fallback source returned no usable tickers")
        return out

    def _range_fallback(self, api_symbol, interval, start, end) -> list[dict]:
        """Fetch MEXC history in bounded chunks.

        Some MEXC edges intermittently reject Hour4 requests with code 600 even
        though the documented interval exists. In that case, fetch Min60 and
        aggregate UTC-aligned 4h candles locally. Never return empty data as a
        successful fetch.
        """
        sym = normalize_symbol(api_symbol)
        sym = sym[:-4] + "_USDT" if sym.endswith("USDT") else sym
        requested_interval = interval
        source_interval = FALLBACK_INTERVAL[interval]
        source_step = STEP[interval]
        aggregate_hourly = False
        try:
            return self._fetch_fallback_chunks(sym, source_interval, source_step, start, end)
        except KCEXError as exc:
            if interval != "Hour4" or "API code=600" not in str(exc):
                raise
            print(f"MEXC Hour4 rejected for {sym}; retrying with Min60 and local 4h aggregation: {exc}")
            aggregate_hourly = True
            rows = self._fetch_fallback_chunks(sym, "Min60", 3600, start, end)
            result = aggregate_4h(rows)
            if not result:
                raise KCEXError(f"MEXC Min60 fallback returned no usable candles for {sym}") from exc
            return result

    def _fetch_fallback_chunks(self, sym, interval_name, step, start, end):
        got: dict[float, dict] = {}
        cursor = int(start)
        # MEXC documents a maximum of 2,000 candles per request. Keep chunks
        # comfortably below that limit and aligned to the requested interval.
        chunk_bars = 240 if interval_name in {"Hour4", "Min60"} else 1000
        chunk_seconds = step * chunk_bars
        while cursor < end:
            chunk_end = min(int(end), cursor + chunk_seconds)
            params = {"interval": interval_name, "start": cursor, "end": chunk_end}
            payload = self._get(f"/contract/kline/{sym}", params, bases=FALLBACK_API_BASES)
            parsed = parse_klines(payload)
            for row in parsed:
                got[row["time"]] = row
            cursor = chunk_end
        rows = sorted(got.values(), key=lambda r: r["time"])
        if not rows:
            raise KCEXError(f"MEXC returned zero candles for {sym} interval={interval_name}")
        return rows

    def tickers(self) -> list[dict]:
        if not self._primary_down:
            try:
                return self._tickers_kcex()
            except KCEXError as exc:
                if not FALLBACK_API_BASES:
                    raise
                print("KCEX UNREACHABLE, switching to fallback source:", str(exc)[:300])
                self._primary_down = True
        elif not FALLBACK_API_BASES:
            raise KCEXError("KCEX public API unavailable")
        return self._tickers_fallback()

    def _range(self, api_symbol, interval, start, end) -> list[dict]:
        if not self._primary_down:
            try:
                return self._range_kcex(api_symbol, interval, start, end)
            except KCEXError:
                if not FALLBACK_API_BASES:
                    raise
                self._primary_down = True
        return self._range_fallback(api_symbol, interval, start, end)

    def klines(self, api_symbol, interval, limit=180) -> list[dict]:
        """Candles including the newest, possibly unfinished one (strategy drops it)."""
        if interval not in STEP:
            raise ValueError(f"Unsupported candle interval: {interval}")
        now = int(time.time())
        rows = self._range(api_symbol, interval, now - STEP[interval] * (limit + 3), now)
        return rows[-int(limit):]

    def klines_1h_4h(self, api_symbol, n1h=200, n4h=120):
        """One download of 1h candles gives both the 1h series and the 4h series."""
        now = int(time.time())
        rows = self._range(api_symbol, "Min60", now - 3600 * (n4h * 4 + 8), now)
        return rows[-int(n1h):] if n1h else [], aggregate_4h(rows)[-int(n4h):]


def _futures_allowlist() -> set[str]:
    """Optional: FUTURES_LIST_ONLY=true limits scanning to symbols in kcex_symbols.txt."""
    import os
    if os.getenv("FUTURES_LIST_ONLY", "false").strip().lower() != "true":
        return set()
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kcex_symbols.txt")
    try:
        with open(path, encoding="utf-8") as fh:
            return {ln.strip().upper() for ln in fh if ln.strip() and not ln.startswith("#")}
    except OSError:
        return set()

