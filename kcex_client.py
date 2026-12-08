"""Read-only public market-data client for KCEX futures (no API keys, no order routes).

Prices, candles and 24h turnover come straight from KCEX, so GitHub's US runners
work (Binance blocks them with HTTP 451). KCEX has no 4h endpoint we rely on:
4h candles are built from 1h candles.
"""
from __future__ import annotations

import threading
import time

import requests

from config import API_BASES, HTTP_RETRIES, HTTP_TIMEOUT, MAX_REQUESTS_PER_SECOND

STEP = {"Min1": 60, "Min5": 300, "Min15": 900, "Min60": 3600, "Hour1": 3600}
KCEX_INTERVAL = {"Min1": "Min1", "Min5": "Min5", "Min15": "Min15", "Min60": "Min60", "Hour1": "Min60"}
CHUNK_CANDLES = 240  # candles per kline request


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
    return status not in {"inactive", "disabled", "offline", "closed", "suspended", "delisted", "0"}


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
        # Optional trusted egress proxy. This is the only code-level way to
        # change the public source IP used by GitHub-hosted runners; set the
        # KCEX_HTTP_PROXY Actions secret to a proxy URL you control.
        proxy = __import__("os").getenv("KCEX_HTTP_PROXY", "").strip()
        if proxy:
            self.session.proxies.update({"http": proxy, "https": proxy})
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
            "Origin": "https://www.kcex.com",
            "Referer": "https://www.kcex.com/",
            "Cache-Control": "no-cache",
        })
        self._lock = threading.Lock()
        self._next = 0.0
        self._api_symbols: dict[str, str] | None = None

    def _throttle(self):
        gap = 1.0 / max(0.5, MAX_REQUESTS_PER_SECOND)
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + gap
        if wait > 0:
            time.sleep(wait)

    def _get(self, path, params=None):
        errors = []
        bases = API_BASES or ["https://www.kcex.com/fapi/v1"]
        for attempt in range(max(1, HTTP_RETRIES)):
            for base in bases:
                self._throttle()
                url = base + path
                try:
                    resp = self.session.get(url, params=params, timeout=HTTP_TIMEOUT)
                    if resp.status_code == 403:
                        # Usually an edge/IP/WAF policy response. Capture a
                        # small, useful diagnostic without dumping full pages.
                        headers = getattr(resp, "headers", {})
                        if not hasattr(headers, "get"):
                            headers = {}
                        edge = ", ".join(
                            f"{name}={headers.get(name)}"
                            for name in ("server", "cf-ray", "x-cache", "x-request-id")
                            if headers.get(name)
                        )
                        body = " ".join(str(getattr(resp, "text", "") or "").split())[:220]
                        detail = "HTTP 403 Forbidden"
                        if edge:
                            detail += f" [{edge}]"
                        if body:
                            detail += f" body={body}"
                        errors.append(f"{url}: {detail}")
                        # A 403 is not transient for this host; try the next
                        # configured host, then fail with the edge diagnostics.
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    if isinstance(payload, dict) and payload.get("success") is False:
                        errors.append(f"{url}: API success=false code={payload.get('code')}")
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
                "All configured KCEX hosts rejected the request: " + detail
            )
        raise KCEXError("KCEX public API unavailable: " + detail)

    def _contracts(self) -> dict[str, str]:
        """normalized symbol -> API symbol for active USDT contracts."""
        if self._api_symbols is None:
            result: dict[str, str] = {}
            try:
                for c in rows_of(self._get("/contract/detail")):
                    raw = str(c.get("symbol", c.get("contractCode", ""))).strip()
                    sym = normalize_symbol(raw)
                    quote = str(c.get("quoteCoin", c.get("quote", ""))).upper().strip() or "USDT"
                    if sym.endswith("USDT") and quote == "USDT" and contract_is_active(c):
                        result[sym] = raw
            except KCEXError as exc:
                print("CONTRACT LIST UNAVAILABLE, using ticker symbols:", exc)
            self._api_symbols = result
        return self._api_symbols

    def tickers(self) -> list[dict]:
        contracts = self._contracts()
        out = []
        for row in rows_of(self._get("/contract/ticker")):
            raw = str(row.get("symbol", "")).strip()
            sym = normalize_symbol(raw)
            if not sym.endswith("USDT") or (contracts and sym not in contracts):
                continue
            last = num(row, "lastPrice", "last", "price")
            turnover = num(row, "amount24", "quoteVolume", "turnover24", "turnover", default=0.0)
            rate = num(row, "riseFallRate", "rise_fall_rate")
            change = rate * 100.0 if rate is not None else num(row, "priceChangePercent", "changePercent", default=0.0)
            if not last or last <= 0:
                continue
            out.append({"symbol": sym, "api_symbol": contracts.get(sym, raw), "last": last,
                        "change_pct": change, "turnover": turnover or 0.0, "price_source": "KCEX"})
        if not out:
            raise KCEXError("KCEX returned no usable tickers")
        return out

    def _range(self, api_symbol, interval, start, end) -> list[dict]:
        step = STEP[interval]
        path = f"/contract/kline/{requests.utils.quote(str(api_symbol), safe='_')}"
        got: dict[float, dict] = {}
        cursor = int(start)
        while cursor < end:
            chunk_end = min(int(end), cursor + step * CHUNK_CANDLES)
            for row in parse_klines(self._get(path, {"interval": KCEX_INTERVAL[interval],
                                                     "start": cursor, "end": chunk_end})):
                got[row["time"]] = row
            # Re-request the boundary candle; timestamps are de-duplicated in
            # `got`. Advancing by one extra interval can silently drop a bar
            # when the API treats `end` as exclusive.
            cursor = chunk_end
        return sorted(got.values(), key=lambda r: r["time"])

    def klines(self, api_symbol, interval, limit=180) -> list[dict]:
        """Candles including the newest, possibly unfinished one (strategy drops it)."""
        if interval == "Hour4":
            return self.klines_1h_4h(api_symbol, 0, limit)[1]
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
