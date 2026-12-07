"""Binance USD-M public market data filtered by a conservative KCEX contract allowlist.

Important: prices/candles/turnover come from Binance Futures, NOT KCEX.
The allowlist only limits symbols to contracts found in KCEX official public
market/listing references. It is static and must be reviewed when KCEX lists
or delists contracts. No trading/order endpoints are used.
"""
from __future__ import annotations

from pathlib import Path
import requests

from config import HTTP_TIMEOUT, MIN_TURNOVER_USDT

BASES = (
    "https://fapi.binance.com",
    "https://fapi1.binance.com",
    "https://fapi2.binance.com",
    "https://fapi3.binance.com",
)

INTERVALS = {
    "Min1": "1m",
    "Min3": "3m",
    "Min5": "5m",
    "Min15": "15m",
    "Min30": "30m",
    "Hour1": "1h",
    "Hour2": "2h",
    "Hour4": "4h",
    "Hour6": "6h",
    "Hour12": "12h",
    "Day1": "1d",
}


class KCEXClient:
    """Compatibility class name; data is sourced from Binance USD-M Futures."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "KCEX-Alert-Scanner/2.0",
            "Accept": "application/json",
        })
        self._exchange_symbols = None
        self._kcex_symbols = self._load_kcex_symbols()

    @staticmethod
    def _load_kcex_symbols():
        path = Path(__file__).with_name("kcex_symbols.txt")
        if not path.exists():
            raise RuntimeError("kcex_symbols.txt is missing; refusing to scan an unfiltered Binance universe")
        values = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip().upper()
            if line and line.endswith("USDT"):
                values.add(line)
        if not values:
            raise RuntimeError("KCEX symbol allowlist is empty")
        return values

    def _get_json(self, path, params=None):
        errors = []
        for base in BASES:
            try:
                response = self.session.get(
                    base + path, params=params, timeout=HTTP_TIMEOUT
                )
                response.raise_for_status()
                return response.json()
            except Exception as exc:
                errors.append(f"{base}{path}: {type(exc).__name__}: {exc}")
        raise RuntimeError("Binance Futures public endpoints unavailable: " + " | ".join(errors))

    def _get_active_usdt_perpetuals(self):
        if self._exchange_symbols is None:
            payload = self._get_json("/fapi/v1/exchangeInfo")
            rows = payload.get("symbols", []) if isinstance(payload, dict) else []
            self._exchange_symbols = {
                row.get("symbol")
                for row in rows
                if row.get("status") == "TRADING"
                and row.get("contractType") == "PERPETUAL"
                and row.get("quoteAsset") == "USDT"
            }
        return self._exchange_symbols

    def tickers(self):
        """Return 24h tickers for active Binance contracts also in KCEX allowlist."""
        active = self._get_active_usdt_perpetuals()
        raw = self._get_json("/fapi/v1/ticker/24hr")
        if not isinstance(raw, list):
            raise RuntimeError("Unexpected Binance 24h ticker response")
        results = []
        for item in raw:
            symbol = str(item.get("symbol", "")).upper()
            if symbol not in active or symbol not in self._kcex_symbols:
                continue
            try:
                last = float(item.get("lastPrice", 0))
                change = float(item.get("priceChangePercent", 0))
                turnover = float(item.get("quoteVolume", 0))
            except (TypeError, ValueError):
                continue
            if last <= 0 or turnover < MIN_TURNOVER_USDT:
                continue
            results.append({
                "symbol": symbol,
                "api_symbol": symbol,
                "last": last,
                "change_pct": change,
                "turnover": turnover,
                "price_source": "BINANCE_USDM",
                "listing_filter": "KCEX_ALLOWLIST",
            })
        return results

    def klines(self, symbol, interval, limit=180):
        symbol = str(symbol).upper()
        if symbol not in self._kcex_symbols:
            raise ValueError(f"{symbol} is not in the KCEX allowlist")
        if symbol not in self._get_active_usdt_perpetuals():
            raise ValueError(f"{symbol} is not an active Binance USD-M perpetual")
        binance_interval = INTERVALS.get(interval, interval)
        if binance_interval not in set(INTERVALS.values()):
            raise ValueError(f"Unsupported candle interval: {interval}")
        raw = self._get_json(
            "/fapi/v1/klines",
            params={"symbol": symbol, "interval": binance_interval,
                    "limit": min(max(int(limit), 1), 1500)},
        )
        if not isinstance(raw, list):
            raise RuntimeError(f"Unexpected Binance kline response for {symbol}")
        rows = []
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
            try:
                # Convert Binance open-time milliseconds to seconds for tracker compatibility.
                rows.append({
                    "time": float(row[0]) / 1000.0,
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                })
            except (TypeError, ValueError):
                continue
        return rows[-int(limit):]
