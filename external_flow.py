"""Optional external reference feed using Binance USD-M public market data.

This client only sends anonymous HTTP GET requests to public market-data
routes. It never authenticates, places, changes or closes exchange orders.
All returned values are tagged as external reference data, not KCEX-native data.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import config


class ExternalMarketDataError(RuntimeError):
    pass


class BinanceFuturesMarketData:
    def __init__(self) -> None:
        self.base = config.EXTERNAL_FLOW_BASE
        self.timeout = max(2, config.EXTERNAL_FLOW_TIMEOUT_SECONDS)
        self._symbols: set[str] | None = None
        self._symbols_attempted = False

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = self.base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "KCEX-ReadOnly-Market-Scanner/3.0",
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            raise ExternalMarketDataError(f"{path}: {type(exc).__name__}: {exc}") from exc
        if isinstance(payload, dict) and payload.get("code") not in (None, 0):
            raise ExternalMarketDataError(f"{path}: {payload.get('code')} {payload.get('msg', '')}")
        return payload

    def exchange_symbols(self) -> set[str]:
        if self._symbols_attempted:
            return self._symbols or set()
        self._symbols_attempted = True
        payload = self._get("/fapi/v1/exchangeInfo")
        rows = payload.get("symbols", []) if isinstance(payload, dict) else []
        self._symbols = {
            str(row.get("symbol", "")).upper()
            for row in rows
            if isinstance(row, dict)
            and row.get("status") == "TRADING"
            and row.get("quoteAsset") == "USDT"
            and row.get("contractType") == "PERPETUAL"
        }
        return self._symbols

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            result = float(value)
            return result if math.isfinite(result) else None
        except (TypeError, ValueError):
            return None

    @classmethod
    def _orderbook_features(cls, payload: Any) -> dict[str, float]:
        if not isinstance(payload, dict):
            return {}
        bids = payload.get("bids", [])
        asks = payload.get("asks", [])
        def notional(rows: Any) -> float:
            total = 0.0
            if not isinstance(rows, list):
                return total
            for row in rows:
                if not isinstance(row, (list, tuple)) or len(row) < 2:
                    continue
                price, qty = cls._number(row[0]), cls._number(row[1])
                if price is not None and qty is not None and price > 0 and qty > 0:
                    total += price * qty
            return total
        bid_value, ask_value = notional(bids), notional(asks)
        total = bid_value + ask_value
        if total <= 0:
            return {}
        top_bid = cls._number(bids[0][0]) if bids and isinstance(bids[0], (list, tuple)) else None
        top_ask = cls._number(asks[0][0]) if asks and isinstance(asks[0], (list, tuple)) else None
        result = {"depth_imbalance": (bid_value - ask_value) / total}
        if top_bid and top_ask and top_bid > 0 and top_ask >= top_bid:
            mid = (top_bid + top_ask) / 2.0
            result["spread_pct"] = (top_ask - top_bid) / mid * 100.0
        result["bid_notional"] = bid_value
        result["ask_notional"] = ask_value
        return result

    @classmethod
    def _trade_features(cls, payload: Any) -> dict[str, float]:
        if not isinstance(payload, list):
            return {}
        buy_quote = 0.0
        sell_quote = 0.0
        trade_times: list[float] = []
        valid_count = 0
        for row in payload:
            if not isinstance(row, dict):
                continue
            price = cls._number(row.get("p", row.get("price")))
            qty = cls._number(row.get("q", row.get("qty")))
            if price is None or qty is None or price <= 0 or qty <= 0:
                continue
            quote = cls._number(row.get("quoteQty"))
            value = quote if quote is not None and quote > 0 else price * qty
            # Binance aggTrades: m=true means buyer was maker, so seller was
            # the aggressor. m=false means buyer was the aggressor.
            buyer_maker = row.get("m", row.get("isBuyerMaker"))
            if not isinstance(buyer_maker, bool):
                continue
            if buyer_maker:
                sell_quote += value
            else:
                buy_quote += value
            timestamp = cls._number(row.get("T", row.get("time")))
            if timestamp is not None:
                trade_times.append(timestamp / 1000.0 if timestamp > 10_000_000_000 else timestamp)
            valid_count += 1
        total = buy_quote + sell_quote
        if total <= 0 or valid_count < max(1, config.MIN_ORDERFLOW_TRADES) or not trade_times:
            return {"trade_count": float(valid_count)} if valid_count else {}
        last_trade_time = max(trade_times)
        age = time.time() - last_trade_time
        if age < -60 or age > config.EXTERNAL_FLOW_MAX_AGE_SECONDS:
            return {"trade_count": float(valid_count), "last_trade_time": last_trade_time}
        return {
            "cvd_ratio": (buy_quote - sell_quote) / total,
            "buy_quote_volume": buy_quote,
            "sell_quote_volume": sell_quote,
            "trade_count": float(valid_count),
            "last_trade_time": last_trade_time,
            "trade_age_seconds": max(0.0, age),
        }

    def get_snapshot(self, symbol: str) -> dict[str, Any]:
        """Fetch independent external depth, tape, OI, funding and L/S data."""
        symbol = str(symbol).upper().strip()
        if not symbol:
            return {}
        try:
            if symbol not in self.exchange_symbols():
                return {"source": "BINANCE_UM", "available": False, "reason": "symbol_not_listed"}
        except ExternalMarketDataError as exc:
            return {"source": "BINANCE_UM", "available": False, "reason": str(exc)[:180]}

        snapshot: dict[str, Any] = {
            "source": "BINANCE_UM",
            "sources": ["BINANCE_UM"],
            "received_at": time.time(),
        }
        errors: list[str] = []
        depth_payload = None
        trades_payload = None
        oi_rows = None
        premium = None
        ratio_rows = None
        taker_rows = None
        endpoints = (
            ("depth", "/fapi/v1/depth", {"symbol": symbol, "limit": 100}),
            ("trades", "/fapi/v1/aggTrades", {"symbol": symbol, "limit": min(1000, max(100, config.EXTERNAL_AGG_TRADES_LIMIT))}),
            ("oi", "/futures/data/openInterestHist", {"symbol": symbol, "period": "15m", "limit": 3}),
            ("premium", "/fapi/v1/premiumIndex", {"symbol": symbol}),
            ("ratio", "/futures/data/globalLongShortAccountRatio", {"symbol": symbol, "period": "15m", "limit": 3}),
            ("taker", "/futures/data/takerlongshortRatio", {"symbol": symbol, "period": "5m", "limit": 3}),
        )
        for name, path, params in endpoints:
            try:
                payload = self._get(path, params)
                if name == "depth":
                    depth_payload = payload
                elif name == "trades":
                    trades_payload = payload
                elif name == "oi":
                    oi_rows = payload
                elif name == "premium":
                    premium = payload
                elif name == "ratio":
                    ratio_rows = payload
                elif name == "taker":
                    taker_rows = payload
            except ExternalMarketDataError as exc:
                errors.append(f"{name}:{str(exc)[:120]}")

        if depth_payload is not None:
            snapshot.update(self._orderbook_features(depth_payload))
        if trades_payload is not None:
            snapshot.update(self._trade_features(trades_payload))
        if isinstance(oi_rows, list) and oi_rows:
            parsed = [r for r in oi_rows if isinstance(r, dict)]
            if parsed:
                parsed.sort(key=lambda r: self._number(r.get("timestamp")) or 0)
                current = self._number(parsed[-1].get("sumOpenInterestValue", parsed[-1].get("sumOpenInterest")))
                previous = self._number(parsed[-2].get("sumOpenInterestValue", parsed[-2].get("sumOpenInterest"))) if len(parsed) >= 2 else None
                if current is not None:
                    snapshot["open_interest"] = current
                if current is not None and previous is not None and previous > 0:
                    snapshot["oi_change_pct"] = (current / previous - 1.0) * 100.0
                ts = self._number(parsed[-1].get("timestamp"))
                if ts:
                    snapshot["oi_timestamp"] = ts / 1000.0
        if isinstance(premium, dict):
            funding = self._number(premium.get("lastFundingRate"))
            if funding is not None:
                snapshot["funding_rate"] = funding
            mark_price = self._number(premium.get("markPrice"))
            index_price = self._number(premium.get("indexPrice"))
            if mark_price and index_price and index_price > 0:
                snapshot["basis_pct"] = (mark_price / index_price - 1.0) * 100.0
            ts = self._number(premium.get("time"))
            if ts:
                snapshot["premium_timestamp"] = ts / 1000.0
        if isinstance(ratio_rows, list) and ratio_rows:
            rows = [r for r in ratio_rows if isinstance(r, dict)]
            if rows:
                rows.sort(key=lambda r: self._number(r.get("timestamp")) or 0)
                ratio = self._number(rows[-1].get("longShortRatio"))
                if ratio is not None:
                    snapshot["long_short_ratio"] = ratio

        # Taker buy/sell volume is a separate, public market-data family. It
        # complements aggTrades; it is not treated as an account/whale ratio.
        if isinstance(taker_rows, list) and taker_rows:
            rows = [r for r in taker_rows if isinstance(r, dict)]
            if rows:
                rows.sort(key=lambda r: self._number(r.get("timestamp")) or 0)
                latest = rows[-1]
                buy_volume = self._number(latest.get("buyVol"))
                sell_volume = self._number(latest.get("sellVol"))
                ratio = self._number(latest.get("buySellRatio"))
                timestamp = self._number(latest.get("timestamp"))
                if buy_volume is not None and sell_volume is not None and buy_volume >= 0 and sell_volume >= 0 and buy_volume + sell_volume > 0:
                    snapshot["taker_cvd_ratio"] = (buy_volume - sell_volume) / (buy_volume + sell_volume)
                    snapshot["taker_buy_volume"] = buy_volume
                    snapshot["taker_sell_volume"] = sell_volume
                if ratio is not None:
                    snapshot["taker_buy_sell_ratio"] = ratio
                if timestamp:
                    snapshot["taker_timestamp"] = timestamp / 1000.0

        # Staleness is checked per source family. The depth REST response was
        # fetched during this scan and has no exchange timestamp; an old last
        # trade must not invalidate that freshly fetched order book.
        stale_components: list[str] = []
        last_trade_time = self._number(snapshot.get("last_trade_time"))
        if last_trade_time is not None:
            trade_age = max(0.0, time.time() - last_trade_time)
            snapshot["trade_age_seconds"] = trade_age
            if trade_age > config.EXTERNAL_FLOW_MAX_AGE_SECONDS:
                snapshot.pop("cvd_ratio", None)
                stale_components.append("trades")

        if isinstance(oi_rows, list) and snapshot.get("oi_timestamp"):
            oi_age = max(0.0, time.time() - float(snapshot["oi_timestamp"]))
            snapshot["oi_age_seconds"] = oi_age
            if oi_age > config.EXTERNAL_DERIVATIVES_MAX_AGE_SECONDS:
                snapshot.pop("oi_change_pct", None)
                snapshot.pop("open_interest", None)
                stale_components.append("open_interest")

        if snapshot.get("premium_timestamp"):
            premium_age = max(0.0, time.time() - float(snapshot["premium_timestamp"]))
            snapshot["premium_age_seconds"] = premium_age
            if premium_age > config.EXTERNAL_FLOW_MAX_AGE_SECONDS:
                snapshot.pop("funding_rate", None)
                snapshot.pop("basis_pct", None)
                stale_components.append("premium")

        if isinstance(ratio_rows, list) and ratio_rows:
            ratio_timestamps = [
                self._number(row.get("timestamp"))
                for row in ratio_rows if isinstance(row, dict)
            ]
            ratio_timestamp = max((x for x in ratio_timestamps if x is not None), default=None)
            if ratio_timestamp:
                ratio_timestamp /= 1000.0
                ratio_age = max(0.0, time.time() - ratio_timestamp)
                snapshot["ratio_age_seconds"] = ratio_age
                if ratio_age > config.EXTERNAL_DERIVATIVES_MAX_AGE_SECONDS:
                    snapshot.pop("long_short_ratio", None)
                    stale_components.append("long_short_ratio")

        taker_timestamp = self._number(snapshot.get("taker_timestamp"))
        if taker_timestamp is not None:
            taker_age = max(0.0, time.time() - taker_timestamp)
            snapshot["taker_age_seconds"] = taker_age
            if taker_age > config.EXTERNAL_FLOW_MAX_AGE_SECONDS:
                for key in ("taker_cvd_ratio", "taker_buy_volume", "taker_sell_volume", "taker_buy_sell_ratio"):
                    snapshot.pop(key, None)
                stale_components.append("taker_volume")

        if last_trade_time is not None:
            snapshot["source_timestamp"] = last_trade_time
        if stale_components:
            snapshot["stale_components"] = stale_components
        if errors:
            snapshot["errors"] = errors[:5]
        snapshot["available"] = any(
            key in snapshot
            for key in ("cvd_ratio", "taker_cvd_ratio", "depth_imbalance", "oi_change_pct", "funding_rate", "long_short_ratio")
        )
        return snapshot


def build_kcex_flow_snapshot(
    ticker: dict[str, Any],
    depth_payload: Any = None,
    trades_payload: Any = None,
) -> dict[str, Any]:
    """Normalize KCEX-native top-of-book/depth/tape fields without guessing."""
    result: dict[str, Any] = {"source": "KCEX_NATIVE", "sources": []}

    def unwrap(payload: Any) -> Any:
        for _ in range(4):
            if not isinstance(payload, dict):
                break
            next_payload = payload.get("data", payload.get("result"))
            if next_payload is None or next_payload is payload:
                break
            payload = next_payload
        return payload

    def rows_notional(rows: Any) -> float:
        total = 0.0
        if not isinstance(rows, list):
            return total
        for row in rows:
            price = qty = None
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                price, qty = BinanceFuturesMarketData._number(row[0]), BinanceFuturesMarketData._number(row[1])
            elif isinstance(row, dict):
                price = BinanceFuturesMarketData._number(row.get("price", row.get("p")))
                qty = BinanceFuturesMarketData._number(row.get("amount", row.get("vol", row.get("v", row.get("qty")))))
            if price and qty and price > 0 and qty > 0:
                total += price * qty
        return total

    depth = unwrap(depth_payload)
    if isinstance(depth, dict):
        bids = depth.get("bids", depth.get("bid", depth.get("buys", [])))
        asks = depth.get("asks", depth.get("ask", depth.get("sells", [])))
        bid_value, ask_value = rows_notional(bids), rows_notional(asks)
        total = bid_value + ask_value
        if total > 0:
            result["native_depth_imbalance"] = (bid_value - ask_value) / total
            result["native_bid_notional"] = bid_value
            result["native_ask_notional"] = ask_value

    # Fallback to the actual ticker top-of-book sizes where depth is absent.
    if "native_depth_imbalance" not in result:
        bid, ask = ticker.get("bid"), ticker.get("ask")
        bid_size, ask_size = ticker.get("bid_size"), ticker.get("ask_size")
        try:
            bid_value = float(bid) * float(bid_size)
            ask_value = float(ask) * float(ask_size)
            if bid_value >= 0 and ask_value >= 0 and bid_value + ask_value > 0:
                result["native_depth_imbalance"] = (bid_value - ask_value) / (bid_value + ask_value)
        except (TypeError, ValueError):
            pass

    trades = unwrap(trades_payload)
    if isinstance(trades, dict):
        for key in ("data", "list", "rows", "trades", "items"):
            if isinstance(trades.get(key), list):
                trades = trades[key]
                break
    if isinstance(trades, list):
        buy, sell = 0.0, 0.0
        trade_times: list[float] = []
        directional_trade_count = 0
        for trade in trades:
            if not isinstance(trade, dict):
                continue
            price = BinanceFuturesMarketData._number(trade.get("price", trade.get("p")))
            qty = BinanceFuturesMarketData._number(trade.get("qty", trade.get("vol", trade.get("v", trade.get("amount")))))
            if price is None or qty is None or price <= 0 or qty <= 0:
                continue
            # KCEX/MEXC-style futures deals use `T` for direction and `t`
            # for timestamp. Do not confuse these two fields: doing so would
            # create ancient timestamps and silently discard genuine CVD.
            self_trade = BinanceFuturesMarketData._number(trade.get("M"))
            if self_trade == 1:
                continue
            timestamp = BinanceFuturesMarketData._number(
                trade.get("time", trade.get("timestamp", trade.get("t", trade.get("ts"))))
            )
            if timestamp is not None:
                trade_times.append(timestamp / 1000.0 if timestamp > 10_000_000_000 else timestamp)
            side = trade.get("side", trade.get("direction", trade.get("type", trade.get("T", trade.get("S")))))
            if isinstance(side, (int, float)):
                if int(side) == 1:
                    buy += price * qty
                    directional_trade_count += 1
                elif int(side) == 2:
                    sell += price * qty
                    directional_trade_count += 1
            else:
                side_text = str(side or "").strip().upper()
                if side_text in {"BUY", "BID", "LONG", "1", "BUYER"}:
                    buy += price * qty
                    directional_trade_count += 1
                elif side_text in {"SELL", "ASK", "SHORT", "2", "SELLER"}:
                    sell += price * qty
                    directional_trade_count += 1
                elif isinstance(trade.get("isBuyerMaker"), bool):
                    if trade["isBuyerMaker"]:
                        sell += price * qty
                    else:
                        buy += price * qty
                    directional_trade_count += 1
        total = buy + sell
        valid_trade_count = directional_trade_count
        if trade_times:
            last_trade_time = max(trade_times)
            trade_age = time.time() - last_trade_time
            result["native_last_trade_time"] = last_trade_time
            result["native_trade_count"] = float(valid_trade_count)
            result["native_trade_age_seconds"] = max(0.0, trade_age)
            if total > 0 and valid_trade_count >= max(1, config.MIN_ORDERFLOW_TRADES) and -60 <= trade_age <= config.EXTERNAL_FLOW_MAX_AGE_SECONDS:
                result["native_cvd_ratio"] = (buy - sell) / total
                result["native_buy_quote_volume"] = buy
                result["native_sell_quote_volume"] = sell
    funding = BinanceFuturesMarketData._number(ticker.get("funding_rate"))
    if funding is not None:
        result["funding_rate"] = funding
    oi_change = BinanceFuturesMarketData._number(ticker.get("oi_change_pct"))
    if oi_change is not None:
        result["oi_change_pct"] = oi_change
    result["available"] = any(
        key in result
        for key in ("native_cvd_ratio", "native_depth_imbalance", "funding_rate", "oi_change_pct")
    )
    if result["available"]:
        result["sources"] = ["KCEX_NATIVE"]
    return result
