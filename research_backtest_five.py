#!/usr/bin/env python3
"""Independent 1-year research backtest for five crypto strategy families.

Data source: the same MEXC Futures venue used by the original live bot, plus MEXC Spot
for the cash-and-carry research engine. Signal timeframe: 4h. Directional fills: next
4h candle open, with configurable fees/slippage. No live bot files are imported/modified.

Important: MEXC public market endpoints expose current ticker holdVol but do not document
a historical OI time-series endpoint. Strategy B is therefore explicitly NOT TESTED;
no current OI snapshot is backfilled. CVD and liquidation/order-book history are also
not available in this dataset.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

VERSION = "1.4.2"
# Match the live bot's original MEXC Futures endpoint. Spot data is fetched
# separately from MEXC Spot public REST for the cash-and-carry research engine.
FUTURES_BASE_URL = (os.getenv("MEXC_BASE_URL", "https://contract.mexc.com").strip().rstrip("/")
                    or "https://contract.mexc.com")
SPOT_BASE_URL = (os.getenv("MEXC_SPOT_BASE_URL", "https://api.mexc.com").strip().rstrip("/")
                 or "https://api.mexc.com")
FUTURES_INTERVAL = "Hour4"
SPOT_INTERVAL = "4h"
BAR_MS = 4 * 60 * 60 * 1000
DAY_MS = 24 * 60 * 60 * 1000
# MEXC Futures contract symbols use BASE_USDT; Spot uses BASEUSDT.
# Canonical internal symbol IDs stay compact (BTCUSDT); adapters map these to
# MEXC Futures BTC_USDT and Spot BTCUSDT. Universe mirrors bot.py exactly.
DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "ZECUSDT", "SOLUSDT", "XRPUSDT", "PEPEUSDT",
    "HYPEUSDT", "SUIUSDT", "DOGEUSDT", "TAOUSDT", "NEARUSDT", "WLDUSDT",
    "LINKUSDT", "LTCUSDT", "ENAUSDT", "QNTUSDT",
]
STRATEGIES = [
    "A_TREND_BREAKOUT", "B_LIQUIDITY_SQUEEZE", "C_FUNDING_BASIS",
    "D_RELATIVE_STRENGTH", "E_MEAN_REVERSION",
]
D_DAILY_STRATEGY = "D_RELATIVE_STRENGTH_DAILY"
ALL_RESEARCH_STRATEGIES = STRATEGIES + [D_DAILY_STRATEGY]


class DataError(RuntimeError):
    pass


@dataclass
class Config:
    days: int = 365
    warmup_days: int = 220
    fee_rate: float = 0.00055       # 5.5 bps per side; editable assumption
    slippage: float = 0.00020       # 2 bps per fill; editable assumption
    min_coverage: float = 0.98
    min_oi_coverage: float = 0.90
    min_funding_events: int = 50
    min_cross_section: int = 8
    request_delay: float = 0.12
    retries: int = 5
    timeout: int = 25
    cache_dir: Path = Path("research_five_cache")
    out_dir: Path = Path("research_five_results")


def mexc_contract_symbol(symbol: str) -> str:
    """Normalize BTCUSDT/BTC_USDT into MEXC Futures' BTC_USDT notation."""
    value = str(symbol).strip().upper().replace("/", "_").replace("-", "_")
    if "_" in value:
        return value
    if value.endswith("USDT") and len(value) > 4:
        return value[:-4] + "_USDT"
    raise ValueError(f"Unsupported MEXC USDT symbol format: {symbol}")


def mexc_spot_symbol(symbol: str) -> str:
    """Normalize BTC_USDT/BTCUSDT into MEXC Spot's BTCUSDT notation."""
    return mexc_contract_symbol(symbol).replace("_", "")


class MexcPublicClient:
    """Public MEXC REST client; no API key and no private/order endpoints used.

    Futures: https://contract.mexc.com/api/v1/contract/...
    Spot:    https://api.mexc.com/api/v3/...

    MEXC's documented public ticker contains *current* holdVol (OI), but the
    public Futures market-endpoint reference has no historical OI time-series
    endpoint. This adapter therefore refuses to fabricate/backfill historical OI.
    """

    def __init__(self, config: Config):
        self.cfg = config
        self.futures_base_url = FUTURES_BASE_URL
        self.spot_base_url = SPOT_BASE_URL
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": f"Mozilla/5.0 (compatible; mexc-five-strategy-research/{VERSION})",
            "Accept": "application/json",
        })

    def _get_json(self, base_url: str, path: str, params: dict[str, Any] | None = None) -> Any:
        last: Exception | None = None
        for attempt in range(self.cfg.retries + 1):
            if self.cfg.request_delay:
                time.sleep(self.cfg.request_delay)
            try:
                response = self.session.get(base_url + path, params=params or {}, timeout=self.cfg.timeout)
                if response.status_code == 403:
                    raise DataError(
                        f"MEXC_ACCESS_BLOCKED: HTTP 403 from {base_url}{path}. "
                        "MEXC documents 403 as access denied/WAF for public Spot requests; "
                        "check runner/IP access and do not treat this as a strategy result."
                    )
                if response.status_code in (418, 429):
                    retry_after = getattr(response, "headers", {}).get("Retry-After")
                    try:
                        wait = max(1.0, float(retry_after)) if retry_after is not None else min(2 ** attempt, 20)
                    except (TypeError, ValueError):
                        wait = min(2 ** attempt, 20)
                    if attempt >= self.cfg.retries or wait > 120:
                        raise DataError(
                            f"MEXC_RATE_LIMIT: HTTP {response.status_code} from {path}; "
                            f"Retry-After={retry_after!r}. Stop and rerun after the exchange limit clears."
                        )
                    print(f"[RATE LIMIT] HTTP {response.status_code} {path}; wait {wait:.1f}s", flush=True)
                    time.sleep(wait)
                    continue
                if response.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {response.status_code}: {getattr(response, 'text', '')[:250]}")
                response.raise_for_status()
                try:
                    return response.json()
                except ValueError as exc:
                    raise DataError(f"MEXC returned invalid JSON from {path}") from exc
            except DataError:
                raise
            except (requests.RequestException, ValueError) as exc:
                last = exc
                if attempt >= self.cfg.retries:
                    break
                wait = min(2 ** attempt, 20)
                print(f"[RETRY] {base_url}{path} attempt {attempt + 1}/{self.cfg.retries}: {exc}; sleep {wait}s", flush=True)
                time.sleep(wait)
        raise DataError(f"MEXC request failed after retries: {path} {params or {}}: {last}")

    def _futures_data(self, path: str, params: dict[str, Any]) -> Any:
        payload = self._get_json(self.futures_base_url, path, params)
        if not isinstance(payload, dict):
            raise DataError(f"Unexpected MEXC Futures response type at {path}: {type(payload).__name__}")
        if payload.get("success") is False:
            raise DataError(
                f"MEXC Futures API error at {path}: code={payload.get('code')}, "
                f"message={payload.get('message') or payload.get('msg')}"
            )
        code = payload.get("code", 0)
        if code not in (0, "0", None):
            raise DataError(f"MEXC Futures API error {code} at {path}: {payload.get('message') or payload.get('msg')}")
        if "data" not in payload or payload.get("data") is None:
            raise DataError(f"MEXC Futures returned no data at {path}")
        return payload["data"]

    def _cache_path(self, kind: str, symbol: str, start_ms: int, end_ms: int) -> Path:
        safe = symbol.replace("/", "_").replace(":", "_")
        folder = self.cfg.cache_dir / f"v{VERSION}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{kind}_{safe}_{start_ms}_{end_ms}.csv"

    @staticmethod
    def _futures_kline_frame(data: Any, symbol: str, dataset: str) -> pd.DataFrame:
        if isinstance(data, dict):
            keys = ("time", "open", "high", "low", "close", "vol")
            missing = [key for key in keys if key not in data]
            if missing:
                raise DataError(f"{symbol} {dataset}: MEXC kline response missing fields {missing}")
            lengths = [len(data.get(key, [])) for key in keys]
            if len(set(lengths)) != 1:
                raise DataError(f"{symbol} {dataset}: inconsistent MEXC kline array lengths {dict(zip(keys, lengths))}")
            frame = pd.DataFrame({
                "time": data["time"], "open": data["open"], "high": data["high"],
                "low": data["low"], "close": data["close"], "volume": data["vol"],
            })
            amount = data.get("amount")
            frame["turnover"] = amount if amount is not None and len(amount) == len(frame) else np.nan
        elif isinstance(data, list):
            # MEXC's published response is columnar, but the original bot also
            # handled row-oriented responses. Accept both shapes defensively.
            normalized = []
            for row in data:
                if not isinstance(row, (list, tuple)) or len(row) < 6:
                    continue
                normalized.append({
                    "time": row[0], "open": row[1], "high": row[2], "low": row[3],
                    "close": row[4], "volume": row[5],
                    "turnover": row[6] if len(row) > 6 else np.nan,
                })
            if not normalized:
                raise DataError(f"{symbol} {dataset}: empty/unrecognized MEXC row-oriented kline data")
            frame = pd.DataFrame(normalized)
        else:
            raise DataError(f"{symbol} {dataset}: expected MEXC kline object/rows, got {type(data).__name__}")
        frame["time"] = pd.to_numeric(frame["time"], errors="coerce")
        # MEXC Futures candle times are Unix seconds; normalize to milliseconds.
        if frame["time"].notna().any() and float(frame["time"].dropna().max()) < 100_000_000_000:
            frame["time"] = frame["time"] * 1000
        return frame

    @staticmethod
    def _spot_kline_frame(rows: Any, symbol: str) -> pd.DataFrame:
        if not isinstance(rows, list):
            raise DataError(f"{symbol} Spot: expected MEXC Spot kline array, got {type(rows).__name__}")
        normalized = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
            normalized.append({
                "time": row[0], "open": row[1], "high": row[2], "low": row[3],
                "close": row[4], "volume": row[5],
                "turnover": row[7] if len(row) > 7 else np.nan,
            })
        if not normalized:
            raise DataError(f"{symbol} Spot: MEXC returned no usable 4h candles")
        return pd.DataFrame(normalized)

    def get_klines(self, category: str, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Fetch complete closed 4h Futures or Spot candles in bounded API windows."""
        category = category.lower()
        if category not in {"linear", "futures", "spot"}:
            raise ValueError(f"Unsupported MEXC market category: {category}")
        kind = f"kline_{category}_4h"
        cache = self._cache_path(kind, symbol, start_ms, end_ms)
        if cache.exists():
            return validate_ohlcv(pd.read_csv(cache), symbol, category)

        rows: list[pd.DataFrame] = []
        # Futures endpoint documents a 2,000-candle maximum. Spot docs have
        # historically differed on their maximum; use only 450 bars and limit=500.
        page_bars = 1800 if category in {"linear", "futures"} else 450
        cursor = start_ms
        pages = 0
        while cursor < end_ms:
            chunk_end = min(end_ms, cursor + page_bars * BAR_MS)
            if category in {"linear", "futures"}:
                contract = mexc_contract_symbol(symbol)
                path = f"/api/v1/contract/kline/{contract}"
                params = {
                    "interval": FUTURES_INTERVAL,
                    "start": int(cursor // 1000),
                    "end": int((chunk_end - 1) // 1000),
                }
                data = self._futures_data(path, params)
                part = self._futures_kline_frame(data, symbol, "Futures")
            else:
                spot = mexc_spot_symbol(symbol)
                path = "/api/v3/klines"
                params = {
                    "symbol": spot, "interval": SPOT_INTERVAL,
                    "startTime": int(cursor), "endTime": int(chunk_end - 1), "limit": 500,
                }
                data = self._get_json(self.spot_base_url, path, params)
                part = self._spot_kline_frame(data, symbol)
            part["time"] = pd.to_numeric(part["time"], errors="coerce")
            part = part.dropna(subset=["time"])
            part["time"] = part["time"].astype("int64")
            part = part[(part["time"] >= cursor) & (part["time"] < chunk_end)]
            if not part.empty:
                rows.append(part)
            cursor = chunk_end
            pages += 1
            if pages > 100:
                raise DataError(f"MEXC kline pagination safety stop for {symbol} {category}")

        if not rows:
            raise DataError(f"No MEXC {category} 4h candles for {symbol} in requested interval")
        frame = pd.concat(rows, ignore_index=True)
        frame = validate_ohlcv(frame, symbol, category)
        # API times are candle-open timestamps; only retain candles fully closed by end_ms.
        frame = frame[frame["time"] + BAR_MS <= end_ms].reset_index(drop=True)
        if frame.empty:
            raise DataError(f"No fully closed MEXC {category} 4h candles for {symbol}")
        frame.to_csv(cache, index=False)
        return frame

    def get_mark_klines(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Fetch historical MEXC Fair Price candles (mark-reference proxy) at 4h."""
        cache = self._cache_path("fair_price_kline_4h", symbol, start_ms, end_ms)
        if cache.exists():
            return validate_mark_ohlcv(pd.read_csv(cache), symbol)
        contract = mexc_contract_symbol(symbol)
        rows: list[pd.DataFrame] = []
        cursor = start_ms
        pages = 0
        while cursor < end_ms:
            chunk_end = min(end_ms, cursor + 1800 * BAR_MS)
            path = f"/api/v1/contract/kline/fair_price/{contract}"
            data = self._futures_data(path, {
                "interval": FUTURES_INTERVAL,
                "start": int(cursor // 1000),
                "end": int((chunk_end - 1) // 1000),
            })
            part = self._futures_kline_frame(data, symbol, "Fair Price")
            part = part[["time", "open", "high", "low", "close"]]
            part = part.dropna(subset=["time"])
            part["time"] = part["time"].astype("int64")
            part = part[(part["time"] >= cursor) & (part["time"] < chunk_end)]
            if not part.empty:
                rows.append(part)
            cursor = chunk_end
            pages += 1
            if pages > 100:
                raise DataError(f"MEXC Fair Price pagination safety stop for {symbol}")
        if not rows:
            raise DataError(f"No MEXC Fair Price 4h candles for {symbol}")
        frame = validate_mark_ohlcv(pd.concat(rows, ignore_index=True), symbol)
        frame = frame[frame["time"] + BAR_MS <= end_ms].reset_index(drop=True)
        if frame.empty:
            raise DataError(f"No fully closed MEXC Fair Price candles for {symbol}")
        frame.to_csv(cache, index=False)
        return frame

    def get_open_interest(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Historical OI is deliberately unsupported rather than fabricated.

        MEXC's documented public ticker includes current `holdVol`, but its public
        market API reference does not document an OI history endpoint. A current
        snapshot cannot be backfilled into a 4h history without look-ahead bias.
        """
        raise DataError(
            "MEXC_HISTORICAL_OI_UNAVAILABLE: the public Futures ticker exposes only current holdVol; "
            "the documented public API has no historical OI time series. Strategy B is marked NOT TESTED. "
            "Do not forward-fill the current OI value or infer historical OI from price/volume."
        )

    def get_funding(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Fetch historical MEXC funding events using documented page_num/page_size."""
        cache = self._cache_path("funding_history", symbol, start_ms, end_ms)
        if cache.exists():
            return validate_funding(pd.read_csv(cache), symbol)
        contract = mexc_contract_symbol(symbol)
        rows: list[dict[str, Any]] = []
        page_num = 1
        max_pages = 1000
        total_pages: int | None = None
        while page_num <= max_pages:
            data = self._futures_data("/api/v1/contract/funding_rate/history", {
                "symbol": contract, "page_num": page_num, "page_size": 1000,
            })
            if not isinstance(data, dict):
                raise DataError(f"{symbol}: unexpected MEXC Funding history format")
            result_list = data.get("resultList", [])
            if not isinstance(result_list, list):
                raise DataError(f"{symbol}: MEXC Funding resultList is not a list")
            if total_pages is None:
                try:
                    total_pages = int(data.get("totalPage", 0)) or None
                except (TypeError, ValueError):
                    total_pages = None
            page_times: list[int] = []
            for item in result_list:
                try:
                    ts = int(item["settleTime"])
                    rate = float(item["fundingRate"])
                except (KeyError, TypeError, ValueError):
                    continue
                page_times.append(ts)
                if start_ms <= ts < end_ms:
                    rows.append({"timestamp": ts, "funding_rate": rate})
            if not result_list:
                break
            # MEXC examples return newest events first. Once this page has moved
            # entirely before start_ms, older pages cannot contribute to the range.
            if page_times and max(page_times) < start_ms:
                break
            if total_pages is not None and page_num >= total_pages:
                break
            page_num += 1
            if page_num > max_pages:
                raise DataError(f"{symbol}: MEXC Funding history exceeded {max_pages} pages")
        if not rows:
            raise DataError(f"No MEXC Funding history for {symbol} in requested interval")
        frame = validate_funding(pd.DataFrame(rows), symbol)
        frame.to_csv(cache, index=False)
        return frame

def validate_ohlcv(df: pd.DataFrame, symbol: str, category: str) -> pd.DataFrame:
    required = ["time", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataError(f"{symbol} {category}: missing OHLCV columns {missing}")
    out = df.copy()
    for c in required:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if "turnover" not in out:
        out["turnover"] = np.nan
    out["turnover"] = pd.to_numeric(out["turnover"], errors="coerce")
    out = out.dropna(subset=required)
    out = out[(out["time"] > 0) & (out["open"] > 0) & (out["high"] > 0) &
              (out["low"] > 0) & (out["close"] > 0) & (out["volume"] >= 0)]
    out = out[(out["high"] >= out[["open", "close"]].max(axis=1)) &
              (out["low"] <= out[["open", "close"]].min(axis=1)) & (out["high"] >= out["low"])]
    out["time"] = out["time"].astype("int64")
    out = out.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return out


def validate_mark_ohlcv(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    required = ["time", "open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataError(f"{symbol} mark price: missing columns {missing}")
    out = df.copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=required)
    out = out[(out["time"] > 0) & (out["open"] > 0) & (out["high"] > 0) &
              (out["low"] > 0) & (out["close"] > 0)]
    out = out[(out["high"] >= out[["open", "close"]].max(axis=1)) &
              (out["low"] <= out[["open", "close"]].min(axis=1)) & (out["high"] >= out["low"])]
    out["time"] = out["time"].astype("int64")
    out = out.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    if out.empty:
        raise DataError(f"Invalid mark-price history for {symbol}")
    return out


def validate_oi(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
    out["open_interest"] = pd.to_numeric(out["open_interest"], errors="coerce")
    out = out.dropna().query("timestamp > 0 and open_interest > 0")
    out["timestamp"] = out["timestamp"].astype("int64")
    out = out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if out.empty:
        raise DataError(f"Invalid OI history for {symbol}")
    return out


def validate_funding(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
    out["funding_rate"] = pd.to_numeric(out["funding_rate"], errors="coerce")
    out = out.dropna().query("timestamp > 0")
    out["timestamp"] = out["timestamp"].astype("int64")
    out = out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if out.empty:
        raise DataError(f"Invalid funding history for {symbol}")
    return out


def atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat([(df["high"] - df["low"]), (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.mask((loss == 0) & (gain > 0), 100.0)
    out = out.mask((gain == 0) & (loss > 0), 0.0)
    out = out.mask((gain == 0) & (loss == 0), 50.0)
    return out


def adx_wilder(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = atr_wilder(df, period).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return adx, plus_di, minus_di


def build_daily_ema200(df: pd.DataFrame) -> pd.Series:
    """EMA200 from complete UTC daily candles only, available after that day closes.

    A UTC day is accepted only when all six 4h candles are present at the expected
    timestamps. This prevents a missing 4h candle from silently becoming a fake
    daily close. The EMA is mapped backward-as-of to 4h close times, so a daily
    close is never visible before 00:00 UTC on the following day.
    """
    if df.empty:
        return pd.Series(np.nan, index=df.index, dtype=float)
    times = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype="int64")
    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    day_ms = (times // DAY_MS) * DAY_MS
    complete_daily: list[tuple[int, float]] = []
    for day in np.unique(day_ms):
        mask = day_ms == day
        day_times = times[mask]
        day_closes = closes[mask]
        expected = day + np.arange(6, dtype="int64") * BAR_MS
        if len(day_times) == 6 and np.array_equal(np.sort(day_times), expected):
            # The daily candle closes at midnight immediately after this UTC day.
            close_at = int(day + DAY_MS)
            final_bar_idx = int(np.flatnonzero(mask)[np.argmax(day_times)])
            complete_daily.append((close_at, float(closes[final_bar_idx])))
    if not complete_daily:
        return pd.Series(np.nan, index=df.index, dtype=float)
    daily = pd.DataFrame(complete_daily, columns=["available_at", "close"]).sort_values("available_at")
    daily = daily.drop_duplicates("available_at", keep="last")
    daily_ema = daily["close"].ewm(span=200, adjust=False, min_periods=200).mean()
    available = daily["available_at"].to_numpy(dtype="int64")
    ema_values = daily_ema.to_numpy(dtype=float)
    query = times + BAR_MS
    pos = np.searchsorted(available, query, side="right") - 1
    result = np.full(len(df), np.nan, dtype=float)
    valid = pos >= 0
    result[valid] = ema_values[pos[valid]]
    age_ms = np.full(len(df), np.iinfo(np.int64).max, dtype="int64")
    age_ms[valid] = query[valid] - available[pos[valid]]
    # If a UTC daily close is missing, do not carry the old regime indefinitely.
    stale = age_ms > 30 * 60 * 60 * 1000
    result[stale] = np.nan
    return pd.Series(result, index=df.index, dtype=float)


def attach_asof(left: pd.DataFrame, right: pd.DataFrame, left_time: str, right_time: str,
                columns: list[str], suffix: str) -> pd.DataFrame:
    l = left.copy().sort_values(left_time)
    r = right[[right_time] + columns].copy().sort_values(right_time)
    merged = pd.merge_asof(l, r, left_on=left_time, right_on=right_time,
                           direction="backward", allow_exact_matches=True)
    return merged.rename(columns={c: f"{c}_{suffix}" for c in columns})


def build_features(price: pd.DataFrame, oi: pd.DataFrame | None,
                   funding: pd.DataFrame | None, spot: pd.DataFrame | None) -> pd.DataFrame:
    """Feature frame indexed by 4h candle row; every external series is as-of merged.

    Rolling/recursive price indicators are restarted after every missing 4h candle.
    That avoids treating two non-adjacent observations as consecutive bars.
    """
    df = price.copy().sort_values("time").reset_index(drop=True)
    df["close_time"] = df["time"] + BAR_MS
    times = df["time"].to_numpy(dtype="int64")
    is_new_segment = np.ones(len(df), dtype=bool)
    if len(df) > 1:
        is_new_segment[1:] = np.diff(times) != BAR_MS
    df["_segment_id"] = np.cumsum(is_new_segment).astype("int64")

    float_features = [
        "atr14", "rsi14", "adx14", "plus_di", "minus_di", "ema20", "ema50",
        "ema200_4h", "donchian20_high", "donchian20_low", "donchian10_high",
        "donchian10_low", "vol_ma20", "volume_ratio", "bb_mid", "bb_std",
        "bb_upper", "bb_lower", "signed_volume_proxy_6bar",
    ]
    for col in float_features:
        df[col] = np.nan
    df["signed_volume_proxy"] = np.sign(df["close"] - df["open"]) * df["volume"]

    for _, part in df.groupby("_segment_id", sort=False):
        idx = part.index
        df.loc[idx, "atr14"] = atr_wilder(part).to_numpy(float)
        df.loc[idx, "rsi14"] = rsi_wilder(part["close"]).to_numpy(float)
        adx, plus_di, minus_di = adx_wilder(part)
        df.loc[idx, "adx14"] = adx.to_numpy(float)
        df.loc[idx, "plus_di"] = plus_di.to_numpy(float)
        df.loc[idx, "minus_di"] = minus_di.to_numpy(float)
        for period in (20, 50, 200):
            df.loc[idx, f"ema{period}" if period != 200 else "ema200_4h"] = (
                part["close"].ewm(span=period, adjust=False, min_periods=period).mean().to_numpy(float)
            )
        df.loc[idx, "donchian20_high"] = part["high"].shift(1).rolling(20, min_periods=20).max().to_numpy(float)
        df.loc[idx, "donchian20_low"] = part["low"].shift(1).rolling(20, min_periods=20).min().to_numpy(float)
        df.loc[idx, "donchian10_high"] = part["high"].shift(1).rolling(10, min_periods=10).max().to_numpy(float)
        df.loc[idx, "donchian10_low"] = part["low"].shift(1).rolling(10, min_periods=10).min().to_numpy(float)
        vol_ma20 = part["volume"].shift(1).rolling(20, min_periods=20).mean()
        df.loc[idx, "vol_ma20"] = vol_ma20.to_numpy(float)
        df.loc[idx, "volume_ratio"] = (part["volume"] / vol_ma20.replace(0, np.nan)).to_numpy(float)
        bb_mid = part["close"].rolling(20, min_periods=20).mean()
        bb_std = part["close"].rolling(20, min_periods=20).std(ddof=0)
        df.loc[idx, "bb_mid"] = bb_mid.to_numpy(float)
        df.loc[idx, "bb_std"] = bb_std.to_numpy(float)
        df.loc[idx, "bb_upper"] = (bb_mid + 2.0 * bb_std).to_numpy(float)
        df.loc[idx, "bb_lower"] = (bb_mid - 2.0 * bb_std).to_numpy(float)
        df.loc[idx, "signed_volume_proxy_6bar"] = (
            df.loc[idx, "signed_volume_proxy"].rolling(6, min_periods=6).sum().to_numpy(float)
        )

    df["daily_ema200"] = build_daily_ema200(df)

    if oi is not None and not oi.empty:
        # Conservatively assume an OI observation stamped at a candle start is not
        # usable until that 4h interval has completed.
        oi2 = oi.copy()
        oi2["available_at"] = oi2["timestamp"] + BAR_MS
        oi2["oi_change_4h"] = oi2["open_interest"].pct_change().where(oi2["timestamp"].diff() == BAR_MS)
        df = attach_asof(df, oi2, "close_time", "available_at", ["open_interest", "oi_change_4h"], "oi")
        df["oi_change_4h"] = df["oi_change_4h_oi"]
        df["oi_age_hours"] = (df["close_time"] - df["available_at"]) / 3_600_000
    else:
        df["open_interest_oi"] = np.nan
        df["oi_change_4h"] = np.nan
        df["oi_age_hours"] = np.nan

    if funding is not None and not funding.empty:
        f = funding.copy().sort_values("timestamp")
        f["funding_mean3"] = f["funding_rate"].rolling(3, min_periods=3).mean()
        f_index = pd.to_datetime(f["timestamp"], unit="ms", utc=True)
        funding_time_series = pd.Series(f["funding_rate"].to_numpy(float), index=f_index)
        f["funding_mean7d"] = funding_time_series.rolling("7D", min_periods=3).mean().to_numpy()
        f["funding_p15_90d"] = funding_time_series.rolling("90D", min_periods=30).quantile(0.15).to_numpy()
        f["funding_p85_90d"] = funding_time_series.rolling("90D", min_periods=30).quantile(0.85).to_numpy()
        intervals = f["timestamp"].diff().dropna()
        interval_h = float(intervals.median() / 3_600_000) if len(intervals) else 8.0
        f["funding_interval_hours"] = interval_h
        df = attach_asof(df, f, "close_time", "timestamp",
                         ["funding_rate", "funding_mean3", "funding_mean7d", "funding_p15_90d", "funding_p85_90d", "funding_interval_hours"], "fund")
        df["funding_age_hours"] = (df["close_time"] - df["timestamp"]) / 3_600_000
        df["funding_p15_90d"] = df["funding_p15_90d_fund"]
        df["funding_p85_90d"] = df["funding_p85_90d_fund"]
    else:
        for c in ["funding_rate_fund", "funding_mean3_fund", "funding_mean7d_fund",
                  "funding_interval_hours_fund", "funding_age_hours", "funding_p15_90d", "funding_p85_90d"]:
            df[c] = np.nan

    if spot is not None and not spot.empty:
        s = spot[["time", "open", "high", "low", "close", "volume", "turnover"]].copy()
        s = s.rename(columns={c: f"spot_{c}" for c in ["open", "high", "low", "close", "volume", "turnover"]})
        s["spot_close_time"] = s["time"] + BAR_MS
        df = attach_asof(df, s, "close_time", "spot_close_time", ["spot_open", "spot_high", "spot_low", "spot_close", "spot_volume", "spot_turnover"], "tmp")
        df["spot_age_hours"] = (df["close_time"] - df["spot_close_time"]) / 3_600_000
        df["basis_pct"] = (df["close"] / df["spot_close_tmp"] - 1.0) * 100.0
        # We deliberately use closing basis for the stop test. Cross-comparing
        # separate spot/perp OHLC extremes would fabricate a spread that may never
        # have existed at the same moment.
        df["basis_worst_pct"] = df["basis_pct"]
    else:
        df["spot_open_tmp"] = np.nan
        df["spot_close_tmp"] = np.nan
        df["spot_low_tmp"] = np.nan
        df["spot_close_time"] = np.nan
        df["spot_age_hours"] = np.nan
        df["basis_pct"] = np.nan
        df["basis_worst_pct"] = np.nan
    return df


def make_signal(symbol: str, strategy: str, direction: str, i: int, frame: pd.DataFrame,
                stop: float, target: float | None, reason: str, **extra: Any) -> dict[str, Any]:
    row = frame.iloc[i]
    return {
        "symbol": symbol, "strategy": strategy, "direction": direction,
        "signal_i": int(i), "entry_i": int(i + 1),
        "signal_time": pd.Timestamp(int(row["close_time"]), unit="ms", tz="UTC").isoformat(),
        "entry_time": pd.Timestamp(int(row["close_time"]), unit="ms", tz="UTC").isoformat(),
        "signal_close": float(row["close"]), "stop_price": float(stop),
        "target_price": float(target) if target is not None and np.isfinite(target) else np.nan,
        "reason": reason,
        "candidate_status": "PENDING_REPLAY",
        **extra,
    }


def trend_breakout_signals(symbol: str, df: pd.DataFrame, test_start: int, test_end: int) -> list[dict[str, Any]]:
    out = []
    for i, r in df.iterrows():
        if r["close_time"] < test_start or r["close_time"] > test_end:
            continue
        required = [r.get("atr14"), r.get("daily_ema200"), r.get("adx14"), r.get("volume_ratio"), r.get("donchian20_high"), r.get("donchian20_low")]
        if not np.all(np.isfinite(required)) or r["atr14"] <= 0:
            continue
        if i > 0 and int(df.iloc[i]["time"] - df.iloc[i - 1]["time"]) != BAR_MS:
            continue
        long_ok = (r["close"] > r["donchian20_high"] and r["close"] > r["daily_ema200"]
                   and r["adx14"] >= 18 and r["volume_ratio"] >= 1.25)
        short_ok = (r["close"] < r["donchian20_low"] and r["close"] < r["daily_ema200"]
                    and r["adx14"] >= 18 and r["volume_ratio"] >= 1.25)
        if long_ok:
            out.append(make_signal(symbol, STRATEGIES[0], "LONG", i, df, r["close"] - 2.0 * r["atr14"], None,
                                   "20-bar breakout; daily EMA200 up; ADX>=18; volume>=1.25x", trail_atr=3.0, max_hold=270))
        elif short_ok:
            out.append(make_signal(symbol, STRATEGIES[0], "SHORT", i, df, r["close"] + 2.0 * r["atr14"], None,
                                   "20-bar breakdown; daily EMA200 down; ADX>=18; volume>=1.25x", trail_atr=3.0, max_hold=270))
    return out


def squeeze_signals(symbol: str, df: pd.DataFrame, test_start: int, test_end: int) -> list[dict[str, Any]]:
    out = []
    for i, r in df.iterrows():
        if r["close_time"] < test_start or r["close_time"] > test_end:
            continue
        fields = [r.get("atr14"), r.get("donchian20_low"), r.get("donchian20_high"), r.get("oi_change_4h"),
                  r.get("funding_rate_fund"), r.get("funding_p15_90d"), r.get("funding_p85_90d"), r.get("volume_ratio")]
        if not np.all(np.isfinite(fields)) or r["atr14"] <= 0:
            continue
        if r.get("oi_age_hours", 999) > 8 or r.get("funding_age_hours", 999) > 24:
            continue
        if i > 0 and int(df.iloc[i]["time"] - df.iloc[i - 1]["time"]) != BAR_MS:
            continue
        # Sweep & reclaim, accompanied by a sharp OI contraction and crowded-side funding.
        long_ok = (r["low"] < r["donchian20_low"] and r["close"] > r["donchian20_low"]
                   and r["close"] > r["open"] and r["oi_change_4h"] <= -0.015
                   and r["funding_rate_fund"] <= r["funding_p15_90d"] and r["volume_ratio"] >= 1.5)
        short_ok = (r["high"] > r["donchian20_high"] and r["close"] < r["donchian20_high"]
                    and r["close"] < r["open"] and r["oi_change_4h"] <= -0.015
                    and r["funding_rate_fund"] >= r["funding_p85_90d"] and r["volume_ratio"] >= 1.5)
        if long_ok:
            stop = r["low"] - 0.25 * r["atr14"]
            risk = r["close"] - stop
            if 0 < risk <= 4 * r["atr14"]:
                out.append(make_signal(symbol, STRATEGIES[1], "LONG", i, df, stop, r["close"] + 2 * risk,
                                       "low sweep+reclaim; OI<=-1.5%; funding bottom 15%; volume>=1.5x",
                                       max_hold=20, oi_change_pct=r["oi_change_4h"] * 100,
                                       funding_rate=r["funding_rate_fund"], signed_volume_proxy=float(r["signed_volume_proxy_6bar"])))
        elif short_ok:
            stop = r["high"] + 0.25 * r["atr14"]
            risk = stop - r["close"]
            if 0 < risk <= 4 * r["atr14"]:
                out.append(make_signal(symbol, STRATEGIES[1], "SHORT", i, df, stop, r["close"] - 2 * risk,
                                       "high sweep+reject; OI<=-1.5%; funding top 15%; volume>=1.5x",
                                       max_hold=20, oi_change_pct=r["oi_change_4h"] * 100,
                                       funding_rate=r["funding_rate_fund"], signed_volume_proxy=float(r["signed_volume_proxy_6bar"])))
    return out


def mean_reversion_signals(symbol: str, df: pd.DataFrame, test_start: int, test_end: int) -> list[dict[str, Any]]:
    out = []
    for i, r in df.iterrows():
        if r["close_time"] < test_start or r["close_time"] > test_end:
            continue
        fields = [r.get("atr14"), r.get("bb_mid"), r.get("bb_upper"), r.get("bb_lower"), r.get("rsi14"), r.get("adx14")]
        if not np.all(np.isfinite(fields)) or r["atr14"] <= 0:
            continue
        if i > 0 and int(df.iloc[i]["time"] - df.iloc[i - 1]["time"]) != BAR_MS:
            continue
        long_ok = r["low"] < r["bb_lower"] and r["close"] > r["bb_lower"] and r["rsi14"] <= 40 and r["adx14"] < 18
        short_ok = r["high"] > r["bb_upper"] and r["close"] < r["bb_upper"] and r["rsi14"] >= 60 and r["adx14"] < 18
        if long_ok:
            stop = min(r["low"] - 0.25 * r["atr14"], r["close"] - 1.0 * r["atr14"])
            risk = r["close"] - stop
            if 0 < risk <= 4 * r["atr14"] and r["bb_mid"] > r["close"]:
                out.append(make_signal(symbol, STRATEGIES[4], "LONG", i, df, stop, r["bb_mid"],
                                       "range regime ADX<18; lower-band rejection; RSI<=40", max_hold=24))
        elif short_ok:
            stop = max(r["high"] + 0.25 * r["atr14"], r["close"] + 1.0 * r["atr14"])
            risk = stop - r["close"]
            if 0 < risk <= 4 * r["atr14"] and r["bb_mid"] < r["close"]:
                out.append(make_signal(symbol, STRATEGIES[4], "SHORT", i, df, stop, r["bb_mid"],
                                       "range regime ADX<18; upper-band rejection; RSI>=60", max_hold=24))
    return out


def _relative_strength_ranks(all_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cross-sectional 7d/30d excess-return ranks; BTC is benchmark, never a candidate.

    Lookbacks use exact elapsed timestamps rather than row shifts, so missing candles
    cannot silently turn a 7-day horizon into a longer/shorter period.
    """
    btc_df = all_frames.get("BTCUSDT")
    if btc_df is None:
        return pd.DataFrame()
    btc = pd.Series(btc_df["close"].to_numpy(float), index=btc_df["close_time"].to_numpy("int64"))
    scores: dict[str, pd.Series] = {}
    for symbol, df in all_frames.items():
        if symbol == "BTCUSDT":
            continue
        idx = df["close_time"].to_numpy(dtype="int64")
        close = pd.Series(df["close"].to_numpy(float), index=idx)
        btc_now = btc.reindex(idx).to_numpy(float)
        past7 = close.reindex(idx - 42 * BAR_MS).to_numpy(float)
        past30 = close.reindex(idx - 180 * BAR_MS).to_numpy(float)
        btc_past7 = btc.reindex(idx - 42 * BAR_MS).to_numpy(float)
        btc_past30 = btc.reindex(idx - 180 * BAR_MS).to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            own7 = close.to_numpy(float) / past7 - 1.0
            own30 = close.to_numpy(float) / past30 - 1.0
            btc7 = btc_now / btc_past7 - 1.0
            btc30 = btc_now / btc_past30 - 1.0
        score = 0.5 * (own7 - btc7) + 0.5 * (own30 - btc30)
        scores[symbol] = pd.Series(score, index=idx)
    if not scores:
        return pd.DataFrame()
    wide = pd.DataFrame(scores).sort_index()
    return wide.rank(axis=1, pct=True, method="average")


def relative_strength_signals(all_frames: dict[str, pd.DataFrame], test_start: int, test_end: int,
                              min_cross_section: int) -> list[dict[str, Any]]:
    ranks = _relative_strength_ranks(all_frames)
    if ranks.empty:
        return []
    out: list[dict[str, Any]] = []
    for symbol, df in all_frames.items():
        if symbol == "BTCUSDT" or symbol not in ranks.columns:
            continue
        sym_rank = ranks[symbol].reindex(df["close_time"].astype("int64").to_numpy())
        for i, r in df.iterrows():
            if r["close_time"] < test_start or r["close_time"] > test_end:
                continue
            rank = sym_rank.iloc[i] if i < len(sym_rank) else np.nan
            if not np.isfinite(rank) or not np.isfinite(r.get("daily_ema200", np.nan)) or not np.isfinite(r.get("atr14", np.nan)):
                continue
            if i > 0 and int(df.iloc[i]["time"] - df.iloc[i - 1]["time"]) != BAR_MS:
                continue
            cross_n = int(ranks.loc[int(r["close_time"])].count()) if int(r["close_time"]) in ranks.index else 0
            if cross_n < min_cross_section:
                continue
            if rank >= 0.80 and r["close"] > r["daily_ema200"]:
                out.append(make_signal(symbol, STRATEGIES[3], "LONG", i, df,
                                       r["close"] - 2.5 * r["atr14"], None,
                                       "cross-sectional relative strength top 20%; above daily EMA200",
                                       max_hold=180, rank_pct=float(rank)))
            elif rank <= 0.20 and r["close"] < r["daily_ema200"]:
                out.append(make_signal(symbol, STRATEGIES[3], "SHORT", i, df,
                                       r["close"] + 2.5 * r["atr14"], None,
                                       "cross-sectional relative strength bottom 20%; below daily EMA200",
                                       max_hold=180, rank_pct=float(rank)))
    return out


def daily_rebalance_relative_strength_signals(
    base_signals: list[dict[str, Any]], all_frames: dict[str, pd.DataFrame]
) -> list[dict[str, Any]]:
    """One cross-sectional decision per UTC day, using only the completed day-end 4h bar.

    The baseline D engine evaluates every completed 4h bar. This audit variant keeps
    the exact same score, thresholds, EMA regime, stop and exit rules, but restricts
    new decisions to UTC daily closes (close_time % 24h == 0). It is a cadence test,
    not a parameter optimization.
    """
    daily: list[dict[str, Any]] = []
    for signal in base_signals:
        frame = all_frames.get(str(signal.get("symbol")))
        idx = int(signal.get("signal_i", -1))
        if frame is None or idx < 0 or idx >= len(frame):
            continue
        close_ms = int(frame.iloc[idx]["close_time"])
        if close_ms % DAY_MS != 0:
            continue
        item = dict(signal)
        item["strategy"] = D_DAILY_STRATEGY
        item["research_variant"] = "UTC_DAILY_REBALANCE"
        item["candidate_status"] = "PENDING_REPLAY"
        item["reason"] = str(item.get("reason", "")) + "; evaluated once at completed UTC daily close"
        daily.append(item)
    return daily


def _round_trip_fee_rate(cfg: Config) -> float:
    """Approximate round-trip exchange fees; slippage is already embedded in fill prices."""
    return 2.0 * cfg.fee_rate


def _round_trip_friction_rate(cfg: Config) -> float:
    """Estimated fee + slippage friction, used only as a strategy-entry hurdle."""
    return 2.0 * (cfg.fee_rate + cfg.slippage)


def _exit_fill(direction: str, raw_price: float, slip: float) -> float:
    return raw_price * (1 - slip) if direction == "LONG" else raw_price * (1 + slip)


def _entry_fill(direction: str, raw_price: float, slip: float) -> float:
    return raw_price * (1 + slip) if direction == "LONG" else raw_price * (1 - slip)


def simulate_directional(symbol: str, df: pd.DataFrame, signals: list[dict[str, Any]], cfg: Config,
                          rank_map: dict[int, float] | None = None) -> list[dict[str, Any]]:
    """One-position-per-symbol replay. Stop wins when TP and SL occur in the same 4h bar."""
    by_i: dict[int, list[dict[str, Any]]] = {}
    for sig in signals:
        sig.setdefault("candidate_status", "PENDING_REPLAY")
        by_i.setdefault(int(sig["entry_i"]), []).append(sig)
    trades: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    blocked_entry_indices: set[int] = set()
    open_arr = df["open"].to_numpy(float); high_arr = df["high"].to_numpy(float)
    low_arr = df["low"].to_numpy(float); close_arr = df["close"].to_numpy(float)
    time_arr = df["time"].to_numpy("int64"); atr_arr = df["atr14"].to_numpy(float)
    # No position exists before the earliest candidate in this replay. Starting here
    # preserves the exact execution logic while making independent candidate-path
    # simulations cheap enough to run for every D signal.
    start_i = min(by_i) if by_i else len(df)
    last_candidate_i = max(by_i) if by_i else -1
    for i in range(start_i, len(df)):
        row = df.iloc[i]
        was_active_at_bar_open = active is not None
        # If data has a gap while a position is open, flatten at next observed open.
        if active is not None and i > active["last_i"] and time_arr[i] - time_arr[i - 1] != BAR_MS:
            raw_exit = open_arr[i]
            trades.append(finish_directional(active, i, raw_exit, "DATA_GAP_FLATTENED", time_arr, cfg, exit_at_open=True))
            active = None
            blocked_entry_indices.add(i)
        if active is not None:
            direction = active["direction"]
            stop = active["stop_current"]
            target = active.get("target")
            op, hi, lo, cl = open_arr[i], high_arr[i], low_arr[i], close_arr[i]
            stop_hit = (lo <= stop) if direction == "LONG" else (hi >= stop)
            target_hit = (target is not None and np.isfinite(target) and
                          ((hi >= target) if direction == "LONG" else (lo <= target)))
            if stop_hit:
                # Gap-through stops are filled at the worse bar open, then slippage.
                raw_exit = min(stop, op) if direction == "LONG" else max(stop, op)
                trades.append(finish_directional(active, i, raw_exit, "STOP", time_arr, cfg))
                active = None
            elif target_hit:
                raw_exit = max(target, op) if direction == "LONG" else min(target, op)
                trades.append(finish_directional(active, i, raw_exit, "TARGET", time_arr, cfg))
                active = None
            else:
                # Strategy-specific close-based exits use only data available at this bar close.
                exit_reason = None
                if active["strategy"] == STRATEGIES[0]:
                    if direction == "LONG" and np.isfinite(row.get("donchian10_low", np.nan)) and cl < row["donchian10_low"]:
                        exit_reason = "CHANNEL_EXIT"
                    elif direction == "SHORT" and np.isfinite(row.get("donchian10_high", np.nan)) and cl > row["donchian10_high"]:
                        exit_reason = "CHANNEL_EXIT"
                elif str(active["strategy"]).startswith("D_RELATIVE_STRENGTH"):
                    rank = (rank_map or {}).get(int(row["close_time"]), np.nan)
                    if (direction == "LONG" and np.isfinite(rank) and rank < 0.60) or (direction == "SHORT" and np.isfinite(rank) and rank > 0.40):
                        exit_reason = "RANK_EXIT"
                if exit_reason or i - active["entry_i"] + 1 >= int(active["max_hold"]):
                    close_reason = exit_reason or "TIME_EXIT"
                    # A condition evaluated on the completed candle can only be
                    # acted on at the next observable open, not retroactively at close.
                    if i + 1 < len(df):
                        trades.append(finish_directional(
                            active, i + 1, open_arr[i + 1], close_reason + "_NEXT_OPEN",
                            time_arr, cfg, exit_at_open=True))
                        active = None
                        blocked_entry_indices.add(i + 1)
                    else:
                        active["pending_exit_reason"] = close_reason
                else:
                    # Chandelier trail for A: current candle updates the stop for the NEXT candle only.
                    if active["strategy"] == STRATEGIES[0] and np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        if direction == "LONG":
                            active["best_price"] = max(active["best_price"], hi)
                            active["stop_current"] = max(active["stop_current"], active["best_price"] - 3.0 * atr_arr[i])
                        else:
                            active["best_price"] = min(active["best_price"], lo)
                            active["stop_current"] = min(active["stop_current"], active["best_price"] + 3.0 * atr_arr[i])
                    active["last_i"] = i
                    active["mfe_raw"] = max(active["mfe_raw"], hi - active["entry_fill"] if direction == "LONG" else active["entry_fill"] - lo)
                    active["mae_raw"] = min(active["mae_raw"], lo - active["entry_fill"] if direction == "LONG" else active["entry_fill"] - hi)
        # New signal is generated after the previous candle close; entry is THIS candle open.
        # Every candidate receives an explicit reason if it cannot become a trade.
        candidates = by_i.get(i, [])
        if candidates:
            if active is not None:
                for candidate in candidates:
                    candidate["candidate_status"] = "BLOCKED_POSITION_ALREADY_OPEN"
            elif was_active_at_bar_open:
                for candidate in candidates:
                    candidate["candidate_status"] = "BLOCKED_POSITION_CLOSED_DURING_ENTRY_BAR"
            elif i in blocked_entry_indices:
                for candidate in candidates:
                    candidate["candidate_status"] = "BLOCKED_EXIT_ON_ENTRY_OPEN"
            elif i == 0 or int(time_arr[i] - time_arr[i - 1]) != BAR_MS:
                for candidate in candidates:
                    candidate["candidate_status"] = "BLOCKED_MISSING_PREVIOUS_4H_BAR"
            else:
                sig = candidates[0]
                for duplicate in candidates[1:]:
                    duplicate["candidate_status"] = "BLOCKED_DUPLICATE_ENTRY_SLOT"
                direction = sig["direction"]
                entry = _entry_fill(direction, open_arr[i], cfg.slippage)
                stop = float(sig["stop_price"])
                target_value = sig.get("target_price", np.nan)
                target = float(target_value) if target_value is not None and pd.notna(target_value) else None
                # If the market gaps beyond the intended stop/target before entry, do not invent a fill.
                if (direction == "LONG" and entry <= stop) or (direction == "SHORT" and entry >= stop):
                    sig["candidate_status"] = "BLOCKED_GAP_PAST_STOP"
                elif target is not None and ((direction == "LONG" and entry >= target) or (direction == "SHORT" and entry <= target)):
                    sig["candidate_status"] = "BLOCKED_GAP_PAST_TARGET"
                else:
                    risk_price = abs(entry - stop) / entry
                    # Entry slippage is already reflected in `entry`; reserve one exit
                    # slippage plus round-trip fees on top of price risk to size R conservatively.
                    risk_fraction = risk_price + cfg.slippage + _round_trip_fee_rate(cfg)
                    if risk_fraction <= 0 or risk_fraction > 0.20:
                        sig["candidate_status"] = "BLOCKED_RISK_DISTANCE_OVER_20PCT"
                    else:
                        sig["candidate_status"] = "ENTERED"
                        active = {
                            **sig, "entry_i": i, "entry_fill": entry, "entry_raw": open_arr[i],
                            "stop_initial": stop, "stop_current": stop, "target": target,
                            "risk_fraction": risk_fraction, "last_i": i,
                            "best_price": high_arr[i] if direction == "LONG" else low_arr[i],
                            "mfe_raw": max(0.0, high_arr[i] - entry if direction == "LONG" else entry - low_arr[i]),
                            "mae_raw": min(0.0, low_arr[i] - entry if direction == "LONG" else entry - high_arr[i]),
                        }
                        # The entry candle is part of the trade. Resolve same-candle stop/target
                        # conservatively (stop first), then trail only for subsequent candles.
                        stop_hit_entry = (low_arr[i] <= stop) if direction == "LONG" else (high_arr[i] >= stop)
                        target_hit_entry = (target is not None and
                                            ((high_arr[i] >= target) if direction == "LONG" else (low_arr[i] <= target)))
                        if stop_hit_entry:
                            raw_exit = min(stop, open_arr[i]) if direction == "LONG" else max(stop, open_arr[i])
                            trades.append(finish_directional(active, i, raw_exit, "STOP_ENTRY_BAR", time_arr, cfg))
                            active = None
                        elif target_hit_entry:
                            raw_exit = max(target, open_arr[i]) if direction == "LONG" else min(target, open_arr[i])
                            trades.append(finish_directional(active, i, raw_exit, "TARGET_ENTRY_BAR", time_arr, cfg))
                            active = None
                        elif active["strategy"] == STRATEGIES[0] and np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                            if direction == "LONG":
                                active["stop_current"] = max(active["stop_current"], active["best_price"] - 3.0 * atr_arr[i])
                            else:
                                active["stop_current"] = min(active["stop_current"], active["best_price"] + 3.0 * atr_arr[i])
        # Once the final candidate has been evaluated and its position is flat, later
        # bars cannot affect this replay. This especially accelerates one-signal paths.
        if active is None and i >= last_candidate_i:
            break
    for pending_sig in signals:
        if pending_sig.get("candidate_status") == "PENDING_REPLAY":
            pending_sig["candidate_status"] = "BLOCKED_NO_EXECUTABLE_NEXT_BAR"
    if active is not None and len(df):
        pending = active.get("pending_exit_reason")
        reason = f"OPEN_AT_END_{pending}_PENDING" if pending else "OPEN_AT_END"
        trades.append(finish_directional(active, len(df) - 1, close_arr[-1], reason, time_arr, cfg))
    return trades


def finish_directional(active: dict[str, Any], exit_i: int, raw_exit: float, reason: str,
                        time_arr: np.ndarray, cfg: Config, exit_at_open: bool = False) -> dict[str, Any]:
    direction = active["direction"]
    exit_fill = _exit_fill(direction, float(raw_exit), cfg.slippage)
    sign = 1.0 if direction == "LONG" else -1.0
    raw_gross = sign * (float(raw_exit) - float(active["entry_raw"])) / float(active["entry_raw"])
    after_slippage = sign * (exit_fill - active["entry_fill"]) / active["entry_fill"]
    slippage_cost = raw_gross - after_slippage
    fee_cost = _round_trip_fee_rate(cfg)
    net = after_slippage - fee_cost
    total_cost = raw_gross - net
    risk = float(active["risk_fraction"])
    out = {k: v for k, v in active.items() if k not in {"rank_map", "last_i", "best_price", "mfe_raw", "mae_raw", "stop_current"}}
    out.update({
        "exit_time": pd.Timestamp(int(time_arr[exit_i] if exit_at_open else time_arr[exit_i] + BAR_MS), unit="ms", tz="UTC").isoformat(),
        "exit_i": int(exit_i), "exit_price": float(exit_fill), "exit_price_raw": float(raw_exit), "exit_reason": reason,
        "gross_return_pct": raw_gross * 100, "return_after_slippage_before_fees_pct": after_slippage * 100,
        "slippage_cost_pct": slippage_cost * 100, "fee_cost_pct": fee_cost * 100,
        "net_return_pct": net * 100, "cost_pct": total_cost * 100, "risk_pct": risk * 100,
        "r_multiple": net / risk if risk > 0 else np.nan,
        "bars_held": int(max(1, exit_i - active["entry_i"] + (0 if exit_at_open else 1))),
        "mfe_r": (active["mfe_raw"] / active["entry_fill"]) / risk if risk > 0 else np.nan,
        "mae_r": (active["mae_raw"] / active["entry_fill"]) / risk if risk > 0 else np.nan,
        "return_pct": net * 100,
    })
    return out


def _funding_cashflow_sum(events: pd.DataFrame, close_times: np.ndarray,
                          perp_closes: np.ndarray, entry_perp_raw: float,
                          mark_times: np.ndarray | None = None,
                          mark_closes: np.ndarray | None = None) -> float:
    """Funding received by a fixed-quantity short, scaled by settlement mark/entry notional.

    Prefer the latest completed 4h MEXC Fair Price close at/before each settlement.
    Only when that mark candle is missing/stale does the function use the latest
    completed traded-price close as a documented approximation.
    """
    if events.empty or entry_perp_raw <= 0:
        return 0.0
    total = 0.0
    for ts, rate in events[["timestamp", "funding_rate"]].itertuples(index=False, name=None):
        mark = float(entry_perp_raw)
        if mark_times is not None and mark_closes is not None and len(mark_times):
            mark_idx = int(np.searchsorted(mark_times, int(ts), side="right") - 1)
            if mark_idx >= 0 and int(ts) - int(mark_times[mark_idx]) <= BAR_MS:
                mark = float(mark_closes[mark_idx])
            else:
                # Explicit fallback only if a recent mark candle is missing.
                price_idx = int(np.searchsorted(close_times, int(ts), side="right") - 1)
                if price_idx >= 0:
                    mark = float(perp_closes[price_idx])
        else:
            price_idx = int(np.searchsorted(close_times, int(ts), side="right") - 1)
            if price_idx >= 0:
                mark = float(perp_closes[price_idx])
        total += float(rate) * (mark / float(entry_perp_raw))
    return total


def _carry_trade_record(symbol: str, active: dict[str, Any], raw_spot_exit: float,
                        raw_perp_exit: float, exit_ts: int, reason: str,
                        bars_held: int, funding_sum: float, cfg: Config) -> dict[str, Any]:
    spot_exit_fill = raw_spot_exit * (1 - cfg.slippage)
    perp_exit_fill = raw_perp_exit * (1 + cfg.slippage)
    spot_leg_exec = spot_exit_fill / active["spot_entry_fill"] - 1.0
    perp_leg_exec = (active["perp_entry_fill"] - perp_exit_fill) / active["perp_entry_fill"]
    exec_gross = (spot_leg_exec + perp_leg_exec + funding_sum) / 2.0
    spot_leg_raw = raw_spot_exit / active["spot_entry_raw"] - 1.0
    perp_leg_raw = (active["perp_entry_raw"] - raw_perp_exit) / active["perp_entry_raw"]
    raw_gross = (spot_leg_raw + perp_leg_raw + funding_sum) / 2.0
    slippage_cost = raw_gross - exec_gross
    fee_cost = _round_trip_fee_rate(cfg)
    net = exec_gross - fee_cost
    total_cost = raw_gross - net
    return {
        "symbol": symbol, "strategy": STRATEGIES[2], "direction": "SPOT_LONG_PERP_SHORT",
        "signal_time": active["signal_time"], "entry_time": active["entry_time"],
        "exit_time": pd.Timestamp(int(exit_ts), unit="ms", tz="UTC").isoformat(),
        "entry_price": active["perp_entry_fill"], "exit_price": perp_exit_fill,
        "entry_price_raw": active["perp_entry_raw"], "exit_price_raw": raw_perp_exit,
        "spot_entry": active["spot_entry_fill"], "spot_exit": spot_exit_fill,
        "spot_entry_raw": active["spot_entry_raw"], "spot_exit_raw": raw_spot_exit,
        "entry_basis_pct": active["entry_basis_pct"],
        "exit_basis_pct": (raw_perp_exit / raw_spot_exit - 1.0) * 100.0 if raw_spot_exit > 0 else np.nan,
        "funding_sum_pct_per_leg": funding_sum * 100,
        "spot_leg_return_pct": spot_leg_exec * 100, "perp_leg_return_pct": perp_leg_exec * 100,
        "gross_return_pct": raw_gross * 100,
        "return_after_slippage_before_fees_pct": exec_gross * 100,
        "slippage_cost_pct": slippage_cost * 100, "fee_cost_pct": fee_cost * 100,
        "net_return_pct": net * 100, "return_pct": net * 100, "cost_pct": total_cost * 100,
        "exit_reason": reason, "bars_held": int(max(1, bars_held)), "r_multiple": np.nan,
    }


def simulate_carry(symbol: str, df: pd.DataFrame, funding: pd.DataFrame, cfg: Config,
                   mark: pd.DataFrame | None = None,
                   signal_log: list[dict[str, Any]] | None = None,
                   test_start: int | None = None,
                   test_end: int | None = None) -> list[dict[str, Any]]:
    """Long spot + short perp cash-and-carry; equal initial notionals, no leverage model.

    A 4h spot row must match the perpetual row exactly for entry/marking. If spot data
    disappears mid-position, the pair is flattened at the first resumed matched bar open.
    """
    required = {"spot_open_tmp", "spot_close_tmp", "spot_age_hours", "basis_pct"}
    if funding is None or funding.empty or not required.issubset(df.columns):
        return []
    f = funding.sort_values("timestamp").reset_index(drop=True)
    start_times = df["time"].to_numpy("int64")
    close_times = df["close_time"].to_numpy("int64")
    open_perp = df["open"].to_numpy(float)
    close_perp = df["close"].to_numpy(float)
    mark_times = (mark["time"].to_numpy("int64") + BAR_MS) if mark is not None and len(mark) else None
    mark_closes = mark["close"].to_numpy(float) if mark is not None and len(mark) else None
    spot_open = df["spot_open_tmp"].to_numpy(float)
    spot_close = df["spot_close_tmp"].to_numpy(float)
    spot_age = pd.to_numeric(df["spot_age_hours"], errors="coerce").to_numpy(float)
    basis = df["basis_pct"].to_numpy(float)
    spot_valid = np.isfinite(spot_age) & (np.abs(spot_age) <= 0.01) & np.isfinite(spot_open) & np.isfinite(spot_close) & (spot_open > 0) & (spot_close > 0)

    signals: set[int] = set()
    funding_times = f["timestamp"].to_numpy(dtype="int64")
    funding_rates = f["funding_rate"].to_numpy(dtype=float)
    interval_h = float(np.median(np.diff(funding_times)) / 3_600_000) if len(funding_times) > 1 else 8.0
    if not np.isfinite(interval_h) or interval_h <= 0:
        interval_h = 8.0
    expected_cost_combined_pct = _round_trip_friction_rate(cfg) * 100.0
    max_funding_stale_hours = max(12.0, 2.0 * interval_h)
    for i, ts in enumerate(close_times):
        if test_start is not None and int(ts) < int(test_start):
            continue
        if test_end is not None and int(ts) > int(test_end):
            continue
        if not spot_valid[i] or not np.isfinite(basis[i]) or not (-0.5 <= basis[i] <= 1.0):
            continue
        last_pos = int(np.searchsorted(funding_times, int(ts), side="right") - 1)
        if last_pos < 2:
            continue
        if int(ts) - int(funding_times[last_pos]) > max_funding_stale_hours * 3_600_000:
            continue
        recent = funding_rates[last_pos - 2:last_pos + 1]
        trailing_start = int(np.searchsorted(funding_times, int(ts) - 7 * DAY_MS, side="left"))
        trailing = funding_rates[trailing_start:last_pos + 1]
        if not len(trailing):
            continue
        estimate7d_sum = float(np.mean(trailing)) * (7 * 24 / max(interval_h, 1.0))
        expected_yield_combined_pct = estimate7d_sum * 100.0 / 2.0
        if np.all(recent > 0) and expected_yield_combined_pct > expected_cost_combined_pct * 1.25:
            signals.add(i)
            if signal_log is not None:
                next_entry_time = (pd.Timestamp(int(start_times[i + 1]), unit="ms", tz="UTC").isoformat()
                                   if i + 1 < len(df) else None)
                signal_log.append({
                    "symbol": symbol, "strategy": STRATEGIES[2], "direction": "SPOT_LONG_PERP_SHORT",
                    "signal_i": int(i), "entry_i": int(i + 1),
                    "signal_time": pd.Timestamp(int(ts), unit="ms", tz="UTC").isoformat(),
                    "entry_time": next_entry_time, "signal_close": float(df.iloc[i]["close"]),
                    "stop_price": np.nan, "target_price": np.nan,
                    "basis_pct": float(basis[i]), "funding_mean_7d": float(np.mean(trailing)),
                    "expected_7d_yield_combined_pct": expected_yield_combined_pct,
                    "reason": "3 latest funding settlements positive; projected 7d carry exceeds 1.25x estimated round-trip friction",
                })

    trades: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    for i in range(len(df)):
        start_ts = int(start_times[i])
        close_ts = int(close_times[i])
        was_active_at_bar_open = active is not None
        perp_gap = i > 0 and int(start_times[i] - start_times[i - 1]) != BAR_MS

        if active is not None:
            # A close-based condition is executable only at the next observable open.
            # If spot data is missing, retain the exit reason and close at the first
            # synchronized pair open after the data gap.
            if not spot_valid[i]:
                active["spot_gap_pending"] = True
            elif active.get("pending_exit_reason") or active.get("spot_gap_pending") or perp_gap:
                events = f[(f["timestamp"] > active["entry_time_ms"]) &
                           (f["timestamp"] <= start_ts) &
                           (f["timestamp"] > active["last_funding_ts"])]
                if len(events):
                    active["funding_sum"] += _funding_cashflow_sum(events, close_times, close_perp, active["perp_entry_raw"], mark_times, mark_closes)
                    active["last_funding_ts"] = int(events["timestamp"].max())
                pending_reason = active.get("pending_exit_reason")
                if pending_reason:
                    reason = pending_reason + ("_DELAYED_BY_DATA_GAP" if active.get("spot_gap_pending") or perp_gap else "_NEXT_OPEN")
                else:
                    reason = "SPOT_OR_PERP_DATA_GAP_FLATTENED"
                trades.append(_carry_trade_record(
                    symbol, active, float(spot_open[i]), float(open_perp[i]), start_ts,
                    reason, i - active["entry_i"], active["funding_sum"], cfg))
                active = None
            else:
                # Accrue settlements that occurred after entry and no later than this
                # completed candle close. Funding at exactly entry time is excluded.
                events = f[(f["timestamp"] > active["entry_time_ms"]) &
                           (f["timestamp"] <= close_ts) &
                           (f["timestamp"] > active["last_funding_ts"])]
                if len(events):
                    active["funding_sum"] += _funding_cashflow_sum(events, close_times, close_perp, active["perp_entry_raw"], mark_times, mark_closes)
                    active["negative_streak"] = 0
                    for rate in events["funding_rate"].to_numpy(float):
                        active["negative_streak"] = active["negative_streak"] + 1 if rate <= 0 else 0
                    active["last_funding_ts"] = int(events["timestamp"].max())
                basis_widen = basis[i] - active["entry_basis_pct"] if np.isfinite(basis[i]) else np.nan
                age = i - active["entry_i"] + 1
                reason = None
                if np.isfinite(basis_widen) and basis_widen >= 0.75:
                    reason = "BASIS_WIDEN_STOP_CLOSE"
                elif active["negative_streak"] >= 2:
                    reason = "TWO_NEGATIVE_FUNDING_SETTLEMENTS"
                elif age >= 42:
                    reason = "MAX_HOLD_7D"
                if reason:
                    next_i = i + 1
                    if next_i < len(df) and spot_valid[next_i] and np.isfinite(open_perp[next_i]) and open_perp[next_i] > 0:
                        next_open_ts = int(start_times[next_i])
                        later_events = f[(f["timestamp"] > active["entry_time_ms"]) &
                                         (f["timestamp"] <= next_open_ts) &
                                         (f["timestamp"] > active["last_funding_ts"])]
                        if len(later_events):
                            active["funding_sum"] += _funding_cashflow_sum(later_events, close_times, close_perp, active["perp_entry_raw"], mark_times, mark_closes)
                            active["last_funding_ts"] = int(later_events["timestamp"].max())
                        exit_reason = reason + ("_NEXT_OPEN" if next_open_ts == close_ts else "_NEXT_OBSERVED_OPEN")
                        trades.append(_carry_trade_record(
                            symbol, active, float(spot_open[next_i]), float(open_perp[next_i]), next_open_ts,
                            exit_reason, next_i - active["entry_i"], active["funding_sum"], cfg))
                        active = None
                    else:
                        active["pending_exit_reason"] = reason
                else:
                    active["last_sync_spot_close"] = float(spot_close[i])
                    active["last_sync_perp_close"] = float(close_perp[i])
                    active["last_sync_close_ts"] = close_ts

        # Signal is evaluated at this candle close and executed at the next candle open.
        if active is None and not was_active_at_bar_open and i in signals and i + 1 < len(df):
            j = i + 1
            if not spot_valid[j] or not np.isfinite(open_perp[j]) or open_perp[j] <= 0:
                continue
            spot_raw = float(spot_open[j])
            perp_raw = float(open_perp[j])
            spot_fill = spot_raw * (1 + cfg.slippage)
            perp_fill = perp_raw * (1 - cfg.slippage)
            effective_basis = (perp_fill / spot_fill - 1.0) * 100.0
            # Re-check the entry spread after next-open gap and adverse fill assumptions.
            if not (-0.5 <= effective_basis <= 1.0):
                continue
            entry_ts = int(start_times[j])
            active = {
                "signal_time": pd.Timestamp(close_ts, unit="ms", tz="UTC").isoformat(),
                "entry_time": pd.Timestamp(entry_ts, unit="ms", tz="UTC").isoformat(),
                "entry_time_ms": entry_ts, "entry_i": j,
                "spot_entry_raw": spot_raw, "perp_entry_raw": perp_raw,
                "spot_entry_fill": spot_fill, "perp_entry_fill": perp_fill,
                "entry_basis_pct": effective_basis,
                "funding_sum": 0.0, "last_funding_ts": entry_ts,
                "negative_streak": 0, "spot_gap_pending": False,
                "last_sync_spot_close": float(spot_close[j]) if spot_valid[j] else np.nan,
                "last_sync_perp_close": float(close_perp[j]),
                "last_sync_close_ts": int(close_times[j]) if spot_valid[j] else entry_ts,
            }

    if active is not None:
        # If data was synchronized through the last bar, mark to that final close.
        # If spot data went stale at the end, use the last synchronized pair and label it.
        if active.get("spot_gap_pending"):
            spot_mark = active.get("last_sync_spot_close", np.nan)
            perp_mark = active.get("last_sync_perp_close", np.nan)
            mark_ts = int(active.get("last_sync_close_ts", active["entry_time_ms"]))
            reason = "OPEN_AT_END_EXIT_PENDING_LAST_SYNCED_MARK" if active.get("pending_exit_reason") else "OPEN_AT_END_LAST_SYNCED_MARK"
        else:
            spot_mark = float(spot_close[-1])
            perp_mark = float(close_perp[-1])
            mark_ts = int(close_times[-1])
            reason = "OPEN_AT_END_EXIT_PENDING" if active.get("pending_exit_reason") else "OPEN_AT_END"
        if np.isfinite(spot_mark) and np.isfinite(perp_mark):
            events = f[(f["timestamp"] > active["entry_time_ms"]) &
                       (f["timestamp"] <= mark_ts) &
                       (f["timestamp"] > active["last_funding_ts"])]
            if len(events):
                active["funding_sum"] += _funding_cashflow_sum(events, close_times, close_perp, active["perp_entry_raw"], mark_times, mark_closes)
            trades.append(_carry_trade_record(
                symbol, active, float(spot_mark), float(perp_mark), mark_ts,
                reason, len(df) - active["entry_i"], active["funding_sum"], cfg))
    return trades


def block_bootstrap_ci(values: np.ndarray, seed: int = 41, reps: int = 2000, block: int = 5) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 10:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    blocks_needed = math.ceil(n / block)
    starts = np.arange(max(1, n - block + 1))
    for j in range(reps):
        sample = []
        for _ in range(blocks_needed):
            start = int(rng.choice(starts))
            sample.extend(values[start:start + block])
        means[j] = np.mean(sample[:n])
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    curve = np.concatenate([[0.0], np.cumsum(np.asarray(values, dtype=float))])
    return float(np.max(np.maximum.accumulate(curve) - curve))


def strategy_metrics(trades: pd.DataFrame, strategy: str) -> dict[str, Any]:
    all_rows = trades[trades["strategy"] == strategy].copy() if len(trades) else pd.DataFrame()
    if all_rows.empty:
        return {"strategy": strategy, "trades": 0, "records_including_open": 0, "open_at_end": 0, "status": "NO_TRADES"}
    all_rows["exit_dt"] = pd.to_datetime(all_rows["exit_time"], utc=True, errors="coerce")
    all_rows = all_rows.sort_values(["exit_dt", "symbol"]).reset_index(drop=True)
    is_open_mark = all_rows["exit_reason"].astype(str).str.startswith("OPEN_AT_END")
    open_rows = all_rows[is_open_mark]
    t = all_rows[~is_open_mark].copy()
    open_mtm_sum = float(pd.to_numeric(open_rows["net_return_pct"], errors="coerce").sum()) if len(open_rows) else 0.0
    if t.empty:
        return {
            "strategy": strategy, "trades": 0, "records_including_open": int(len(all_rows)),
            "open_at_end": int(len(open_rows)), "open_mtm_return_sum_pct_noncompounded": open_mtm_sum,
            "status": "ONLY_OPEN_MARKS",
        }
    ret = pd.to_numeric(t["net_return_pct"], errors="coerce").dropna().to_numpy(float)
    r = pd.to_numeric(t.get("r_multiple", pd.Series(np.nan, index=t.index)), errors="coerce").to_numpy(float)
    valid_r = r[np.isfinite(r)]
    wins = ret > 0
    gross_win = float(ret[ret > 0].sum())
    gross_loss = float(-ret[ret < 0].sum())
    daily = t.assign(day=t["exit_dt"].dt.floor("D")).groupby("day")["net_return_pct"].sum().astype(float)
    daily_std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    # A diagnostic based on realized trade sums, NOT a portfolio/account Sharpe.
    sharpe_proxy = float(daily.mean() / daily_std * math.sqrt(365)) if daily_std > 0 else np.nan
    lo, hi = block_bootstrap_ci(valid_r) if len(valid_r) >= 10 else (float("nan"), float("nan"))
    return {
        "strategy": strategy, "trades": int(len(t)), "records_including_open": int(len(all_rows)),
        "wins": int(wins.sum()), "win_rate_pct": float(wins.mean() * 100),
        "avg_net_return_pct": float(ret.mean()), "median_net_return_pct": float(np.median(ret)),
        "sum_trade_return_pct_noncompounded": float(ret.sum()),
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else float("inf"),
        "avg_r": float(np.mean(valid_r)) if len(valid_r) else np.nan,
        "median_r": float(np.median(valid_r)) if len(valid_r) else np.nan,
        "total_r": float(np.sum(valid_r)) if len(valid_r) else np.nan,
        "max_drawdown_r": max_drawdown(valid_r) if len(valid_r) else np.nan,
        "max_drawdown_trade_sum_pct_noncompounded": max_drawdown(ret),
        "ci95_avg_r_low": lo, "ci95_avg_r_high": hi,
        "daily_trade_sum_sharpe_proxy_not_portfolio": sharpe_proxy,
        "avg_holding_hours": float(pd.to_numeric(t["bars_held"], errors="coerce").mean() * 4),
        "max_concurrent_positions": max_concurrent(all_rows),
        "open_at_end": int(len(open_rows)), "open_mtm_return_sum_pct_noncompounded": open_mtm_sum,
        "cost_pct_per_round_trip": float(pd.to_numeric(t["cost_pct"], errors="coerce").mean()),
    }


def max_concurrent(trades: pd.DataFrame) -> int:
    events: list[tuple[pd.Timestamp, int]] = []
    for _, row in trades.iterrows():
        a = pd.to_datetime(row["entry_time"], utc=True, errors="coerce")
        b = pd.to_datetime(row["exit_time"], utc=True, errors="coerce")
        if pd.isna(a) or pd.isna(b):
            continue
        events.append((a, 1)); events.append((b, -1))
    events.sort(key=lambda x: (x[0], x[1]))  # exits before entries at identical timestamps
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    return peak


def coverage_row(symbol: str, price: pd.DataFrame, oi: pd.DataFrame | None, funding: pd.DataFrame | None,
                 spot: pd.DataFrame | None, mark: pd.DataFrame | None,
                 test_start: int, test_end: int, cfg: Config) -> dict[str, Any]:
    in_test = price[(price["time"] + BAR_MS > test_start) & (price["time"] + BAR_MS <= test_end)]
    expected = max(1, int((test_end - test_start) / BAR_MS))
    first = int(price["time"].min()) if len(price) else test_end
    active_expected = max(1, int((test_end - max(test_start, first)) / BAR_MS))
    diffs = np.diff(price["time"].to_numpy(dtype="int64")) if len(price) > 1 else np.array([])
    gaps = diffs[diffs > BAR_MS]
    oi_test = oi[(oi["timestamp"] >= test_start) & (oi["timestamp"] <= test_end)] if oi is not None else pd.DataFrame()
    f_all = funding if funding is not None else pd.DataFrame(columns=["timestamp", "funding_rate"])
    f_test = f_all[(f_all["timestamp"] >= test_start) & (f_all["timestamp"] <= test_end)]
    s_test = spot[(spot["time"] + BAR_MS > test_start) & (spot["time"] + BAR_MS <= test_end)] if spot is not None else pd.DataFrame()
    mark_test = mark[(mark["time"] + BAR_MS > test_start) & (mark["time"] + BAR_MS <= test_end)] if mark is not None else pd.DataFrame()
    oi_cov = min(1.0, len(oi_test) / expected) if len(oi_test) else 0.0
    if len(f_all) > 1:
        f_interval_h = float(f_all["timestamp"].diff().dropna().median() / 3_600_000)
    else:
        f_interval_h = 8.0
    f_expected = max(1.0, (test_end - test_start) / 3_600_000 / max(f_interval_h, 1.0))
    f_cov = min(1.0, len(f_test) / f_expected) if len(f_test) else 0.0
    spot_cov = min(1.0, len(s_test) / expected) if len(s_test) else 0.0
    mark_cov = min(1.0, len(mark_test) / expected) if len(mark_test) else 0.0
    warmup_bars = int((price["time"] + BAR_MS <= test_start).sum())
    price_coverage_since_listing = len(in_test) / active_expected
    price_coverage_full_test = len(in_test) / expected
    funding_warmup = f_all[f_all["timestamp"] < test_start]
    funding_warmup_events = int(len(funding_warmup))
    funding_warmup_span_days = (float((funding_warmup["timestamp"].max() - funding_warmup["timestamp"].min()) / DAY_MS)
                                if funding_warmup_events >= 2 else 0.0)
    return {
        "symbol": symbol, "linear_bars_test": int(len(in_test)), "expected_bars_since_first_listing": active_expected,
        "linear_coverage_since_first_pct": round(price_coverage_since_listing * 100, 3),
        "linear_coverage_full_test_period_pct": round(price_coverage_full_test * 100, 3),
        "missing_4h_bars_detected": int(np.maximum(0, np.round(gaps / BAR_MS).astype(int) - 1).sum()) if len(gaps) else 0,
        "max_gap_hours": round(float(gaps.max() / 3_600_000), 2) if len(gaps) else 0.0,
        "first_price_time": pd.Timestamp(first, unit="ms", tz="UTC").isoformat(),
        "warmup_bars_before_test": warmup_bars,
        "oi_bars_test": int(len(oi_test)), "oi_coverage_pct": round(oi_cov * 100, 3),
        "historical_oi_source_available": bool(oi is not None),
        "funding_events_test": int(len(f_test)), "funding_coverage_pct": round(f_cov * 100, 3),
        "funding_interval_median_hours": round(f_interval_h, 2),
        "funding_warmup_events": funding_warmup_events,
        "funding_warmup_span_days": round(funding_warmup_span_days, 2),
        "spot_bars_test": int(len(s_test)), "spot_coverage_pct": round(spot_cov * 100, 3),
        "mark_bars_test": int(len(mark_test)), "mark_coverage_pct": round(mark_cov * 100, 3),
        "a_d_price_eligible": bool(price_coverage_full_test >= cfg.min_coverage and warmup_bars >= 200 * 6),
        "b_oi_eligible": bool(price_coverage_full_test >= cfg.min_coverage and oi is not None and
                              oi_cov >= cfg.min_oi_coverage and f_cov >= 0.80 and
                              funding_warmup_events >= 200 and funding_warmup_span_days >= 85.0),
        "c_carry_eligible": bool(price_coverage_full_test >= cfg.min_coverage and spot is not None and
                                 spot_cov >= cfg.min_coverage and mark is not None and
                                 mark_cov >= cfg.min_coverage and funding is not None and
                                 f_cov >= 0.90 and len(f_test) >= cfg.min_funding_events),
        "e_price_eligible": bool(price_coverage_full_test >= cfg.min_coverage),
    }


def load_symbols(path: Path | None, inline: str | None) -> list[str]:
    if inline:
        items = [x.strip().upper() for x in inline.split(",") if x.strip()]
    elif path and path.exists():
        items = [line.strip().upper() for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
    else:
        items = DEFAULT_SYMBOLS[:]
    # Accept both original bot form (BTC_USDT) and API/internal form (BTCUSDT).
    out = list(dict.fromkeys(mexc_contract_symbol(x).replace("_", "") for x in items))
    if not out:
        raise SystemExit("No symbols configured.")
    return out


def run_research(args: argparse.Namespace) -> int:
    portfolio_initial_equity = float(getattr(args, "portfolio_initial_equity", 10_000.0))
    portfolio_risk_per_trade = float(getattr(args, "portfolio_risk_per_trade", 0.005))
    portfolio_max_positions = int(getattr(args, "portfolio_max_positions", 4))
    portfolio_max_gross_exposure = float(getattr(args, "portfolio_max_gross_exposure", 1.0))
    portfolio_max_total_risk = float(getattr(args, "portfolio_max_total_risk", 0.02))
    cfg = Config(days=args.days, warmup_days=args.warmup_days, fee_rate=args.fee_rate,
                 slippage=args.slippage, min_coverage=args.min_coverage,
                 min_oi_coverage=args.min_oi_coverage, min_funding_events=args.min_funding_events,
                 min_cross_section=args.min_cross_section, request_delay=args.request_delay,
                 retries=args.retries, timeout=args.timeout,
                 cache_dir=Path(args.cache_dir), out_dir=Path(args.out_dir))
    now_ms = int(time.time() * 1000)
    end_ms = (now_ms // BAR_MS) * BAR_MS
    test_end = end_ms
    test_start = test_end - cfg.days * DAY_MS
    fetch_start = test_start - cfg.warmup_days * DAY_MS
    fetch_start = (fetch_start // BAR_MS) * BAR_MS
    symbols = load_symbols(Path(args.symbols_file) if args.symbols_file else None, args.symbols)
    if args.max_symbols and args.max_symbols > 0:
        symbols = symbols[:args.max_symbols]
    client = MexcPublicClient(cfg)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] source=MEXC Futures + Spot; futures_endpoint={FUTURES_BASE_URL}; spot_endpoint={SPOT_BASE_URL}; symbols={len(symbols)}; test={pd.Timestamp(test_start, unit='ms', tz='UTC')}..{pd.Timestamp(test_end, unit='ms', tz='UTC')}; fetch_start={pd.Timestamp(fetch_start, unit='ms', tz='UTC')}", flush=True)

    prices: dict[str, pd.DataFrame] = {}
    spots: dict[str, pd.DataFrame | None] = {}
    marks: dict[str, pd.DataFrame | None] = {}
    ois: dict[str, pd.DataFrame | None] = {}
    fundings: dict[str, pd.DataFrame | None] = {}
    coverage: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for num, symbol in enumerate(symbols, 1):
        print(f"[DATA {num}/{len(symbols)}] {symbol}", flush=True)
        try:
            prices[symbol] = client.get_klines("linear", symbol, fetch_start, test_end)
        except Exception as exc:
            if "MEXC_ACCESS_BLOCKED" in str(exc):
                raise SystemExit(str(exc))
            errors.append({"symbol": symbol, "dataset": "futures_klines", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[SKIP] {symbol} Futures candles: {exc}", flush=True)
            continue
        try:
            ois[symbol] = client.get_open_interest(symbol, fetch_start, test_end)
        except Exception as exc:
            ois[symbol] = None
            errors.append({"symbol": symbol, "dataset": "open_interest", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[WARN] {symbol} OI unavailable: {exc}", flush=True)
        try:
            fundings[symbol] = client.get_funding(symbol, fetch_start, test_end)
        except Exception as exc:
            fundings[symbol] = None
            errors.append({"symbol": symbol, "dataset": "funding", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[WARN] {symbol} funding unavailable: {exc}", flush=True)
        try:
            spots[symbol] = client.get_klines("spot", symbol, fetch_start, test_end)
        except Exception as exc:
            spots[symbol] = None
            errors.append({"symbol": symbol, "dataset": "spot_klines", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[WARN] {symbol} spot unavailable: {exc}", flush=True)
        try:
            marks[symbol] = client.get_mark_klines(symbol, fetch_start, test_end)
        except Exception as exc:
            marks[symbol] = None
            errors.append({"symbol": symbol, "dataset": "fair_price_klines", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[WARN] {symbol} Fair Price unavailable: {exc}", flush=True)
        coverage.append(coverage_row(symbol, prices[symbol], ois[symbol], fundings[symbol], spots[symbol], marks[symbol],
                                     test_start, test_end, cfg))

    if not prices:
        raise SystemExit("No MEXC Futures price data downloaded. Check MEXC API/WAF access from this runner; see MEXC_ACCESS_BLOCKED diagnostics. No strategy result can be calculated without price data.")

    frames: dict[str, pd.DataFrame] = {}
    eligible = {x["symbol"]: x for x in coverage}
    for symbol, price in prices.items():
        frames[symbol] = build_features(price, ois.get(symbol), fundings.get(symbol), spots.get(symbol))
        in_test = frames[symbol][frames[symbol]["close_time"] >= test_start]
        if len(in_test) == 0 or not np.isfinite(in_test.iloc[0]["daily_ema200"]):
            eligible[symbol]["a_d_price_eligible"] = False

    signals_by_strategy: dict[str, list[dict[str, Any]]] = {name: [] for name in ALL_RESEARCH_STRATEGIES}
    trades_by_strategy: dict[str, list[dict[str, Any]]] = {name: [] for name in ALL_RESEARCH_STRATEGIES}
    all_signals: list[dict[str, Any]] = []

    # A: Trend breakout. B: OI/funding squeeze. E: range mean reversion.
    for symbol, frame in frames.items():
        cov = eligible.get(symbol, {})
        if cov.get("a_d_price_eligible"):
            signals_by_strategy[STRATEGIES[0]].extend(trend_breakout_signals(symbol, frame, test_start, test_end))
        if cov.get("b_oi_eligible") and fundings.get(symbol) is not None:
            signals_by_strategy[STRATEGIES[1]].extend(squeeze_signals(symbol, frame, test_start, test_end))
        if cov.get("e_price_eligible"):
            signals_by_strategy[STRATEGIES[4]].extend(mean_reversion_signals(symbol, frame, test_start, test_end))

    # D: cross-sectional relative strength requires a sufficiently broad same-time universe.
    eligible_rs = {s: f for s, f in frames.items() if eligible.get(s, {}).get("a_d_price_eligible")}
    d_rank_maps: dict[str, dict[int, float]] = {}
    if len(eligible_rs) >= cfg.min_cross_section:
        signals_by_strategy[STRATEGIES[3]] = relative_strength_signals(
            eligible_rs, test_start, test_end, cfg.min_cross_section)
        signals_by_strategy[D_DAILY_STRATEGY] = daily_rebalance_relative_strength_signals(
            signals_by_strategy[STRATEGIES[3]], eligible_rs)
        # Compute the full cross-section only once; both D cadences share the same exit ranks.
        rank_frame = _relative_strength_ranks(eligible_rs)
        d_rank_maps = {
            symbol: {int(ts): float(value) for ts, value in rank_frame[symbol].dropna().items()}
            for symbol in rank_frame.columns
        }

    # C: cash-and-carry only when both spot and futures price histories and funding exist.
    for symbol, frame in frames.items():
        if eligible.get(symbol, {}).get("c_carry_eligible") and fundings.get(symbol) is not None:
            carry_signal_log: list[dict[str, Any]] = []
            carry_trades = simulate_carry(symbol, frame, fundings[symbol], cfg, marks.get(symbol),
                                          carry_signal_log, test_start=test_start, test_end=test_end)
            trades_by_strategy[STRATEGIES[2]].extend(carry_trades)
            all_signals.extend(carry_signal_log)

    # Replay independent directional engines; one active trade per strategy/symbol.
    for strategy in [STRATEGIES[0], STRATEGIES[1], STRATEGIES[3], STRATEGIES[4], D_DAILY_STRATEGY]:
        bucket: dict[str, list[dict[str, Any]]] = {}
        for sig in signals_by_strategy[strategy]:
            bucket.setdefault(sig["symbol"], []).append(sig)
            all_signals.append(sig)
        for symbol, sigs in bucket.items():
            sigs.sort(key=lambda x: x["entry_i"])
            frame = frames[symbol]
            # D exits when the cross-sectional rank falls out of the selected tail.
            # Keep the rank lookup outside each signal row to avoid huge/duplicated CSV cells.
            score_map = d_rank_maps.get(symbol) if strategy in {STRATEGIES[3], D_DAILY_STRATEGY} else None
            trades_by_strategy[strategy].extend(simulate_directional(symbol, frame, sigs, cfg, score_map))

    trades = [r for s in ALL_RESEARCH_STRATEGIES for r in trades_by_strategy[s]]
    signals_df = pd.DataFrame(all_signals)
    trades_df = pd.DataFrame(trades)
    coverage_df = pd.DataFrame(coverage)
    if len(signals_df):
        trade_signal_keys = {
            (str(row.get("symbol")), str(row.get("strategy")), str(row.get("signal_time")))
            for row in trades if row.get("signal_time") is not None
        }
        resolved = []
        for row in signals_df.to_dict(orient="records"):
            status = row.get("candidate_status")
            if status in (None, "", "PENDING_REPLAY", "nan"):
                key = (str(row.get("symbol")), str(row.get("strategy")), str(row.get("signal_time")))
                if key in trade_signal_keys:
                    status = "ENTERED"
                elif row.get("entry_time") is None or pd.isna(row.get("entry_time")):
                    status = "BLOCKED_NO_EXECUTABLE_NEXT_BAR"
                else:
                    status = "NOT_ENTERED_OR_BLOCKED_BY_CARRY_REPLAY"
            resolved.append(str(status))
        signals_df["candidate_status"] = resolved
    summaries = [strategy_metrics(trades_df, s) for s in ALL_RESEARCH_STRATEGIES]
    signal_counts = signals_df.groupby("strategy").size().to_dict() if len(signals_df) else {}
    entered_counts = (signals_df[signals_df.get("candidate_status", pd.Series(dtype=str)) == "ENTERED"]
                      .groupby("strategy").size().to_dict()) if len(signals_df) else {}
    any_ad = any(bool(x.get("a_d_price_eligible")) for x in coverage)
    any_c = any(bool(x.get("c_carry_eligible")) for x in coverage)
    any_e = any(bool(x.get("e_price_eligible")) for x in coverage)
    d_testable = len(eligible_rs) >= cfg.min_cross_section
    research_status = {
        STRATEGIES[0]: ("TESTED" if any_ad else "NOT_TESTED_INSUFFICIENT_PRICE_HISTORY"),
        STRATEGIES[1]: "NOT_TESTED_MISSING_HISTORICAL_OI",
        STRATEGIES[2]: ("TESTED" if any_c else "NOT_TESTED_INSUFFICIENT_SPOT_FUNDING_OR_FAIR_PRICE"),
        STRATEGIES[3]: ("TESTED" if d_testable else "NOT_TESTED_INSUFFICIENT_CROSS_SECTION"),
        STRATEGIES[4]: ("TESTED" if any_e else "NOT_TESTED_INSUFFICIENT_PRICE_HISTORY"),
        D_DAILY_STRATEGY: ("TESTED" if d_testable else "NOT_TESTED_INSUFFICIENT_CROSS_SECTION"),
    }
    for row in summaries:
        strategy = row["strategy"]
        generated = int(signal_counts.get(strategy, 0))
        entered = int(entered_counts.get(strategy, 0))
        row["research_status"] = research_status[strategy]
        row["status_reason"] = {
            STRATEGIES[0]: "قیمت/گرم‌سازی کافی" if research_status[strategy] == "TESTED" else "کندل قیمت یا warm-up کافی نیست",
            STRATEGIES[1]: "MEXC داده تاریخی OI عمومی ندارد؛ هیچ بک‌تستی انجام نشده است",
            STRATEGIES[2]: "Spot، Funding و Fair Price پوشش کافی دارند" if research_status[strategy] == "TESTED" else "پوشش همزمان Spot/Funding/Fair Price برای این بسته کافی نیست",
            STRATEGIES[3]: f"حداقل {cfg.min_cross_section} نماد همزمان واجد شرایط" if research_status[strategy] == "TESTED" else f"کمتر از {cfg.min_cross_section} نماد همزمان واجد شرایط",
            STRATEGIES[4]: "قیمت کافی" if research_status[strategy] == "TESTED" else "کندل قیمت کافی نیست",
            D_DAILY_STRATEGY: "همان رتبه و آستانه D پایه؛ فقط یک ارزیابی در پایان هر روز UTC" if research_status[strategy] == "TESTED" else f"کمتر از {cfg.min_cross_section} نماد همزمان واجد شرایط",
        }[strategy]
        row["signals_generated"] = generated if research_status[strategy] == "TESTED" else np.nan
        row["signals_entered"] = entered if research_status[strategy] == "TESTED" else np.nan
        row["signal_conversion_pct"] = (entered / generated * 100.0) if generated and research_status[strategy] == "TESTED" else np.nan
    summary_df = pd.DataFrame(summaries)

    # Always emit the full report set, even when a strategy produces zero trades.
    if trades_df.empty:
        trades_df = pd.DataFrame(columns=[
            "symbol", "strategy", "direction", "signal_time", "entry_time", "exit_time",
            "entry_price", "exit_price", "gross_return_pct", "net_return_pct", "cost_pct",
            "exit_reason", "bars_held", "r_multiple",
        ])
    if signals_df.empty:
        signals_df = pd.DataFrame(columns=[
            "symbol", "strategy", "direction", "signal_i", "entry_i", "signal_time", "entry_time",
            "signal_close", "stop_price", "target_price", "reason",
        ])
    if coverage_df.empty:
        coverage_df = pd.DataFrame(columns=[
            "symbol", "linear_bars_test", "linear_coverage_since_first_pct", "linear_coverage_full_test_period_pct", "oi_bars_test",
            "funding_events_test", "spot_bars_test", "mark_bars_test", "a_d_price_eligible", "b_oi_eligible",
            "c_carry_eligible", "e_price_eligible",
        ])
    trades_df.to_csv(cfg.out_dir / "trades.csv", index=False)
    if len(trades_df):
        open_mask = trades_df["exit_reason"].astype(str).str.startswith("OPEN_AT_END")
        closed_trades_df = trades_df[~open_mask].copy()
        trades_df[open_mask].to_csv(cfg.out_dir / "open_positions_at_end.csv", index=False)
    else:
        closed_trades_df = trades_df.copy()
        pd.DataFrame(columns=trades_df.columns).to_csv(cfg.out_dir / "open_positions_at_end.csv", index=False)
    signals_df.to_csv(cfg.out_dir / "signals.csv", index=False)
    if len(signals_df):
        signal_summary = signals_df.copy()
        signal_summary["signal_month"] = pd.to_datetime(signal_summary["signal_time"], utc=True).dt.strftime("%Y-%m")
        signal_summary.groupby(["strategy", "signal_month", "candidate_status"], dropna=False).size().rename("signals").reset_index().to_csv(
            cfg.out_dir / "signal_summary.csv", index=False)
    else:
        pd.DataFrame(columns=["strategy", "signal_month", "candidate_status", "signals"]).to_csv(
            cfg.out_dir / "signal_summary.csv", index=False)
    coverage_df.to_csv(cfg.out_dir / "data_coverage.csv", index=False)
    summary_df.to_csv(cfg.out_dir / "strategy_summary.csv", index=False)
    pd.DataFrame(errors, columns=["symbol", "dataset", "error"]).to_csv(cfg.out_dir / "data_errors.csv", index=False)

    # Second-stage D audit: outlier concentration, time split, weekly block bootstrap,
    # explicit UTC-daily cadence variant, and a risk-sized capacity-constrained portfolio.
    d_outputs = build_d_validation_outputs(
        trades_df=trades_df, signals_df=signals_df, test_start_ms=test_start, test_end_ms=test_end,
        initial_equity=portfolio_initial_equity,
        risk_per_trade=portfolio_risk_per_trade,
        max_positions=portfolio_max_positions,
        max_gross_exposure=portfolio_max_gross_exposure,
        max_total_risk=portfolio_max_total_risk,
        all_frames=frames, rank_maps=d_rank_maps, cfg=cfg,
    )
    for filename, frame in d_outputs.items():
        frame.to_csv(cfg.out_dir / filename, index=False)

    # Cost stress test multiplies the observed total friction (fee + adverse slippage).
    sens_rows = []
    for strategy in ALL_RESEARCH_STRATEGIES:
        part = closed_trades_df[closed_trades_df["strategy"] == strategy]
        for multiplier in (0.5, 1.0, 1.5, 2.0):
            if part.empty:
                sens_rows.append({"strategy": strategy, "cost_multiplier": multiplier, "trades": 0,
                                  "avg_net_return_pct": np.nan, "sum_net_return_pct": 0.0,
                                  "profit_factor": np.nan, "win_rate_pct": np.nan})
                continue
            gross = pd.to_numeric(part["gross_return_pct"], errors="coerce")
            base_cost = pd.to_numeric(part["cost_pct"], errors="coerce")
            net = gross - base_cost * multiplier
            positive = net[net > 0].sum()
            negative = -net[net < 0].sum()
            sens_rows.append({"strategy": strategy, "cost_multiplier": multiplier, "trades": int(len(part)),
                              "avg_net_return_pct": float(net.mean()), "sum_net_return_pct": float(net.sum()),
                              "profit_factor": float(positive / negative) if negative > 0 else float("inf"),
                              "win_rate_pct": float((net > 0).mean() * 100)})
    cost_sensitivity_df = pd.DataFrame(sens_rows)
    if len(cost_sensitivity_df):
        cost_sensitivity_df["research_status"] = cost_sensitivity_df["strategy"].map(research_status)
    cost_sensitivity_df.to_csv(cfg.out_dir / "cost_sensitivity.csv", index=False)

    if len(closed_trades_df):
        closed_trades_df.groupby(["strategy", "exit_reason"], dropna=False).agg(
            trades=("symbol", "size"), avg_net_return_pct=("net_return_pct", "mean"),
            sum_net_return_pct=("net_return_pct", "sum")
        ).reset_index().to_csv(cfg.out_dir / "exit_reason_summary.csv", index=False)
        monthly = closed_trades_df.copy()
        monthly["entry_month"] = pd.to_datetime(monthly["entry_time"], utc=True).dt.strftime("%Y-%m")
        if "r_multiple" not in monthly:
            monthly["r_multiple"] = np.nan
        monthly.groupby(["strategy", "entry_month"], dropna=False).agg(
            trades=("symbol", "size"), avg_net_return_pct=("net_return_pct", "mean"),
            sum_net_return_pct=("net_return_pct", "sum"), avg_r=("r_multiple", "mean")
        ).reset_index().to_csv(cfg.out_dir / "monthly_summary.csv", index=False)
        closed_trades_df.groupby(["strategy", "symbol"], dropna=False).agg(
            trades=("symbol", "size"), avg_net_return_pct=("net_return_pct", "mean"),
            sum_net_return_pct=("net_return_pct", "sum"), avg_r=("r_multiple", "mean")
        ).reset_index().to_csv(cfg.out_dir / "symbol_summary.csv", index=False)
        closed_trades_df.groupby(["strategy", "direction"], dropna=False).agg(
            trades=("symbol", "size"), avg_net_return_pct=("net_return_pct", "mean"),
            sum_net_return_pct=("net_return_pct", "sum"), avg_r=("r_multiple", "mean")
        ).reset_index().to_csv(cfg.out_dir / "direction_summary.csv", index=False)
    else:
        pd.DataFrame(columns=["strategy", "exit_reason", "trades", "avg_net_return_pct", "sum_net_return_pct"]).to_csv(cfg.out_dir / "exit_reason_summary.csv", index=False)
        pd.DataFrame(columns=["strategy", "entry_month", "trades", "avg_net_return_pct", "sum_net_return_pct", "avg_r"]).to_csv(cfg.out_dir / "monthly_summary.csv", index=False)
        pd.DataFrame(columns=["strategy", "symbol", "trades", "avg_net_return_pct", "sum_net_return_pct", "avg_r"]).to_csv(cfg.out_dir / "symbol_summary.csv", index=False)
        pd.DataFrame(columns=["strategy", "direction", "trades", "avg_net_return_pct", "sum_net_return_pct", "avg_r"]).to_csv(cfg.out_dir / "direction_summary.csv", index=False)

    run_meta = {
        "version": VERSION, "data_source": "MEXC Futures public API + MEXC Spot public API",
        "futures_base_url": FUTURES_BASE_URL, "spot_base_url": SPOT_BASE_URL,
        "historical_open_interest_available": False,
        "historical_open_interest_limitation": "MEXC public Futures API exposes current ticker holdVol but no documented historical OI time series; Strategy B is NOT TESTED.",
        "strategy_research_status": research_status,
        "market_data_scope": {
            "futures_symbols": symbols,
            "internal_symbol_format": "BASEUSDT",
            "mexc_futures_symbol_format": "BASE_USDT",
            "futures_interval": FUTURES_INTERVAL,
            "spot_interval": SPOT_INTERVAL,
            "fair_price_interval": FUTURES_INTERVAL,
            "funding_history": "page_num/page_size; settleTime milliseconds",
            "historical_oi": "not available from this adapter; no synthetic series",
        },
        "test_start_utc": pd.Timestamp(test_start, unit="ms", tz="UTC").isoformat(),
        "test_end_utc": pd.Timestamp(test_end, unit="ms", tz="UTC").isoformat(),
        "fetch_start_utc": pd.Timestamp(fetch_start, unit="ms", tz="UTC").isoformat(),
        "days": cfg.days, "warmup_days": cfg.warmup_days, "symbols_requested": symbols,
        "d_validation": {
            "baseline_strategy": STRATEGIES[3],
            "cadence_variant": D_DAILY_STRATEGY,
            "daily_decision_rule": "completed 4h candle close at 00:00 UTC only; entry at next 4h open",
            "chronological_split": "first 60 percent development / final 40 percent holdout; continuous replay plus per-symbol position reset sensitivity; no parameter fitting",
            "portfolio_candidate_replay": "each D candidate path is simulated independently, then capacity and one-position-per-symbol constraints are applied in chronological order",
            "portfolio_assumptions": {
                "initial_equity_usd": portfolio_initial_equity,
                "risk_per_trade_pct": portfolio_risk_per_trade * 100,
                "max_open_positions": portfolio_max_positions,
                "max_gross_exposure_x": portfolio_max_gross_exposure,
                "max_total_open_risk_pct": portfolio_max_total_risk * 100,
            },
        },
        "symbols_with_price_data": list(prices), "fee_rate_per_side": cfg.fee_rate,
        "slippage_per_fill": cfg.slippage,
        "directional_round_trip_fee_pct": _round_trip_fee_rate(cfg) * 100,
        "directional_round_trip_estimated_friction_pct": _round_trip_friction_rate(cfg) * 100,
        "test_timeframe": "4h", "execution": "next 4h candle open; conservative stop-first same-bar ambiguity",
        "future_leakage_controls": [
            "signals are evaluated only after a fully closed 4h candle",
            "entries are at the next 4h candle open, never at the signal close",
            "Donchian breakout levels are shifted by one candle",
            "OI values, if supplied by an external historical source, would be made available only after that 4h interval closes; MEXC adapter intentionally supplies no historical OI",
            "funding is joined backward as-of by settlement timestamp; a settlement at the entry timestamp is excluded and later settlements are accrued once",
            "relative-strength lookbacks use exact 7-day and 30-day elapsed timestamps; missing bars do not stretch the horizon; BTC is benchmark only, not a tradable candidate",
            "spot/perpetual carry entries require matched 4h spot and perpetual timestamps and re-check the filled basis at next-open execution",
            "incomplete final 4h candle is excluded",
            "historical data gaps are not forward-filled; rolling price indicators restart after a gap; open trades are flattened at next observed open after a gap",
        ],
        "limitations": [
            "Market data comes from the same MEXC Futures venue as the original bot; spot leg is MEXC Spot.",
            "Strategy B is NOT TESTED because MEXC public endpoints do not provide a documented historical OI time series. Current ticker holdVol is not backfilled or treated as history.",
            "If historical OI later becomes available from a verified archive/provider, Strategy B must be rerun with its timestamp/coverage controls; the present report cannot rank B.",
            "Squeeze design uses OI + funding + price/volume when supported; signed candle volume is only a proxy, not true trade-level CVD.",
            "No historical liquidation tape or full historical order book/spread depth is included.",
            "Cash-and-carry assumes equal spot and perp notionals; borrowing, collateral haircuts, re-hedging, margin liquidation and venue-specific fee tiers are not modelled.",
            "Cash-and-carry funding cash flow is scaled by the latest completed MEXC Fair Price 4h close/entry price; this approximates, but is not the exact tick-level fair price at each funding settlement. A recent fair-price candle is preferred; a missing fair-price candle uses a documented recent traded-price close fallback.",
            "Cash-and-carry will not open a new position when the latest known funding settlement is stale by more than max(12 hours, twice the symbol's median funding interval).",
            "Cash-and-carry basis widening is checked on synchronized 4h closing spreads; intrabar spread extremes are not reconstructed. Carry eligibility requires Fair Price coverage above the configured threshold.",
            "The symbol universe is a current fixed list and has survivorship/listing bias; symbols with insufficient history are marked in coverage and excluded from affected engines.",
            "Fees and slippage are configurable assumptions, not measured historical execution costs.",
            "The five-strategy summary keeps sequential per-symbol trade outcomes for cross-strategy comparability. The D portfolio audit re-simulates every D candidate independently, then applies one-position-per-symbol, max-position, risk and gross-exposure constraints chronologically; this avoids losing later candidates merely because an earlier candidate was rejected. It remains an OHLC-based simulation, not live fills or liquidation modeling.",
            "The final-40-percent holdout is reported both as the continuous one-position-per-symbol replay and as a reset replay with positions flattened at the split; indicators and cross-sectional ranks still use only prior history for warm-up.",
            "The reported daily Sharpe diagnostic sums realized trade returns by exit date; it is not an account-level portfolio Sharpe.",
            "Five strategy families are tested with fixed stated rules; there is no multiple-testing-corrected parameter search or proof of a statistically significant future edge.",
            "A 4h OHLC bar cannot reveal the exact intra-bar path; stop is assumed to occur before target when both are touched.",
        ],
        "strategy_definitions": {
            STRATEGIES[0]: "20-bar Donchian breakout, daily EMA200 regime, ADX>=18, volume>=1.25x; 2 ATR initial stop, 3 ATR Chandelier trail, 10-bar channel exit, 45-day max hold.",
            STRATEGIES[1]: "RESEARCH RULE DEFINED BUT NOT TESTED on MEXC: 20-bar liquidity sweep/reclaim or reject, 4h OI contraction <=1.5%, funding in crowded-side 15th/85th percentile, volume>=1.5x; 2R target, stop beyond sweep, 20-bar max hold. Historical OI is unavailable from this adapter.",
            STRATEGIES[2]: "Long spot + short perpetual when 3 latest funding rates are positive and projected 7-day funding exceeds 1.25x round-trip cost; exit on 0.75pp basis widening, two negative settlements or 7-day max hold.",
            STRATEGIES[3]: "Cross-sectional 7d/30d relative momentum vs BTC; top/bottom 20% with daily EMA200 regime; signal evaluated on every completed 4h bar; exit on rank retreat to 60th/40th percentile or 30-day max hold; 2.5 ATR stop.",
            D_DAILY_STRATEGY: "Same D score, thresholds, daily EMA200 regime, 2.5 ATR stop and rank-based exit as D_RELATIVE_STRENGTH; only generate decisions at completed UTC daily closes (one cross-sectional evaluation per day). Cadence robustness variant; no threshold tuning.",
            STRATEGIES[4]: "ADX<18, Bollinger 20/2 rejection back inside band, RSI<=40/ >=60; target 20-bar mean, stop beyond rejection candle / 1 ATR, 4-day max hold.",
        },
    }
    (cfg.out_dir / "run_meta.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (cfg.out_dir / "D_VALIDATION_REPORT_FA.md").write_text(
        build_d_audit_report(d_outputs, run_meta), encoding="utf-8"
    )
    report = build_report(summary_df, coverage_df, errors, run_meta)
    (cfg.out_dir / "REPORT_FA.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    print(f"[DONE] outputs={cfg.out_dir.resolve()}", flush=True)
    return 0


def build_rank_map(frames: dict[str, pd.DataFrame], symbol: str) -> dict[int, float]:
    if symbol == "BTCUSDT":
        return {}
    ranks = _relative_strength_ranks(frames)
    if ranks.empty or symbol not in ranks.columns:
        return {}
    return {int(ts): float(value) for ts, value in ranks[symbol].dropna().items()}


def _closed_trade_rows(trades: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if trades.empty or "strategy" not in trades:
        return pd.DataFrame()
    part = trades[trades["strategy"].astype(str) == strategy].copy()
    if part.empty:
        return part
    if "exit_reason" in part:
        part = part[~part["exit_reason"].astype(str).str.startswith("OPEN_AT_END")].copy()
    part["entry_dt"] = pd.to_datetime(part.get("entry_time"), utc=True, errors="coerce")
    part["exit_dt"] = pd.to_datetime(part.get("exit_time"), utc=True, errors="coerce")
    part["net_return_pct"] = pd.to_numeric(part.get("net_return_pct"), errors="coerce")
    part["r_multiple"] = pd.to_numeric(part.get("r_multiple"), errors="coerce")
    return part.dropna(subset=["entry_dt", "net_return_pct"]).sort_values(["entry_dt", "symbol"]).reset_index(drop=True)


def _build_independent_d_trade_paths(
    signals_df: pd.DataFrame, all_frames: dict[str, pd.DataFrame],
    rank_maps: dict[str, dict[int, float]], cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate each D signal independently to create complete portfolio candidates.

    This is intentionally separate from the per-symbol one-position baseline replay:
    a signal blocked by an earlier *rejected* portfolio candidate must remain eligible
    for a later portfolio entry. The portfolio layer then applies the real one-position-
    per-symbol and account capacity constraints in chronological order.
    """
    trade_paths: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    if signals_df.empty or not all_frames:
        return pd.DataFrame(), pd.DataFrame(columns=[
            "candidate_id", "strategy", "symbol", "direction", "signal_time", "path_status"
        ])

    wanted = signals_df[signals_df["strategy"].astype(str).isin([STRATEGIES[3], D_DAILY_STRATEGY])].copy()
    if wanted.empty:
        return pd.DataFrame(), pd.DataFrame(columns=[
            "candidate_id", "strategy", "symbol", "direction", "signal_time", "path_status"
        ])
    wanted["_sort_time"] = pd.to_datetime(wanted["signal_time"], utc=True, errors="coerce")
    wanted = wanted.sort_values(["_sort_time", "symbol", "strategy"], kind="stable")

    for _, row in wanted.iterrows():
        sig = row.drop(labels=["_sort_time"], errors="ignore").to_dict()
        symbol = str(sig.get("symbol", ""))
        strategy = str(sig.get("strategy", ""))
        signal_time = str(sig.get("signal_time", ""))
        candidate_id = f"{strategy}|{symbol}|{signal_time}"
        frame = all_frames.get(symbol)
        path_status = "BLOCKED_NO_PRICE_FRAME"
        if frame is not None and len(frame):
            sig["candidate_status"] = "PENDING_REPLAY"
            candidate_paths = simulate_directional(
                symbol, frame, [sig], cfg, rank_maps.get(symbol)
            )
            path_status = str(sig.get("candidate_status", "BLOCKED_UNKNOWN"))
            if candidate_paths:
                path = candidate_paths[0]
                path["candidate_id"] = candidate_id
                path["independent_path_status"] = path_status
                trade_paths.append(path)
        status_rows.append({
            "candidate_id": candidate_id, "strategy": strategy, "symbol": symbol,
            "direction": str(sig.get("direction", "")), "signal_time": signal_time,
            "path_status": path_status,
        })
    return pd.DataFrame(trade_paths), pd.DataFrame(status_rows)


def _build_holdout_reset_d_trades(
    signals_df: pd.DataFrame, all_frames: dict[str, pd.DataFrame],
    rank_maps: dict[str, dict[int, float]], cfg: Config, cutoff_ms: int,
) -> pd.DataFrame:
    """Replay the final holdout from flat per-symbol state using only holdout signals.

    Indicators/ranks retain their historical warm-up, but no development-period
    position is carried across the split. This provides a clean reset sensitivity
    beside the continuous full-period replay.
    """
    if signals_df.empty or not all_frames:
        return pd.DataFrame()
    wanted = signals_df[signals_df["strategy"].astype(str).isin([STRATEGIES[3], D_DAILY_STRATEGY])].copy()
    if wanted.empty:
        return pd.DataFrame()
    signal_dt = pd.to_datetime(wanted["signal_time"], utc=True, errors="coerce")
    wanted = wanted[signal_dt.astype("int64") // 1_000_000 >= int(cutoff_ms)].copy()
    if wanted.empty:
        return pd.DataFrame()

    reset_trades: list[dict[str, Any]] = []
    for (strategy, symbol), group in wanted.groupby(["strategy", "symbol"], sort=True):
        frame = all_frames.get(str(symbol))
        if frame is None or frame.empty:
            continue
        fresh_signals = []
        for sig in group.to_dict(orient="records"):
            sig["candidate_status"] = "PENDING_REPLAY"
            fresh_signals.append(sig)
        fresh_signals.sort(key=lambda x: int(x.get("entry_i", 0)))
        reset_trades.extend(simulate_directional(
            str(symbol), frame, fresh_signals, cfg, rank_maps.get(str(symbol))
        ))
    return pd.DataFrame(reset_trades)


def _basic_trade_stats(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0, "wins": 0, "win_rate_pct": np.nan,
            "avg_net_return_pct": np.nan, "median_net_return_pct": np.nan,
            "sum_net_return_pct_noncompounded": 0.0, "profit_factor": np.nan,
            "avg_r": np.nan, "sum_r": 0.0, "best_trade_pct": np.nan,
            "worst_trade_pct": np.nan,
        }
    ret = pd.to_numeric(frame["net_return_pct"], errors="coerce").dropna()
    r = pd.to_numeric(frame.get("r_multiple", pd.Series(dtype=float)), errors="coerce").dropna()
    wins = ret[ret > 0]
    losses = ret[ret < 0]
    pf = float(wins.sum() / (-losses.sum())) if len(losses) and -losses.sum() > 0 else (float("inf") if len(wins) else np.nan)
    return {
        "trades": int(len(ret)), "wins": int((ret > 0).sum()),
        "win_rate_pct": float((ret > 0).mean() * 100.0),
        "avg_net_return_pct": float(ret.mean()),
        "median_net_return_pct": float(ret.median()),
        "sum_net_return_pct_noncompounded": float(ret.sum()),
        "profit_factor": pf,
        "avg_r": float(r.mean()) if len(r) else np.nan,
        "sum_r": float(r.sum()) if len(r) else np.nan,
        "best_trade_pct": float(ret.max()), "worst_trade_pct": float(ret.min()),
    }


def _weekly_block_bootstrap_mean_r(
    frame: pd.DataFrame, test_start_ms: int, test_end_ms: int,
    seed: int = 4107, reps: int = 2000, block_weeks: int = 4,
) -> tuple[float, float, float]:
    """CI for mean *weekly sum of R*, with contiguous 4-week blocks and zero-trade weeks.

    This is deliberately not a trade-independent bootstrap. Weeks include all symbols,
    so contemporaneous cross-sectional trades remain in the same time bucket.
    """
    span = max(1, int(test_end_ms) - int(test_start_ms))
    n_weeks = max(1, int(math.ceil(span / (7 * DAY_MS))))
    weekly = np.zeros(n_weeks, dtype=float)
    if not frame.empty:
        entry_ms = pd.to_datetime(frame["entry_dt"], utc=True).astype("int64").to_numpy() // 1_000_000
        rs = pd.to_numeric(frame["r_multiple"], errors="coerce").to_numpy(float)
        idx = ((entry_ms - int(test_start_ms)) // (7 * DAY_MS)).astype(int)
        for w, value in zip(idx, rs):
            if 0 <= w < n_weeks and np.isfinite(value):
                weekly[w] += value
    observed = float(np.mean(weekly))
    if reps <= 0 or n_weeks < max(8, block_weeks * 2):
        return observed, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=float)
    block = min(max(1, block_weeks), n_weeks)
    for j in range(reps):
        sample: list[float] = []
        while len(sample) < n_weeks:
            start = int(rng.integers(0, n_weeks))
            sample.extend(weekly[(start + np.arange(block)) % n_weeks].tolist())
        means[j] = float(np.mean(sample[:n_weeks]))
    return observed, float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _portfolio_replay_d(
    trades: pd.DataFrame, strategy: str, scope: str,
    initial_equity: float, risk_per_trade: float,
    max_positions: int, max_gross_exposure: float, max_total_risk: float,
    test_end_ms: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Risk-sized portfolio replay over independently simulated D signal paths.

    The portfolio applies symbol, position-count, stop-risk and gross-notional caps
    in chronological order and compounds realized PnL. It does not claim tick-by-tick
    equity or liquidation data.
    """
    if trades.empty or "strategy" not in trades:
        part = pd.DataFrame()
    else:
        part = trades[trades["strategy"].astype(str) == strategy].copy()
    if not part.empty and "exit_reason" in part:
        part = part[part["direction"].isin(["LONG", "SHORT"])].copy()
        if scope == "LONG_ONLY":
            part = part[part["direction"] == "LONG"].copy()
        elif scope == "SHORT_ONLY":
            part = part[part["direction"] == "SHORT"].copy()
    if len(part):
        part["entry_dt"] = pd.to_datetime(part["entry_time"], utc=True, errors="coerce")
        part["exit_dt"] = pd.to_datetime(part["exit_time"], utc=True, errors="coerce")
        part["rank_pct_num"] = pd.to_numeric(part.get("rank_pct", np.nan), errors="coerce")
        part["net_return_num"] = pd.to_numeric(part.get("net_return_pct", np.nan), errors="coerce")
        part["risk_fraction_num"] = pd.to_numeric(part.get("risk_fraction", np.nan), errors="coerce")
        part["is_open_at_end"] = part["exit_reason"].astype(str).str.startswith("OPEN_AT_END")
        part["selection_strength"] = np.where(
            part["direction"].astype(str).eq("SHORT"), 1.0 - part["rank_pct_num"], part["rank_pct_num"]
        )
        part["selection_strength"] = part["selection_strength"].fillna(0.5)
        part = part.dropna(subset=["entry_dt", "exit_dt", "net_return_num", "risk_fraction_num"])
        part = part.sort_values(["entry_dt", "selection_strength", "symbol"], ascending=[True, False, True])
    equity = float(initial_equity)
    open_positions: list[dict[str, Any]] = []
    portfolio_trades: list[dict[str, Any]] = []
    equity_events: list[dict[str, Any]] = [{
        "strategy": strategy, "scope": scope, "time": None,
        "event": "START", "equity_realized_usd": equity,
        "unrealized_pnl_usd": 0.0, "equity_marked_usd": equity,
    }]
    peak_positions = 0
    max_gross_pct = 0.0
    max_open_risk_pct = 0.0
    max_drawdown_pct = 0.0
    equity_peak = equity
    same_open_reentry_blocks: set[tuple[str, int]] = set()

    def close_due(now: pd.Timestamp) -> None:
        nonlocal equity, open_positions, equity_peak, max_drawdown_pct, max_gross_pct, max_open_risk_pct
        due = [p for p in open_positions if (not p["is_open_at_end"]) and p["exit_dt"] <= now]
        if not due:
            return
        due_ids = {p["portfolio_id"] for p in due}
        for pos in sorted(due, key=lambda x: (x["exit_dt"], x["symbol"])):
            pnl = pos["notional_usd"] * pos["net_return_pct"] / 100.0
            before = equity
            equity += pnl
            pos["portfolio_status"] = "CLOSED"
            pos["pnl_usd"] = pnl
            pos["equity_before_exit_usd"] = before
            pos["equity_after_exit_usd"] = equity
            portfolio_trades.append(pos)
            # The base directional engine deliberately does not re-enter at the same
            # next-open used to execute a close-based exit or a data-gap flatten.
            if str(pos.get("exit_reason", "")).endswith("_NEXT_OPEN") or str(pos.get("exit_reason", "")) == "DATA_GAP_FLATTENED":
                same_open_reentry_blocks.add((str(pos["symbol"]), int(pos["exit_dt"].value // 1_000_000)))
            equity_peak = max(equity_peak, equity)
            dd = (equity_peak - equity) / equity_peak * 100.0 if equity_peak > 0 else np.nan
            if np.isfinite(dd):
                max_drawdown_pct = max(max_drawdown_pct, float(dd))
            equity_events.append({
                "strategy": strategy, "scope": scope,
                "time": pos["exit_dt"].isoformat(), "event": "CLOSE",
                "symbol": pos["symbol"], "direction": pos["direction"],
                "equity_realized_usd": equity, "unrealized_pnl_usd": np.nan,
                "equity_marked_usd": np.nan, "pnl_usd": pnl,
            })
        open_positions = [p for p in open_positions if p["portfolio_id"] not in due_ids]
        # Realized PnL changes equity while surviving notionals/stop-risk remain fixed.
        # Measure exposure again after exits so a drawdown cannot hide a cap breach.
        if equity > 0:
            live_notional = sum(x["notional_usd"] for x in open_positions)
            live_risk = sum(x["risk_usd"] for x in open_positions)
            max_gross_pct = max(max_gross_pct, live_notional / equity * 100.0)
            max_open_risk_pct = max(max_open_risk_pct, live_risk / equity * 100.0)

    for ordinal, (_, row) in enumerate(part.iterrows(), start=1):
        entry_dt = row["entry_dt"]
        close_due(entry_dt)  # exits at the same timestamp are freed before new entries
        base = {
            "strategy": strategy, "scope": scope, "portfolio_id": ordinal,
            "candidate_id": row.get("candidate_id"),
            "independent_path_status": row.get("independent_path_status", "PRECOMPUTED_TRADE_PATH"),
            "symbol": str(row["symbol"]), "direction": str(row["direction"]),
            "signal_time": row.get("signal_time"), "entry_time": row.get("entry_time"),
            "exit_time": row.get("exit_time"), "exit_reason": str(row.get("exit_reason", "")),
            "rank_pct": row.get("rank_pct", np.nan),
            "selection_strength": float(row["selection_strength"]),
            "net_return_pct": float(row["net_return_num"]),
            "risk_fraction": float(row["risk_fraction_num"]),
            "is_open_at_end": bool(row["is_open_at_end"]),
            "equity_at_entry_usd": equity,
        }
        reason = None
        entry_ms = int(entry_dt.value // 1_000_000)
        if (base["symbol"], entry_ms) in same_open_reentry_blocks:
            reason = "REJECTED_SAME_OPEN_REENTRY_AFTER_EXIT"
        elif any(x["symbol"] == base["symbol"] for x in open_positions):
            reason = "REJECTED_SYMBOL_ALREADY_OPEN"
        elif len(open_positions) >= max_positions:
            reason = "REJECTED_MAX_OPEN_POSITIONS"
        available_gross = max(0.0, equity * max_gross_exposure - sum(x["notional_usd"] for x in open_positions))
        available_risk = max(0.0, equity * max_total_risk - sum(x["risk_usd"] for x in open_positions))
        if reason is None and available_gross <= 0:
            reason = "REJECTED_GROSS_EXPOSURE_CAP"
        if reason is None and available_risk <= 0:
            reason = "REJECTED_TOTAL_RISK_CAP"
        if reason is None and (not np.isfinite(base["risk_fraction"]) or base["risk_fraction"] <= 0):
            reason = "REJECTED_INVALID_STOP_RISK"
        if reason is not None:
            portfolio_trades.append({**base, "portfolio_status": reason, "notional_usd": 0.0,
                                     "risk_usd": 0.0, "pnl_usd": 0.0,
                                     "equity_after_exit_usd": np.nan})
            continue
        risk_budget_usd = min(equity * risk_per_trade, available_risk)
        notional_usd = min(risk_budget_usd / base["risk_fraction"], available_gross)
        if notional_usd <= 1e-12:
            portfolio_trades.append({**base, "portfolio_status": "REJECTED_NO_AVAILABLE_CAPACITY",
                                     "notional_usd": 0.0, "risk_usd": 0.0, "pnl_usd": 0.0,
                                     "equity_after_exit_usd": np.nan})
            continue
        risk_usd = notional_usd * base["risk_fraction"]
        pos = {
            **base, "portfolio_status": "ACCEPTED",
            "notional_usd": float(notional_usd), "risk_usd": float(risk_usd),
            "notional_pct_of_equity": float(notional_usd / equity * 100.0) if equity else np.nan,
            "risk_pct_of_equity": float(risk_usd / equity * 100.0) if equity else np.nan,
            "pnl_usd": np.nan, "equity_after_exit_usd": np.nan,
            "exit_dt": row["exit_dt"],
        }
        open_positions.append(pos)
        peak_positions = max(peak_positions, len(open_positions))
        gross_pct = sum(x["notional_usd"] for x in open_positions) / equity * 100.0 if equity else 0.0
        risk_pct = sum(x["risk_usd"] for x in open_positions) / equity * 100.0 if equity else 0.0
        max_gross_pct = max(max_gross_pct, gross_pct)
        max_open_risk_pct = max(max_open_risk_pct, risk_pct)
        equity_events.append({
            "strategy": strategy, "scope": scope, "time": row.get("entry_time"),
            "event": "ENTRY", "symbol": str(row["symbol"]), "direction": str(row["direction"]),
            "equity_realized_usd": equity, "unrealized_pnl_usd": np.nan,
            "equity_marked_usd": np.nan, "pnl_usd": np.nan,
        })

    # Close any remaining historical exits after the final entry has been processed.
    close_due(pd.Timestamp(test_end_ms, unit="ms", tz="UTC"))
    open_unrealized = 0.0
    for pos in open_positions:
        estimated_pnl = pos["notional_usd"] * pos["net_return_pct"] / 100.0
        open_unrealized += estimated_pnl
        pos["portfolio_status"] = "OPEN_AT_END_MARKED"
        pos["pnl_usd"] = estimated_pnl
        pos["equity_after_exit_usd"] = np.nan
        portfolio_trades.append(pos)
    final_equity = equity + open_unrealized
    if equity > 0:
        max_gross_pct = max(max_gross_pct, sum(x["notional_usd"] for x in open_positions) / equity * 100.0)
        max_open_risk_pct = max(max_open_risk_pct, sum(x["risk_usd"] for x in open_positions) / equity * 100.0)
    equity_peak = max(equity_peak, final_equity)
    if equity_peak > 0:
        max_drawdown_pct = max(max_drawdown_pct, (equity_peak - final_equity) / equity_peak * 100.0)
    equity_events.append({
        "strategy": strategy, "scope": scope,
        "time": pd.Timestamp(test_end_ms, unit="ms", tz="UTC").isoformat(),
        "event": "END_MARK", "equity_realized_usd": equity,
        "unrealized_pnl_usd": open_unrealized, "equity_marked_usd": final_equity,
    })
    accepted = [x for x in portfolio_trades if x.get("portfolio_status") in {"CLOSED", "OPEN_AT_END_MARKED"}]
    closed = [x for x in portfolio_trades if x.get("portfolio_status") == "CLOSED"]
    rejected = [x for x in portfolio_trades if str(x.get("portfolio_status", "")).startswith("REJECTED_")]
    profits = [x["pnl_usd"] for x in closed if x.get("pnl_usd", 0) > 0]
    losses = [-x["pnl_usd"] for x in closed if x.get("pnl_usd", 0) < 0]
    summary = {
        "strategy": strategy, "scope": scope,
        "initial_equity_usd": initial_equity, "realized_equity_end_usd": equity,
        "open_unrealized_pnl_usd": open_unrealized, "final_equity_including_open_mtm_usd": final_equity,
        "final_return_pct_including_open_mtm": (final_equity / initial_equity - 1.0) * 100.0,
        "realized_return_pct": (equity / initial_equity - 1.0) * 100.0,
        "candidate_trades": int(len(part)), "accepted_trades": int(len(accepted)),
        "closed_accepted_trades": int(len(closed)), "rejected_trades": int(len(rejected)),
        "rejected_same_symbol_open": int(sum(x.get("portfolio_status") == "REJECTED_SYMBOL_ALREADY_OPEN" for x in rejected)),
        "rejected_same_open_reentry": int(sum(x.get("portfolio_status") == "REJECTED_SAME_OPEN_REENTRY_AFTER_EXIT" for x in rejected)),
        "open_positions_at_end": int(len(open_positions)),
        "win_rate_closed_pct": (sum(x["pnl_usd"] > 0 for x in closed) / len(closed) * 100.0) if closed else np.nan,
        "profit_factor_usd_closed": (sum(profits) / sum(losses)) if losses else (float("inf") if profits else np.nan),
        "max_drawdown_realized_close_equity_pct": max_drawdown_pct,
        "max_concurrent_positions": int(peak_positions),
        "max_gross_exposure_pct": max_gross_pct,
        "max_open_stop_risk_pct": max_open_risk_pct,
        "risk_per_trade_pct": risk_per_trade * 100.0,
        "max_total_open_risk_pct": max_total_risk * 100.0,
        "max_gross_exposure_x": max_gross_exposure,
    }
    return summary, portfolio_trades, equity_events


def build_d_validation_outputs(
    trades_df: pd.DataFrame, signals_df: pd.DataFrame,
    test_start_ms: int, test_end_ms: int,
    initial_equity: float = 10_000.0, risk_per_trade: float = 0.005,
    max_positions: int = 4, max_gross_exposure: float = 1.0,
    max_total_risk: float = 0.02,
    all_frames: dict[str, pd.DataFrame] | None = None,
    rank_maps: dict[str, dict[int, float]] | None = None,
    cfg: Config | None = None,
) -> dict[str, pd.DataFrame]:
    """Create the auditable second-stage outputs for both D signal cadences."""
    validation_rows: list[dict[str, Any]] = []
    outlier_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    portfolio_summaries: list[dict[str, Any]] = []
    portfolio_trade_rows: list[dict[str, Any]] = []
    portfolio_equity_rows: list[dict[str, Any]] = []
    top_trade_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    portfolio_candidate_diag_rows: list[dict[str, Any]] = []
    split_cut = int(test_start_ms + 0.60 * (test_end_ms - test_start_ms))
    split_cut_iso = pd.Timestamp(split_cut, unit="ms", tz="UTC").isoformat()
    strategy_names = [STRATEGIES[3], D_DAILY_STRATEGY]
    rank_maps = rank_maps or {}
    independent_paths = pd.DataFrame()
    independent_path_status = pd.DataFrame()
    holdout_reset_trades = pd.DataFrame()
    can_rebuild_paths = all_frames is not None and cfg is not None
    if can_rebuild_paths:
        independent_paths, independent_path_status = _build_independent_d_trade_paths(
            signals_df, all_frames or {}, rank_maps, cfg
        )
        holdout_reset_trades = _build_holdout_reset_d_trades(
            signals_df, all_frames or {}, rank_maps, cfg, split_cut
        )

    for strategy in strategy_names:
        closed = _closed_trade_rows(trades_df, strategy)
        if not closed.empty:
            closed["entry_month"] = closed["entry_dt"].dt.strftime("%Y-%m")
            for (month, direction), group in closed.groupby(["entry_month", "direction"], dropna=False):
                monthly_rows.append({
                    "strategy": strategy, "entry_month": str(month), "direction": str(direction),
                    **_basic_trade_stats(group),
                })
        for scope in ["ALL", "LONG_ONLY", "SHORT_ONLY"]:
            scoped = closed.copy()
            if scope == "LONG_ONLY":
                scoped = scoped[scoped["direction"] == "LONG"]
            elif scope == "SHORT_ONLY":
                scoped = scoped[scoped["direction"] == "SHORT"]
            for period_name, start_ms, end_ms, mask in [
                ("FULL_PERIOD", test_start_ms, test_end_ms, pd.Series(True, index=scoped.index)),
                ("DEVELOPMENT_FIRST_60PCT", test_start_ms, split_cut,
                 scoped["entry_dt"].astype("int64") // 1_000_000 < split_cut if not scoped.empty else pd.Series([], dtype=bool)),
                ("HOLDOUT_FINAL_40PCT", split_cut, test_end_ms,
                 scoped["entry_dt"].astype("int64") // 1_000_000 >= split_cut if not scoped.empty else pd.Series([], dtype=bool)),
            ]:
                sample = scoped.loc[mask].copy() if len(scoped) else scoped.copy()
                stats = _basic_trade_stats(sample)
                period_start = pd.Timestamp(start_ms, unit="ms", tz="UTC").isoformat()
                period_end = pd.Timestamp(end_ms, unit="ms", tz="UTC").isoformat()
                validation_rows.append({
                    "strategy": strategy, "direction_scope": scope, "period": period_name,
                    "period_start_utc": period_start, "period_end_utc": period_end,
                    "holdout_cutoff_utc": split_cut_iso, **stats,
                    "positive_entry_months": int((sample.groupby(sample["entry_dt"].dt.strftime("%Y-%m"))["net_return_pct"].sum() > 0).sum()) if len(sample) else 0,
                    "months_with_trades": int(sample["entry_month"].nunique()) if len(sample) else 0,
                })
            if can_rebuild_paths:
                reset_sample = _closed_trade_rows(holdout_reset_trades, strategy)
                if scope == "LONG_ONLY":
                    reset_sample = reset_sample[reset_sample["direction"] == "LONG"]
                elif scope == "SHORT_ONLY":
                    reset_sample = reset_sample[reset_sample["direction"] == "SHORT"]
                reset_sample = reset_sample.copy()
                if len(reset_sample):
                    reset_sample["entry_month"] = reset_sample["entry_dt"].dt.strftime("%Y-%m")
                reset_stats = _basic_trade_stats(reset_sample)
                validation_rows.append({
                    "strategy": strategy, "direction_scope": scope,
                    "period": "HOLDOUT_FINAL_40PCT_RESET",
                    "period_start_utc": pd.Timestamp(split_cut, unit="ms", tz="UTC").isoformat(),
                    "period_end_utc": pd.Timestamp(test_end_ms, unit="ms", tz="UTC").isoformat(),
                    "holdout_cutoff_utc": split_cut_iso, **reset_stats,
                    "positive_entry_months": int((reset_sample.groupby("entry_month")["net_return_pct"].sum() > 0).sum()) if len(reset_sample) else 0,
                    "months_with_trades": int(reset_sample["entry_month"].nunique()) if len(reset_sample) else 0,
                    "open_at_end_positions": int((
                        holdout_reset_trades[
                            (holdout_reset_trades["strategy"].astype(str) == strategy) &
                            (holdout_reset_trades["direction"] == ("LONG" if scope == "LONG_ONLY" else "SHORT"))
                        ]["exit_reason"].astype(str).str.startswith("OPEN_AT_END")).sum()
                    ) if len(holdout_reset_trades) and "exit_reason" in holdout_reset_trades else 0,
                    "reset_per_symbol_positions_at_cutoff": True,
                })
            stats = _basic_trade_stats(scoped)
            best = scoped.nlargest(3, "net_return_pct") if len(scoped) else scoped
            worst = scoped.nsmallest(3, "net_return_pct") if len(scoped) else scoped
            sum_total = stats["sum_net_return_pct_noncompounded"]
            sum_ex_best3 = float(scoped.drop(best.index)["net_return_pct"].sum()) if len(scoped) else 0.0
            ex_best3 = scoped.drop(best.index) if len(scoped) else scoped
            ex_stats = _basic_trade_stats(ex_best3)
            observed_weekly, ci_low, ci_high = _weekly_block_bootstrap_mean_r(scoped, test_start_ms, test_end_ms)
            outlier_rows.append({
                "strategy": strategy, "direction_scope": scope,
                **stats,
                "best_1_trade_pct": float(scoped["net_return_pct"].max()) if len(scoped) else np.nan,
                "best_3_trades_sum_pct": float(best["net_return_pct"].sum()) if len(best) else 0.0,
                "best_3_contribution_pct_of_simple_sum": (float(best["net_return_pct"].sum() / sum_total * 100.0) if sum_total > 0 else np.nan),
                "simple_sum_excluding_best_3_pct": sum_ex_best3,
                "avg_return_excluding_best_3_pct": ex_stats["avg_net_return_pct"],
                "profit_factor_excluding_best_3": ex_stats["profit_factor"],
                "worst_3_trades_sum_pct": float(worst["net_return_pct"].sum()) if len(worst) else 0.0,
                "positive_entry_months": int((scoped.groupby("entry_month")["net_return_pct"].sum() > 0).sum()) if len(scoped) else 0,
                "months_with_trades": int(scoped["entry_month"].nunique()) if len(scoped) else 0,
                "mean_weekly_sum_r": observed_weekly,
                "ci95_mean_weekly_sum_r_low": ci_low,
                "ci95_mean_weekly_sum_r_high": ci_high,
                "bootstrap_method": "4-week moving-block bootstrap over calendar-week sums of R; zero-trade weeks retained",
            })
            bootstrap_rows.append({
                "strategy": strategy, "direction_scope": scope,
                "mean_weekly_sum_r": observed_weekly,
                "ci95_low": ci_low, "ci95_high": ci_high,
                "block_weeks": 4, "bootstrap_reps": 2000,
                "zero_trade_weeks_included": True,
            })
            for tag, sample in [("TOP_10", scoped.nlargest(10, "net_return_pct")),
                                ("BOTTOM_10", scoped.nsmallest(10, "net_return_pct"))]:
                for rank, (_, tr) in enumerate(sample.iterrows(), start=1):
                    top_trade_rows.append({
                        "strategy": strategy, "direction_scope": scope, "selection": tag,
                        "rank_within_selection": rank, "symbol": tr.get("symbol"),
                        "direction": tr.get("direction"), "entry_time": tr.get("entry_time"),
                        "exit_time": tr.get("exit_time"), "net_return_pct": tr.get("net_return_pct"),
                        "r_multiple": tr.get("r_multiple"), "bars_held": tr.get("bars_held"),
                        "exit_reason": tr.get("exit_reason"), "rank_pct": tr.get("rank_pct"),
                    })
        else:
            for scope in ["ALL", "LONG_ONLY", "SHORT_ONLY"]:
                empty_stats = _basic_trade_stats(pd.DataFrame())
                for period_name, start_ms, end_ms in [
                    ("FULL_PERIOD", test_start_ms, test_end_ms),
                    ("DEVELOPMENT_FIRST_60PCT", test_start_ms, split_cut),
                    ("HOLDOUT_FINAL_40PCT", split_cut, test_end_ms),
                ]:
                    validation_rows.append({
                        "strategy": strategy, "direction_scope": scope, "period": period_name,
                        "period_start_utc": pd.Timestamp(start_ms, unit="ms", tz="UTC").isoformat(),
                        "period_end_utc": pd.Timestamp(end_ms, unit="ms", tz="UTC").isoformat(),
                        "holdout_cutoff_utc": split_cut_iso, **empty_stats,
                        "positive_entry_months": 0, "months_with_trades": 0,
                    })
                if can_rebuild_paths:
                    reset_sample = _closed_trade_rows(holdout_reset_trades, strategy)
                    if scope == "LONG_ONLY":
                        reset_sample = reset_sample[reset_sample["direction"] == "LONG"]
                    elif scope == "SHORT_ONLY":
                        reset_sample = reset_sample[reset_sample["direction"] == "SHORT"]
                    reset_sample = reset_sample.copy()
                    if len(reset_sample):
                        reset_sample["entry_month"] = reset_sample["entry_dt"].dt.strftime("%Y-%m")
                    reset_stats = _basic_trade_stats(reset_sample)
                    reset_open = holdout_reset_trades[
                        holdout_reset_trades["strategy"].astype(str) == strategy
                    ] if len(holdout_reset_trades) and "strategy" in holdout_reset_trades else pd.DataFrame()
                    if scope == "LONG_ONLY" and len(reset_open):
                        reset_open = reset_open[reset_open["direction"] == "LONG"]
                    elif scope == "SHORT_ONLY" and len(reset_open):
                        reset_open = reset_open[reset_open["direction"] == "SHORT"]
                    reset_open_count = int(reset_open["exit_reason"].astype(str).str.startswith("OPEN_AT_END").sum()) if len(reset_open) and "exit_reason" in reset_open else 0
                    validation_rows.append({
                        "strategy": strategy, "direction_scope": scope,
                        "period": "HOLDOUT_FINAL_40PCT_RESET",
                        "period_start_utc": pd.Timestamp(split_cut, unit="ms", tz="UTC").isoformat(),
                        "period_end_utc": pd.Timestamp(test_end_ms, unit="ms", tz="UTC").isoformat(),
                        "holdout_cutoff_utc": split_cut_iso, **reset_stats,
                        "positive_entry_months": int((reset_sample.groupby("entry_month")["net_return_pct"].sum() > 0).sum()) if len(reset_sample) else 0,
                        "months_with_trades": int(reset_sample["entry_month"].nunique()) if len(reset_sample) else 0,
                        "open_at_end_positions": reset_open_count,
                        "reset_per_symbol_positions_at_cutoff": True,
                    })
                outlier_rows.append({"strategy": strategy, "direction_scope": scope, **empty_stats,
                                     "positive_entry_months": 0, "months_with_trades": 0,
                                     "best_1_trade_pct": np.nan, "best_3_trades_sum_pct": 0.0,
                                     "best_3_contribution_pct_of_simple_sum": np.nan,
                                     "simple_sum_excluding_best_3_pct": 0.0,
                                     "avg_return_excluding_best_3_pct": np.nan,
                                     "profit_factor_excluding_best_3": np.nan,
                                     "worst_3_trades_sum_pct": 0.0,
                                     "mean_weekly_sum_r": 0.0, "ci95_mean_weekly_sum_r_low": np.nan,
                                     "ci95_mean_weekly_sum_r_high": np.nan})
                bootstrap_rows.append({"strategy": strategy, "direction_scope": scope,
                                       "mean_weekly_sum_r": 0.0, "ci95_low": np.nan, "ci95_high": np.nan,
                                       "block_weeks": 4, "bootstrap_reps": 2000,
                                       "zero_trade_weeks_included": True})
        # Portfolio variants are independent scope runs, with fixed, declared sizing assumptions.
        for scope in ["ALL", "LONG_ONLY", "SHORT_ONLY"]:
            portfolio_source = independent_paths if can_rebuild_paths else trades_df
            summary, p_trades, p_equity = _portfolio_replay_d(
                portfolio_source, strategy, scope, initial_equity, risk_per_trade,
                max_positions, max_gross_exposure, max_total_risk, test_end_ms,
            )
            if can_rebuild_paths:
                signal_scope = independent_path_status[
                    independent_path_status["strategy"].astype(str) == strategy
                ].copy() if len(independent_path_status) else pd.DataFrame()
                if scope == "LONG_ONLY" and len(signal_scope):
                    signal_scope = signal_scope[signal_scope["direction"] == "LONG"]
                elif scope == "SHORT_ONLY" and len(signal_scope):
                    signal_scope = signal_scope[signal_scope["direction"] == "SHORT"]
                summary["total_signal_candidates"] = int(len(signal_scope))
                summary["independent_executable_paths"] = int(
                    (signal_scope["path_status"].astype(str) == "ENTERED").sum()
                ) if len(signal_scope) else 0
            else:
                summary["total_signal_candidates"] = np.nan
                summary["independent_executable_paths"] = int(summary.get("candidate_trades", 0))
            portfolio_summaries.append(summary)
            portfolio_trade_rows.extend(p_trades)
            portfolio_equity_rows.extend(p_equity)
            if scope == "ALL" and can_rebuild_paths and p_trades:
                status_by_id = {str(x.get("candidate_id")): str(x.get("portfolio_status"))
                                for x in p_trades if x.get("candidate_id")}
                for _, cand in independent_path_status[independent_path_status["strategy"] == strategy].iterrows():
                    cid = str(cand["candidate_id"])
                    portfolio_status = status_by_id.get(cid)
                    if portfolio_status is None:
                        portfolio_status = ("NOT_APPLICABLE_NO_EXECUTABLE_PATH"
                                            if str(cand["path_status"]) != "ENTERED"
                                            else "NOT_REACHED_OR_NO_CAPACITY_RESULT")
                    portfolio_candidate_diag_rows.append({
                        **cand.to_dict(), "portfolio_status": portfolio_status,
                    })

    if len(signals_df):
        d_signals = signals_df[signals_df["strategy"].astype(str).isin(strategy_names)].copy()
        if len(d_signals):
            candidate_rows = (d_signals.groupby(["strategy", "direction", "candidate_status"], dropna=False)
                              .size().rename("candidate_count").reset_index().to_dict(orient="records"))
    portfolio_candidate_detail = pd.DataFrame(columns=[
        "candidate_id", "strategy", "symbol", "direction", "signal_time",
        "path_status", "portfolio_status",
    ])
    portfolio_candidate_summary = pd.DataFrame(columns=[
        "strategy", "direction", "path_status", "portfolio_status", "candidate_count",
    ])
    if can_rebuild_paths and len(independent_path_status):
        portfolio_diag = pd.DataFrame(portfolio_candidate_diag_rows)
        if len(portfolio_diag):
            missing_ids = set(independent_path_status["candidate_id"].astype(str)) - set(portfolio_diag["candidate_id"].astype(str))
            if missing_ids:
                not_reached = independent_path_status[independent_path_status["candidate_id"].astype(str).isin(missing_ids)].copy()
                not_reached["portfolio_status"] = np.where(
                    not_reached["path_status"].astype(str).eq("ENTERED"),
                    "NOT_REACHED_OR_NO_CAPACITY_RESULT", "NOT_APPLICABLE_NO_EXECUTABLE_PATH"
                )
                portfolio_diag = pd.concat([portfolio_diag, not_reached], ignore_index=True)
        else:
            portfolio_diag = independent_path_status.copy()
            portfolio_diag["portfolio_status"] = np.where(
                portfolio_diag["path_status"].astype(str).eq("ENTERED"),
                "NOT_REACHED_OR_NO_CAPACITY_RESULT", "NOT_APPLICABLE_NO_EXECUTABLE_PATH"
            )
        portfolio_candidate_detail = portfolio_diag.reindex(columns=[
            "candidate_id", "strategy", "symbol", "direction", "signal_time",
            "path_status", "portfolio_status",
        ])
        portfolio_candidate_summary = (portfolio_diag.groupby(
            ["strategy", "direction", "path_status", "portfolio_status"], dropna=False
        ).size().rename("candidate_count").reset_index())
    return {
        "d_validation_periods.csv": pd.DataFrame(validation_rows),
        "d_outlier_sensitivity.csv": pd.DataFrame(outlier_rows),
        "d_monthly_direction_summary.csv": pd.DataFrame(monthly_rows),
        "d_block_bootstrap.csv": pd.DataFrame(bootstrap_rows),
        "d_portfolio_summary.csv": pd.DataFrame(portfolio_summaries),
        "d_portfolio_trades.csv": pd.DataFrame(portfolio_trade_rows),
        "d_portfolio_equity.csv": pd.DataFrame(portfolio_equity_rows),
        "d_top_and_bottom_trades.csv": pd.DataFrame(top_trade_rows),
        "d_candidate_diagnostics.csv": pd.DataFrame(candidate_rows, columns=["strategy", "direction", "candidate_status", "candidate_count"]),
        "d_portfolio_candidate_diagnostics.csv": portfolio_candidate_detail,
        "d_portfolio_candidate_summary.csv": portfolio_candidate_summary,
    }


def _md_num(value: Any, decimals: int = 2) -> str:
    try:
        if value is None or pd.isna(value):
            return "—"
        x = float(value)
        if np.isinf(x):
            return "∞"
        return f"{x:.{decimals}f}"
    except (TypeError, ValueError):
        return "—"


def build_d_audit_report(outputs: dict[str, pd.DataFrame], meta: dict[str, Any]) -> str:
    periods = outputs.get("d_validation_periods.csv", pd.DataFrame())
    outliers = outputs.get("d_outlier_sensitivity.csv", pd.DataFrame())
    portfolios = outputs.get("d_portfolio_summary.csv", pd.DataFrame())
    candidates = outputs.get("d_candidate_diagnostics.csv", pd.DataFrame())
    lines = [
        "# گزارش اعتبارسنجی عمیق استراتژی D — MEXC",
        "",
        f"بازه آزمون: **{meta.get('test_start_utc')} تا {meta.get('test_end_utc')}** (UTC)",
        "این گزارش، D را بدون جست‌وجوی پارامتر و بدون دست‌کاری آستانه‌ها در دو cadence مقایسه می‌کند.",
        "",
        "## ۱) دو نسخه D",
        "",
        "- `D_RELATIVE_STRENGTH`: محاسبه رتبه بعد از هر کندل کامل ۴ساعته؛ رفتار نسخه قبلی حفظ شده است.",
        "- `D_RELATIVE_STRENGTH_DAILY`: همان فرمول امتیاز، صدک‌ها، فیلتر EMA200، حد ضرر و خروج؛ فقط تصمیم جدید در بسته‌شدن UTC روز (کندل ۲۰:۰۰ تا ۰۰:۰۰ UTC) گرفته می‌شود.",
        "- ورود هر دو نسخه در Open کندل بعدی است. BTC فقط Benchmark است، نه نامزد معامله.",
        "- نسخه روزانه یک آزمایش حساسیت به دفعات تصمیم‌گیری است؛ نسخه بهتر بر اساس همین بازه انتخاب یا برای معاملات زنده فعال نمی‌شود.",
        "",
        "## ۲) تفکیک زمانی ۶۰/۴۰",
        "",
        f"مرز زمانی از پیش تعیین‌شده: **{periods['holdout_cutoff_utc'].iloc[0] if len(periods) else '—'}**. بخش اول ۶۰٪ دوره، Development و ۴۰٪ انتهایی Holdout است. هیچ پارامتری روی Holdout تنظیم نشده است.",
        "",
        "| نسخه | جهت | بخش | تعداد معامله | برد٪ | میانگین خالص٪ | میانه٪ | جمع ساده٪ | PF | میانگین R |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if len(periods):
        selection = periods[periods["direction_scope"].isin(["ALL", "LONG_ONLY", "SHORT_ONLY"]) &
                            periods["period"].isin(["DEVELOPMENT_FIRST_60PCT", "HOLDOUT_FINAL_40PCT", "HOLDOUT_FINAL_40PCT_RESET"])]
        for _, r in selection.iterrows():
            label = {
                "DEVELOPMENT_FIRST_60PCT": "Development 60٪",
                "HOLDOUT_FINAL_40PCT": "Holdout پیوسته 40٪",
                "HOLDOUT_FINAL_40PCT_RESET": "Holdout با Reset 40٪",
            }.get(str(r["period"]), str(r["period"]))
            lines.append(
                f"| {r['strategy']} | {r['direction_scope']} | {label} | {int(r['trades'])} | "
                f"{_md_num(r['win_rate_pct'])} | {_md_num(r['avg_net_return_pct'],3)} | "
                f"{_md_num(r['median_net_return_pct'],3)} | {_md_num(r['sum_net_return_pct_noncompounded'])} | "
                f"{_md_num(r['profit_factor'])} | {_md_num(r['avg_r'],3)} |"
            )
    else:
        lines.append("| — | — | — | 0 | — | — | — | 0 | — | — |")
    lines += [
        "",
        "**تفسیر:** `HOLDOUT_FINAL_40PCT` مسیر پیوسته را نشان می‌دهد؛ موقعیت‌های بازشده در Development می‌توانند بخشی از Holdout را اشغال کرده باشند. `HOLDOUT_FINAL_40PCT_RESET` آزمون مکمل است که در نقطه جداسازی، موقعیت هر نماد را از صفر شروع می‌کند، اما warm-up اندیکاتورها و رتبه‌های تاریخی را نگه می‌دارد. هر دو ردیف را کنار هم بخوانید؛ Holdout نباید برای تنظیم آستانه‌ها استفاده شود.",
        "",
        "## ۳) آزمون تمرکز سود و حذف سه معامله برتر",
        "",
        "| نسخه | جهت | معاملات | میانگین٪ | میانه٪ | PF | بهترین سه معامله٪ | سهم از جمع ساده٪ | جمع پس از حذف بهترین سه٪ | PF پس از حذف | ماه مثبت / ماه دارای معامله |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if len(outliers):
        for _, r in outliers[outliers["direction_scope"] == "ALL"].iterrows():
            lines.append(
                f"| {r['strategy']} | ALL | {int(r['trades'])} | {_md_num(r['avg_net_return_pct'],3)} | "
                f"{_md_num(r['median_net_return_pct'],3)} | {_md_num(r['profit_factor'])} | "
                f"{_md_num(r['best_3_trades_sum_pct'])} | {_md_num(r['best_3_contribution_pct_of_simple_sum'])} | "
                f"{_md_num(r['simple_sum_excluding_best_3_pct'])} | {_md_num(r['profit_factor_excluding_best_3'])} | "
                f"{int(r['positive_entry_months'] if pd.notna(r['positive_entry_months']) else 0)}/{int(r['months_with_trades'] if pd.notna(r['months_with_trades']) else 0)} |"
            )
    else:
        lines.append("| — | — | 0 | — | — | — | — | — | — | — | — |")
    lines += [
        "",
        "اگر جمع پس از حذف سه معامله برتر منفی شود یا PF به زیر ۱ برسد، گزارش باید وابستگی نتیجه به برندگان استثنایی را برجسته تلقی کند؛ این آزمون، پیش‌بینی آینده نیست.",
        "",
        "## ۴) بازنمونه‌گیری زمانی",
        "",
        "فایل `d_block_bootstrap.csv` بازه اطمینان ۹۵٪ میانگین مجموع R هفتگی را با Moving Block Bootstrap چهار‌هفته‌ای محاسبه می‌کند. هفته‌های بدون معامله نیز با مقدار صفر وارد می‌شوند و هم‌بستگی معاملات هم‌زمان بین نمادها تا حدی حفظ می‌شود. این CI با CI معامله‌ای فرق دارد و بازده حساب واقعی نیست.",
        "",
        "## ۵) شبیه‌سازی پرتفوی با اندازه پوزیشن و محدودیت ظرفیت",
        "",
        f"فرض‌ها: سرمایه شروع **${meta.get('d_validation',{}).get('portfolio_assumptions',{}).get('initial_equity_usd',10000):,.0f}**، ریسک برنامه‌ریزی‌شده هر معامله **{_md_num(meta.get('d_validation',{}).get('portfolio_assumptions',{}).get('risk_per_trade_pct',0.5),2)}٪**، حداکثر **{meta.get('d_validation',{}).get('portfolio_assumptions',{}).get('max_open_positions',4)}** موقعیت باز، سقف اهرم ناخالص **{_md_num(meta.get('d_validation',{}).get('portfolio_assumptions',{}).get('max_gross_exposure_x',1),2)}x** و سقف ریسک مجموع Stopهای باز **{_md_num(meta.get('d_validation',{}).get('portfolio_assumptions',{}).get('max_total_open_risk_pct',2),2)}٪**.",
        "",
        "| نسخه | جهت | کل سیگنال | مسیر اجرایی مستقل | پذیرفته | ردشده | باز پایان | بازده نهایی MTM٪ | بازده تحقق‌یافته٪ | افت سرمایه تحقق‌یافته٪ | بیشترین هم‌زمانی | بیشترین اکسپوژر٪ | بیشترین ریسک باز٪ | PF دلاری |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if len(portfolios):
        for _, r in portfolios.iterrows():
            lines.append(
                f"| {r['strategy']} | {r['scope']} | {int(r['total_signal_candidates']) if pd.notna(r.get('total_signal_candidates', np.nan)) else '—'} | "
                f"{int(r['independent_executable_paths']) if pd.notna(r.get('independent_executable_paths', np.nan)) else '—'} | "
                f"{int(r['accepted_trades'])} | {int(r['rejected_trades'])} | {int(r['open_positions_at_end'])} | "
                f"{_md_num(r['final_return_pct_including_open_mtm'])} | {_md_num(r['realized_return_pct'])} | "
                f"{_md_num(r['max_drawdown_realized_close_equity_pct'])} | {int(r['max_concurrent_positions'])} | "
                f"{_md_num(r['max_gross_exposure_pct'])} | {_md_num(r['max_open_stop_risk_pct'])} | "
                f"{_md_num(r['profit_factor_usd_closed'])} |"
            )
    else:
        lines.append("| — | — | 0 | 0 | 0 | 0 | 0 | — | — | — | 0 | — | — | — |")
    lines += [
        "",
        "نکات مهم شبیه‌سازی پرتفوی:",
        "- هر سیگنال D ابتدا به‌صورت مستقل روی مسیر OHLC خود شبیه‌سازی می‌شود؛ سپس پرتفوی در ترتیب زمانی، با سقف یک موقعیت برای هر نماد، حداکثر تعداد پوزیشن، بودجه ریسک و سقف اکسپوژر تصمیم می‌گیرد. بنابراین سیگنال بعدی پس از یک سیگنال ردشده از دست نمی‌رود.",
        "- در صورت بسته‌شدن مبتنی بر شرط پایان کندل که در بازشدن کندل بعدی اجرا می‌شود، ورود مجدد همان نماد در همان بازشدن مسدود می‌شود؛ همچنین هنگام بازبودن یک پوزیشن، سیگنال جدید همان نماد رد می‌شود.",
        "- اندازه اسمی هر موقعیت = کمترین مقدار بین بودجه ریسک تقسیم بر فاصله ریسک Stop، سقف اکسپوژر آزاد و سقف ریسک آزاد.",
        "- سود و زیان معاملات بسته به سرمایه اضافه می‌شود؛ موقعیت‌های هم‌زمان تا زمان خروج، بودجه ریسک و سقف اکسپوژر را اشغال می‌کنند.",
        "- معاملات هم‌زمان با اولویت قدرت رتبه‌بندی (فاصله از ۵۰٪) مرتب می‌شوند؛ در تساوی، نماد الفبایی معیار ثابت است.",
        "- `OPEN_AT_END` بسته‌شده فرض نمی‌شود؛ بازده آن فقط به‌صورت MTM نهایی با هزینه خروج تخمینی گزارش می‌شود.",
        "- چون مسیر equity درون هر کندل ۴ساعته، قیمت لیکوییدیشن، Funding پوزیشن‌های جهت‌دار، و پرشدن واقعی سفارش‌ها بازسازی نشده، Drawdown پرتفوی فقط بر مبنای رویدادهای خروج تحقق‌یافته و MTM نهایی است؛ افت درون‌معامله‌ای واقعی احتمالاً بزرگ‌تر است.",
        "",
        "## ۶) علت عدم ورود سیگنال‌ها",
        "",
        "فایل `d_candidate_diagnostics.csv` تعداد سیگنال‌ها را بر اساس جهت و وضعیت واقعی Replay دسته‌بندی می‌کند: ورود، موقعیت قبلاً باز، بسته‌شدن موقعیت در همان کندل ورود، شکاف داده، عبور قیمت از Stop/Target پیش از ورود، فاصله Stop بیش از ۲۰٪، و نبود کندل اجرایی بعدی. این گزارش جای نسبت ساده سیگنال به معامله را می‌گیرد.",
        "",
        "## ۷) فایل‌های خروجی این ممیزی",
        "",
        "- `d_validation_periods.csv`: تفکیک Development/Holdout و لانگ/شورت.",
        "- `d_outlier_sensitivity.csv`: عملکرد با و بدون سه معامله برتر.",
        "- `d_monthly_direction_summary.csv`: ماه و جهت معامله.",
        "- `d_block_bootstrap.csv`: CI هفتگی بلوکی.",
        "- `d_portfolio_summary.csv`: تعداد کل سیگنال‌ها، مسیرهای مستقل قابل‌اجرا و نتیجه پرتفوی ترکیبی/لانگ/شورت.",
        "- `d_portfolio_trades.csv`: دفتر معاملات پذیرفته/ردشده و اندازه پوزیشن.",
        "- `d_portfolio_equity.csv`: رویدادهای Equity تحقق‌یافته و MTM انتهایی.",
        "- `d_top_and_bottom_trades.csv`: ده معامله برتر و بدتر.",
        "- `d_candidate_diagnostics.csv`: تعداد و علت وضعیت سیگنال‌ها در موتور پایه یک‌پوزیشن‌برای‌هرنماد.",
        "- `d_portfolio_candidate_diagnostics.csv`: ردیف دقیق هر سیگنال D، نماد، زمان، وضعیت مسیر مستقل و وضعیت پرتفوی.",
        "- `d_portfolio_candidate_summary.csv`: شمارش تجمیعی علت قابل‌اجرا نبودن، پذیرش و رد سیگنال‌ها.",
        "",
        "## ۸) تصمیم پژوهشی",
        "",
        "این ممیزی باید بررسی کند که آیا نتیجه D در Holdout، لانگ/شورت مستقل، حذف برندگان استثنایی و حساب دارای محدودیت ظرفیت پایدار می‌ماند یا نه. هیچ تنظیمی بر اساس Holdout خودکار انتخاب نمی‌شود. در صورت عدم پایداری، نتیجه مناسب «مزیت اثبات نشد» است، نه تغییر آستانه تا رسیدن به عدد مثبت.",
        "",
        "این خروجی پژوهشی است و به‌صورت خودکار منطق ربات زنده را تغییر نمی‌دهد.",
    ]
    return "\n".join(lines) + "\n"


def build_report(summary: pd.DataFrame, coverage: pd.DataFrame, errors: list[dict[str, str]], meta: dict[str, Any]) -> str:
    lines = [
        "# گزارش بک‌تست مستقل پنج استراتژی — یک‌ساله",
        "",
        f"بازه آزمون: **{meta['test_start_utc']} تا {meta['test_end_utc']}** (UTC)",
        f"داده: **{meta['data_source']}** | تایم‌فریم: **۴ ساعت** | نمادهای درخواست‌شده: **{len(meta['symbols_requested'])}** | نمادهای دارای کندل: **{len(meta['symbols_with_price_data'])}**",
        f"کارمزد هر سمت: {meta['fee_rate_per_side']*100:.3f}% | اسلیپیج هر اجرا: {meta['slippage_per_fill']*100:.3f}% | کارمزد رفت‌وبرگشت جهت‌دار: {meta['directional_round_trip_fee_pct']:.3f}% | اصطکاک تخمینی شامل اسلیپیج: {meta['directional_round_trip_estimated_friction_pct']:.3f}%",
        "",
        "## مقایسه نتایج",
        "",
        "| استراتژی | وضعیت آزمایش | دلیل/محدودیت | سیگنال | ورود | معاملات بسته | برد٪ | میانگین خالص٪ | جمع ساده٪ (غیرترکیبی) | PF | میانگین R | جمع R | افت R | ۹۵٪ CI میانگین R | باز در پایان | همزمانی بیشینه |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        def fmt(x: Any, n: int = 2) -> str:
            return "—" if pd.isna(x) else f"{float(x):.{n}f}"
        ci = f"[{fmt(r.get('ci95_avg_r_low'),3)}, {fmt(r.get('ci95_avg_r_high'),3)}]"
        tested = str(r.get("research_status", "TESTED")) == "TESTED"
        status_label = "آزمایش شد" if tested else "آزمایش نشد"
        reason = str(r.get("status_reason", ""))
        count = (lambda key: str(int(r.get(key, 0))) if tested and pd.notna(r.get(key, np.nan)) else "—")
        lines.append(f"| {r['strategy']} | {status_label} ({r.get('research_status','')}) | {reason} | {count('signals_generated')} | {count('signals_entered')} | {count('trades')} | {fmt(r.get('win_rate_pct') if tested else np.nan)} | {fmt(r.get('avg_net_return_pct') if tested else np.nan,3)} | {fmt(r.get('sum_trade_return_pct_noncompounded') if tested else np.nan,2)} | {fmt(r.get('profit_factor') if tested else np.nan)} | {fmt(r.get('avg_r') if tested else np.nan,3)} | {fmt(r.get('total_r') if tested else np.nan,2)} | {fmt(r.get('max_drawdown_r') if tested else np.nan,2)} | {ci if tested else '—'} | {count('open_at_end')} | {fmt(r.get('max_concurrent_positions') if tested else np.nan,0)} |")
    lines += [
        "",
        "## روش اجرای بک‌تست و کنترل خطا",
        "",
        "- سیگنال فقط پس از بسته‌شدن کندل ۴ساعته محاسبه می‌شود؛ ورود در بازشدن کندل ۴ساعته بعدی است.",
        "- سطوح شکست Donchian از کندل قبلی ساخته می‌شوند؛ کندل سیگنال در محاسبه سقف/کف قبلی وارد نمی‌شود.",
        "- Funding با زمان تسویه به روش backward as-of متصل می‌شود. آداپتور MEXC داده تاریخی OI ارائه نمی‌کند؛ استراتژی B در این اجرا آزمایش نشده و صفر معامله آن به‌عنوان زیان/نتیجه تفسیر نمی‌شود.",
        "- کندل ناقص انتهای بازه حذف می‌شود؛ کندل گمشده مصنوعی ساخته یا forward-fill نمی‌شود.",
        "- اگر حد ضرر و هدف در یک کندل هر دو لمس شوند، حد ضرر مقدم فرض می‌شود.",
        "- قیمت ورود/خروج با اسلیپیج در قیمت fill شبیه‌سازی می‌شود؛ کارمزد جداگانه کسر می‌شود تا اسلیپیج دوبار شمرده نشود. ستون cost_pct مجموع هزینه تخمینی اسلیپیج و کارمزد است.",
        "- ردیف‌های OPEN_AT_END فقط علامت‌گذاری ارزش بازار در انتهای داده هستند و از آمار معاملات بسته، نرخ برد، PF و CI حذف می‌شوند.",
        "- جمع بازده معاملات ساده و غیرترکیبی است؛ بازده حساب واقعی با سرمایه و محدودیت هم‌زمانی محاسبه نشده است.",
        "- برای میانگین R بازه اطمینان ۹۵٪ بلوکی گزارش می‌شود؛ معاملات متوالی مستقل فرض نشده‌اند.",
        "- برای D دو نسخه گزارش می‌شود: ارزیابی روی هر کندل ۴ساعته و نسخه بازمتوازن روزانه فقط در بسته‌شدن UTC روز؛ آستانه و اندیکاتورها تغییر نمی‌کنند.",
        "- گزارش تکمیلی D در `D_VALIDATION_REPORT_FA.md` است: تفکیک زمانی ۶۰/۴۰، حذف بهترین سه معامله، بازنمونه‌گیری بلوکی هفتگی و شبیه‌سازی پرتفوی با ریسک ثابت و سقف پوزیشن.",
        "- شبیه‌سازی پرتفوی اندازه پوزیشن را از فاصله Stop و بودجه ریسک محاسبه می‌کند؛ اهرم ناخالص مجاز حداکثر ۱ برابر است و سرمایه اولیه/ریسک‌ها در `run_meta.json` ثبت می‌شوند.",
        "",
        "## تعریف پنج بسته آزمون‌شده",
        "",
    ]
    for name, definition in meta["strategy_definitions"].items():
        lines.append(f"- **{name}:** {definition}")
    lines += ["", "## پوشش داده و صلاحیت نمادها", ""]
    if len(coverage):
        for _, r in coverage.iterrows():
            lines.append(f"- {r['symbol']}: پوشش Futures کل دوره آزمون={r.get('linear_coverage_full_test_period_pct',0)}٪ (از زمان اولین کندل={r['linear_coverage_since_first_pct']}٪)، OI تاریخی={r['oi_bars_test']} ردیف، Funding آزمون={r['funding_events_test']} رویداد، Funding گرم‌سازی={r.get('funding_warmup_events',0)} رویداد در {r.get('funding_warmup_span_days',0)} روز، Spot={r['spot_bars_test']} کندل، Fair Price={r.get('mark_bars_test',0)} کندل؛ صلاحیت A/D={r['a_d_price_eligible']}، B={r['b_oi_eligible']}، C={r['c_carry_eligible']}، E={r['e_price_eligible']}.")
    lines += ["", "## محدودیت‌هایی که نباید نادیده گرفته شوند", ""]
    for item in meta["limitations"]:
        lines.append(f"- {item}")
    if errors:
        lines += ["", f"## خطاهای داده ({len(errors)})", ""]
        for e in errors[:80]:
            lines.append(f"- {e['symbol']} / {e['dataset']}: {e['error']}")
    lines += [
        "",
        "> این گزارش پژوهشی است، نه تضمین سود. انتخاب استراتژی برنده از همین بازه یک‌ساله به‌تنهایی معتبر نیست؛ باید پارامترها ثابت بمانند و برنده احتمالی روی بازه زمانی دست‌نخورده، Paper Trading و در صورت امکان داده صرافی مقصد دوباره آزموده شود.",
    ]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="One-year independent five-strategy crypto backtest")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--warmup-days", type=int, default=220)
    p.add_argument("--symbols", default="", help="Comma-separated MEXC symbols, e.g. BTC_USDT,ETH_USDT")
    p.add_argument("--symbols-file", default="research_symbols.txt")
    p.add_argument("--max-symbols", type=int, default=0, help="0 means all symbols in the file")
    p.add_argument("--fee-rate", type=float, default=0.00055, help="Fee per side as decimal; 0.00055 = 0.055%%")
    p.add_argument("--slippage", type=float, default=0.00020, help="Slippage per fill as decimal; 0.0002 = 0.02%%")
    p.add_argument("--min-coverage", type=float, default=0.98)
    p.add_argument("--min-oi-coverage", type=float, default=0.90)
    p.add_argument("--min-funding-events", type=int, default=50)
    p.add_argument("--min-cross-section", type=int, default=8)
    p.add_argument("--request-delay", type=float, default=0.12)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--timeout", type=int, default=25)
    p.add_argument("--cache-dir", default="research_five_cache")
    p.add_argument("--out-dir", default="research_five_results")
    p.add_argument("--portfolio-initial-equity", type=float, default=10_000.0,
                    help="Starting USD equity for D risk-sized portfolio audit; default 10000")
    p.add_argument("--portfolio-risk-per-trade", type=float, default=0.005,
                    help="Risk budget per D position as equity fraction; default 0.005 = 0.5%%")
    p.add_argument("--portfolio-max-positions", type=int, default=4,
                    help="Maximum simultaneous D positions per portfolio replay")
    p.add_argument("--portfolio-max-gross-exposure", type=float, default=1.0,
                    help="Maximum total notional / equity; 1.0 means no gross leverage")
    p.add_argument("--portfolio-max-total-risk", type=float, default=0.02,
                    help="Maximum planned stop risk across open D positions; default 2%%")
    args = p.parse_args()
    if args.days < 30 or args.warmup_days < 200:
        p.error("Use --days >= 30 and --warmup-days >= 200 to support the daily EMA200 regime filter.")
    if not (0 <= args.fee_rate <= 0.02 and 0 <= args.slippage <= 0.02):
        p.error("fee-rate and slippage must be decimal fractions between 0 and 0.02.")
    if not (0.50 <= args.min_coverage <= 1.0 and 0.50 <= args.min_oi_coverage <= 1.0):
        p.error("coverage thresholds must be between 0.50 and 1.00.")
    if args.portfolio_initial_equity <= 0:
        p.error("portfolio-initial-equity must be positive.")
    if not (0 < args.portfolio_risk_per_trade <= 0.02):
        p.error("portfolio-risk-per-trade must be between 0 and 0.02 (2%).")
    if not (1 <= args.portfolio_max_positions <= 32):
        p.error("portfolio-max-positions must be between 1 and 32.")
    if not (0.05 <= args.portfolio_max_gross_exposure <= 1.0):
        p.error("portfolio-max-gross-exposure must be between 0.05 and 1.0 (no leverage).")
    if not (args.portfolio_risk_per_trade <= args.portfolio_max_total_risk <= 0.10):
        p.error("portfolio-max-total-risk must be >= per-trade risk and <= 0.10.")
    return args


if __name__ == "__main__":
    raise SystemExit(run_research(parse_args()))
