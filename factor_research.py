#!/usr/bin/env python3
"""Independent historical research for the non-classical KCEX market factors.

Uses Binance USD-M public futures data as an external reference feed. This is a
research/audit tool only: it does not change the live strategy or place orders.
Missing historical feeds remain blank (None); they are never synthesized.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

BASE_URL = "https://fapi.binance.com"
BAR_MS = 15 * 60 * 1000
BAR_SECONDS = BAR_MS // 1000
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                   "DOGEUSDT", "ADAUSDT", "LINKUSDT", "BCHUSDT", "AVAXUSDT",
                   "LTCUSDT", "TRXUSDT", "SUIUSDT", "HYPEUSDT", "APTUSDT")
FACTORS = (
    "order_flow_cvd", "orderbook_imbalance", "liquidity_walls", "open_interest", "funding_rate",
    "long_short_ratio", "liquidations", "market_structure", "market_regime",
    "cross_market", "news_event_risk",
)
HORIZONS = {"1h": 4, "4h": 16, "24h": 96}


def _num(value: Any) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _utc(ts: int | float | None) -> str:
    if ts is None:
        return ""
    return datetime.fromtimestamp(float(ts), timezone.utc).isoformat(timespec="seconds")


def parse_klines(payload: Any) -> list[dict[str, float]]:
    """Parse Binance USD-M kline tuples, retaining exchange taker-buy data."""
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected Binance kline payload: {str(payload)[:180]}")
    rows: list[dict[str, float]] = []
    for item in payload:
        if not isinstance(item, (list, tuple)) or len(item) < 11:
            continue
        try:
            ts = int(item[0])
            o, h, low, c = (float(item[j]) for j in (1, 2, 3, 4))
            volume = float(item[5])
            quote = float(item[7])
            trades = float(item[8])
            taker_buy_quote = float(item[10])
            if ts > 0 and min(o, h, low, c) > 0 and h >= low and quote >= 0:
                rows.append({"time_ms": float(ts), "open": o, "high": h, "low": low,
                             "close": c, "volume": volume, "quote_volume": quote,
                             "trades": trades, "taker_buy_quote": taker_buy_quote})
        except (TypeError, ValueError, IndexError):
            continue
    return rows


def _request_json(session: requests.Session, path: str, params: dict[str, Any],
                  timeout: int = 25, retries: int = 6) -> Any:
    last_error: Exception | None = None
    url = BASE_URL + path
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code in (418, 429):
                pause = _num(response.headers.get("Retry-After")) or min(30.0, 2.0 ** (attempt + 1))
                time.sleep(max(1.0, pause))
                continue
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and payload.get("code") not in (None, 0):
                raise RuntimeError(f"Binance API {payload.get('code')}: {payload.get('msg', '')}")
            return payload
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(20.0, 0.7 * (2 ** attempt)))
    raise RuntimeError(f"{path} request failed: {last_error}")


def _read_csv(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    if not path.exists():
        return rows
    with path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            parsed: dict[str, float] = {}
            for k, v in row.items():
                n = _num(v)
                if n is not None:
                    parsed[k] = n
            if parsed:
                rows.append(parsed)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row.get(k, "") for k in fields})


def fetch_klines(symbol: str, start_ms: int, end_ms: int, cache_dir: Path,
                 session: requests.Session, refresh: bool = False,
                 request_delay: float = 0.08) -> tuple[list[dict[str, float]], dict[str, Any]]:
    cache = cache_dir / f"{symbol}_15m_{start_ms}_{end_ms}.csv"
    if cache.exists() and not refresh:
        return _read_csv(cache), {"cache": True, "requests": 0, "path": str(cache)}
    rows_by_time: dict[int, dict[str, float]] = {}
    cursor = start_ms - start_ms % BAR_MS
    calls = 0
    while cursor < end_ms:
        payload = _request_json(session, "/fapi/v1/klines", {
            "symbol": symbol, "interval": "15m", "startTime": cursor,
            "endTime": end_ms - 1, "limit": 1500,
        })
        parsed = parse_klines(payload)
        calls += 1
        if not parsed:
            break
        for row in parsed:
            ts = int(row["time_ms"])
            if start_ms <= ts and ts + BAR_MS <= end_ms:
                rows_by_time[ts] = row
        last_ts = max(int(r["time_ms"]) for r in parsed)
        next_cursor = last_ts + BAR_MS
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(parsed) < 1500:
            break
        if request_delay:
            time.sleep(request_delay)
    rows = [rows_by_time[k] for k in sorted(rows_by_time)]
    cache_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(cache, rows, ["time_ms", "open", "high", "low", "close", "volume",
                             "quote_volume", "trades", "taker_buy_quote"])
    return rows, {"cache": False, "requests": calls, "path": str(cache)}


def fetch_time_series(symbol: str, endpoint: str, params: dict[str, Any],
                      time_key: str, start_ms: int, end_ms: int, limit: int,
                      cache_dir: Path, session: requests.Session, refresh: bool = False,
                      request_delay: float = 0.06) -> tuple[list[dict[str, float]], dict[str, Any]]:
    safe_name = endpoint.strip("/").replace("/", "_")
    cache = cache_dir / f"{symbol}_{safe_name}_{start_ms}_{end_ms}.csv"
    if cache.exists() and not refresh:
        return _read_csv(cache), {"cache": True, "requests": 0, "path": str(cache)}
    result: dict[int, dict[str, float]] = {}
    cursor = start_ms
    calls = 0
    while cursor <= end_ms:
        query = dict(params)
        query.update({"symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": limit})
        payload = _request_json(session, endpoint, query)
        calls += 1
        if not isinstance(payload, list) or not payload:
            break
        max_ts = cursor
        for item in payload:
            if not isinstance(item, dict):
                continue
            ts = _num(item.get(time_key))
            if ts is None:
                continue
            ts_i = int(ts)
            max_ts = max(max_ts, ts_i)
            values = {k: v for k, v in item.items() if _num(v) is not None}
            parsed = {k: float(_num(v)) for k, v in values.items() if _num(v) is not None}
            parsed[time_key] = float(ts_i)
            result[ts_i] = parsed
        if max_ts < cursor or len(payload) < limit:
            break
        cursor = max_ts + 1
        if request_delay:
            time.sleep(request_delay)
    rows = [result[k] for k in sorted(result)]
    fields = sorted({key for row in rows for key in row})
    if rows:
        _write_csv(cache, rows, fields)
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(cache, [], [time_key])
    return rows, {"cache": False, "requests": calls, "path": str(cache)}


def _ema(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if len(values) < period:
        return out
    current = sum(values[:period]) / period
    out[period - 1] = current
    alpha = 2.0 / (period + 1.0)
    for i in range(period, len(values)):
        current = alpha * values[i] + (1.0 - alpha) * current
        out[i] = current
    return out


def _asof(rows: list[dict[str, float]], times: list[int], ts: int) -> dict[str, float] | None:
    idx = bisect.bisect_right(times, ts) - 1
    return rows[idx] if idx >= 0 else None


def _vote_sign(value: float | None, threshold: float = 0.0) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return "LONG" if value > threshold else "SHORT" if value < -threshold else "NEUTRAL"


def _rolling_sum(values: list[float], i: int, size: int) -> float | None:
    if i + 1 < size:
        return None
    return sum(values[i - size + 1:i + 1])


def make_factor_rows(symbol: str, candles: list[dict[str, float]],
                     funding_rows: list[dict[str, float]], oi_rows: list[dict[str, float]],
                     ratio_rows: list[dict[str, float]], benchmark_close_by_time: dict[int, float]) -> list[dict[str, Any]]:
    """Generate point-in-time factor ballots; all external series are as-of joined."""
    if not candles:
        return []
    closes = [float(r["close"]) for r in candles]
    highs = [float(r["high"]) for r in candles]
    lows = [float(r["low"]) for r in candles]
    quote = [max(0.0, float(r.get("quote_volume", 0))) for r in candles]
    taker_buy = [max(0.0, float(r.get("taker_buy_quote", 0))) for r in candles]
    times = [int(r["time_ms"]) for r in candles]
    ema50 = _ema(closes, 50)
    funding_sorted = sorted(funding_rows, key=lambda x: int(x.get("fundingTime", 0)))
    funding_times = [int(x.get("fundingTime", 0)) for x in funding_sorted]
    oi_sorted = sorted(oi_rows, key=lambda x: int(x.get("timestamp", 0)))
    oi_times = [int(x.get("timestamp", 0)) for x in oi_sorted]
    ratio_sorted = sorted(ratio_rows, key=lambda x: int(x.get("timestamp", 0)))
    ratio_times = [int(x.get("timestamp", 0)) for x in ratio_sorted]
    output: list[dict[str, Any]] = []

    for i, candle in enumerate(candles):
        ts_ms = times[i]
        close_ms = ts_ms + BAR_MS
        close = closes[i]
        row: dict[str, Any] = {
            "timestamp_utc": _utc(ts_ms / 1000), "timestamp_ms": ts_ms,
            "symbol": symbol, "close": close,
        }
        # Taker CVD proxy: Binance kline taker-buy quote volume minus taker-sell.
        cvd_total = _rolling_sum(quote, i, 4)
        cvd_buy = _rolling_sum(taker_buy, i, 4)
        cvd_ratio = ((2.0 * cvd_buy - cvd_total) / cvd_total
                     if cvd_total and cvd_buy is not None and cvd_total > 0 else None)
        row["value_order_flow_cvd"] = cvd_ratio
        row["vote_order_flow_cvd"] = _vote_sign(cvd_ratio, 0.05)

        # No historical L2 snapshots are available via the source used here.
        row["value_orderbook_imbalance"] = None
        row["vote_orderbook_imbalance"] = ""
        row["value_liquidity_walls"] = None
        row["vote_liquidity_walls"] = ""

        # OI confirmation: require rising open interest and price move in same direction.
        oi_now = _asof(oi_sorted, oi_times, close_ms)
        oi_then = _asof(oi_sorted, oi_times, close_ms - 3 * 60 * 60 * 1000)
        oi_change = None
        price_3h = closes[i] / closes[i - 12] - 1.0 if i >= 12 and closes[i - 12] > 0 else None
        if oi_now and oi_then:
            now_val = _num(oi_now.get("sumOpenInterestValue", oi_now.get("sumOpenInterest")))
            then_val = _num(oi_then.get("sumOpenInterestValue", oi_then.get("sumOpenInterest")))
            if now_val is not None and then_val is not None and then_val > 0:
                oi_change = now_val / then_val - 1.0
        oi_vote = "NEUTRAL" if oi_change is not None else ""
        if oi_change is not None and price_3h is not None and oi_change >= 0.01 and abs(price_3h) >= 0.002:
            oi_vote = "LONG" if price_3h > 0 else "SHORT"
        row["value_open_interest_change_3h_pct"] = oi_change * 100.0 if oi_change is not None else None
        row["vote_open_interest"] = oi_vote

        # Funding is contrarian; use only the last settled funding record.
        funding = _asof(funding_sorted, funding_times, close_ms)
        funding_rate = _num(funding.get("fundingRate")) if funding else None
        row["value_funding_rate"] = funding_rate
        row["vote_funding_rate"] = ("" if funding_rate is None else
                                     "SHORT" if funding_rate >= 0.0003 else
                                     "LONG" if funding_rate <= -0.0003 else "NEUTRAL")

        # Global account ratio: crowded-long/short extremes are contrarian warnings.
        ratio = _asof(ratio_sorted, ratio_times, close_ms)
        ls_ratio = _num(ratio.get("longShortRatio")) if ratio else None
        row["value_long_short_ratio"] = ls_ratio
        row["vote_long_short_ratio"] = ("" if ls_ratio is None else
                                         "SHORT" if ls_ratio >= 1.15 else
                                         "LONG" if ls_ratio <= 0.85 else "NEUTRAL")

        # Historical liquidation-order archive is restricted to a very short window;
        # no 30d/365d liquidation ballot is fabricated.
        row["value_liquidations"] = None
        row["vote_liquidations"] = ""

        # Market structure: break of prior 20-bar range or failed breakout/sweep.
        struct_vote = "NEUTRAL" if i >= 20 else ""
        struct_reason = "range" if i >= 20 else "insufficient_history"
        if i >= 20:
            prior_high = max(highs[i - 20:i])
            prior_low = min(lows[i - 20:i])
            if close > prior_high:
                struct_vote, struct_reason = "LONG", "BOS_UP"
            elif close < prior_low:
                struct_vote, struct_reason = "SHORT", "BOS_DOWN"
            elif highs[i] > prior_high and close < prior_high:
                struct_vote, struct_reason = "SHORT", "SWEEP_HIGH"
            elif lows[i] < prior_low and close > prior_low:
                struct_vote, struct_reason = "LONG", "SWEEP_LOW"
        row["value_structure_reason"] = struct_reason
        row["vote_market_structure"] = struct_vote

        # Market regime: classify 24h trend/range and use high-vol state explicitly.
        regime = "insufficient_history"
        regime_vote = ""
        if i >= 96:
            ret24 = close / closes[i - 96] - 1.0
            tr_pct = sum((highs[j] - lows[j]) / max(closes[j], 1e-12)
                         for j in range(i - 95, i + 1)) / 96.0
            ema_value = ema50[i]
            if tr_pct >= 0.0035:
                regime = "high_volatility"
                if abs(ret24) >= 0.02 and ema_value is not None and ((ret24 > 0 and close > ema_value) or (ret24 < 0 and close < ema_value)):
                    regime_vote = "LONG" if ret24 > 0 else "SHORT"
                else:
                    regime_vote = "NEUTRAL"
            elif ret24 >= 0.01 and ema_value is not None and close > ema_value:
                regime, regime_vote = "trend_up", "LONG"
            elif ret24 <= -0.01 and ema_value is not None and close < ema_value:
                regime, regime_vote = "trend_down", "SHORT"
            else:
                regime, regime_vote = "range_or_transition", "NEUTRAL"
        row["value_market_regime"] = regime
        row["vote_market_regime"] = regime_vote

        # Relative strength over 4h: altcoins vs BTC; BTC vs ETH.
        cross_rs = None
        cross_vote = ""
        if i >= 16:
            ref_now = benchmark_close_by_time.get(ts_ms)
            ref_then = benchmark_close_by_time.get(times[i - 16])
            if ref_now is not None and ref_then is not None and ref_then > 0 and closes[i - 16] > 0:
                asset_ret = close / closes[i - 16] - 1.0
                ref_ret = ref_now / ref_then - 1.0
                cross_rs = asset_ret - ref_ret
                cross_vote = _vote_sign(cross_rs, 0.004)
        row["value_relative_strength_vs_reference_4h_pct"] = cross_rs * 100.0 if cross_rs is not None else None
        row["vote_cross_market"] = cross_vote

        # News/event feed is current-only and the project does not archive historical headlines.
        row["value_news_event_risk"] = None
        row["vote_news_event_risk"] = ""

        # Forward labels are strictly future closes; they never enter vote calculations.
        for label, horizon in HORIZONS.items():
            future_idx = i + horizon
            future_return = (closes[future_idx] / close - 1.0) * 100.0 if future_idx < len(closes) and close > 0 else None
            row[f"forward_return_{label}_pct"] = future_return
        output.append(row)
    return output


def _factor_vote_field(factor: str) -> str:
    return f"vote_{factor}"


def evaluate_accuracy(rows: list[dict[str, Any]], period: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for factor in FACTORS:
        vote_key = _factor_vote_field(factor)
        for horizon in HORIZONS:
            return_key = f"forward_return_{horizon}_pct"
            n = available = directional = neutral = unavailable = usable = correct = 0
            long_n = long_correct = short_n = short_correct = 0
            aligned_returns: list[float] = []
            for row in rows:
                n += 1
                vote = row.get(vote_key) or ""
                fwd = _num(row.get(return_key))
                if vote == "":
                    unavailable += 1
                    continue
                available += 1
                if vote == "NEUTRAL":
                    neutral += 1
                    continue
                if vote not in ("LONG", "SHORT"):
                    continue
                directional += 1
                if fwd is None:
                    continue
                aligned = fwd if vote == "LONG" else -fwd
                aligned_returns.append(aligned)
                if abs(fwd) < 0.05:  # exclude near-flat forward outcomes from direction accuracy
                    continue
                usable += 1
                target = "LONG" if fwd > 0 else "SHORT"
                if vote == target:
                    correct += 1
                if vote == "LONG":
                    long_n += 1
                    if target == "LONG":
                        long_correct += 1
                else:
                    short_n += 1
                    if target == "SHORT":
                        short_correct += 1
            output.append({
                "period": period, "factor": factor, "horizon": horizon,
                "evaluations": n, "available_votes": available,
                "directional_votes": directional, "neutral_votes": neutral,
                "unavailable_votes": unavailable,
                "directional_coverage_pct": round(directional / n * 100.0, 3) if n else 0,
                "usable_outcomes": usable, "correct": correct,
                "accuracy_pct": round(correct / usable * 100.0, 3) if usable else "",
                "long_votes_with_outcome": long_n,
                "long_accuracy_pct": round(long_correct / long_n * 100.0, 3) if long_n else "",
                "short_votes_with_outcome": short_n,
                "short_accuracy_pct": round(short_correct / short_n * 100.0, 3) if short_n else "",
                "mean_vote_aligned_forward_return_pct": round(sum(aligned_returns) / len(aligned_returns), 5) if aligned_returns else "",
            })
    return output


def _save_votes(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0].keys()) if rows else ["timestamp_utc", "timestamp_ms", "symbol"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_symbols(args: argparse.Namespace) -> list[str]:
    if args.symbols:
        symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    elif args.symbols_file:
        symbols = [x.strip().upper() for x in args.symbols_file.read_text(encoding="utf-8").splitlines()
                   if x.strip() and not x.strip().startswith("#")]
    else:
        symbols = list(DEFAULT_SYMBOLS)
    seen: set[str] = set()
    result = []
    for symbol in symbols:
        if symbol not in seen and symbol.endswith("USDT"):
            seen.add(symbol)
            result.append(symbol)
    if args.max_symbols > 0:
        result = result[:args.max_symbols]
    return result


def run(args: argparse.Namespace) -> int:
    end_ms = (int(time.time() * 1000) // BAR_MS) * BAR_MS
    start_ms = end_ms - args.days * 24 * 60 * 60 * 1000
    derivatives_start_ms = max(start_ms, end_ms - 30 * 24 * 60 * 60 * 1000)
    symbols = _load_symbols(args)
    if not symbols:
        print("No symbols selected.", file=sys.stderr)
        return 2
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "KCEX-Factor-Research/1.0", "Accept": "application/json"})
    datasets: dict[str, list[dict[str, float]]] = {}
    aux: dict[str, dict[str, list[dict[str, float]]]] = {}
    coverage: dict[str, Any] = {}

    print(f"Factor research source: Binance USD-M public futures | {args.days} days | 15m bars")
    print(f"Requested symbols: {', '.join(symbols)}")
    data_start_ms = start_ms - 100 * BAR_MS  # pre-roll for EMA/regime/structure and as-of joins
    for index, symbol in enumerate(symbols, 1):
        try:
            candles, kinfo = fetch_klines(symbol, data_start_ms, end_ms, cache_dir, session,
                                          refresh=args.refresh, request_delay=args.request_delay)
            if not candles:
                raise RuntimeError("no 15m candles returned")
            datasets[symbol] = candles
            row_aux: dict[str, list[dict[str, float]]] = {"funding": [], "oi": [], "ratio": []}
            errors: dict[str, str] = {}
            try:
                row_aux["funding"], finfo = fetch_time_series(
                    symbol, "/fapi/v1/fundingRate", {}, "fundingTime", data_start_ms, end_ms,
                    1000, cache_dir, session, refresh=args.refresh, request_delay=args.request_delay)
            except Exception as exc:
                finfo = {"error": f"{type(exc).__name__}: {exc}"}
                errors["funding"] = finfo["error"]
            try:
                row_aux["oi"], oiinfo = fetch_time_series(
                    symbol, "/futures/data/openInterestHist", {"period": "1h"}, "timestamp",
                    derivatives_start_ms, end_ms, 500, cache_dir, session,
                    refresh=args.refresh, request_delay=args.request_delay)
            except Exception as exc:
                oiinfo = {"error": f"{type(exc).__name__}: {exc}"}
                errors["open_interest"] = oiinfo["error"]
            try:
                row_aux["ratio"], lsinfo = fetch_time_series(
                    symbol, "/futures/data/globalLongShortAccountRatio", {"period": "1h"}, "timestamp",
                    derivatives_start_ms, end_ms, 500, cache_dir, session,
                    refresh=args.refresh, request_delay=args.request_delay)
            except Exception as exc:
                lsinfo = {"error": f"{type(exc).__name__}: {exc}"}
                errors["long_short_ratio"] = lsinfo["error"]
            aux[symbol] = row_aux
            expected = max(1, args.days * 24 * 4)
            core_bars = sum(1 for c in candles if start_ms <= int(c["time_ms"]) < end_ms)
            coverage[symbol] = {
                "bars_15m_including_warmup": len(candles), "test_window_bars": core_bars,
                "expected_test_window_bars": expected,
                "coverage_pct": round(core_bars / expected * 100.0, 3),
                "first_utc_including_warmup": _utc(candles[0]["time_ms"] / 1000),
                "last_utc": _utc(candles[-1]["time_ms"] / 1000),
                "funding_records": len(row_aux["funding"]),
                "funding_first_utc": _utc(row_aux["funding"][0]["fundingTime"] / 1000) if row_aux["funding"] else "",
                "funding_last_utc": _utc(row_aux["funding"][-1]["fundingTime"] / 1000) if row_aux["funding"] else "",
                "open_interest_1h_records": len(row_aux["oi"]),
                "long_short_ratio_1h_records": len(row_aux["ratio"]),
                "kline_download": kinfo, "funding_download": finfo,
                "open_interest_download": oiinfo, "long_short_download": lsinfo,
                "errors": errors,
            }
            print(f"[{index}/{len(symbols)}] {symbol}: {len(candles):,} bars | "
                  f"funding={len(row_aux['funding'])} | OI={len(row_aux['oi'])} | L/S={len(row_aux['ratio'])}")
        except Exception as exc:
            coverage[symbol] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[{index}/{len(symbols)}] SKIP {symbol}: {exc}")

    if not datasets:
        print("No candles downloaded. Check network access and symbol availability.", file=sys.stderr)
        return 2

    btc_map = {int(row["time_ms"]): float(row["close"])
               for row in datasets.get("BTCUSDT", [])}
    eth_map = {int(row["time_ms"]): float(row["close"])
               for row in datasets.get("ETHUSDT", [])}
    if not btc_map:
        print("BTCUSDT data was not downloaded; altcoin relative-strength factor will be unavailable.")
    all_factor_rows: list[dict[str, Any]] = []
    for symbol, candles in datasets.items():
        item = aux.get(symbol, {})
        # Altcoins are compared with BTC; BTC is compared with ETH as the major-market pair.
        benchmark = eth_map if symbol == "BTCUSDT" else btc_map
        rows = make_factor_rows(symbol, candles, item.get("funding", []),
                                item.get("oi", []), item.get("ratio", []), benchmark)
        all_factor_rows.extend(rows)
    all_factor_rows.sort(key=lambda r: (int(r["timestamp_ms"]), str(r["symbol"])))

    # The 30-day output is the final 30x24h slice of the same annual data pull.
    periods = [(f"{args.days}d", start_ms)]
    if args.days != 30:
        periods.append(("30d", max(start_ms, end_ms - 30 * 24 * 60 * 60 * 1000)))
    factor_meta = {
        "order_flow_cvd": "۱۵دقیقه؛ پروکسی CVD از حجم خرید تیکر در کندل منهای فروش است، نه تیک‌دیتای کامل.",
        "orderbook_imbalance": "داده تاریخی L2/دیپث آرشیو نشده؛ رأی خالی می‌ماند.",
        "liquidity_walls": "دیوارهای نقدینگی تاریخی از دفتر سفارش لحظه‌ای قابل بازسازی نیست؛ رأی خالی می‌ماند.",
        "open_interest": "تغییر ارزش Open Interest طی ۳ ساعت؛ منبع Binance فقط حدود یک ماه تاریخچه می‌دهد.",
        "funding_rate": "فاندینگ تسویه‌شده؛ جهت مخالف در آستانه ±0.03٪.",
        "long_short_ratio": "نسبت حساب‌های لانگ/شورت؛ سیگنال خلاف ازدحام بالای 1.15 یا زیر 0.85؛ تاریخچه حدود ۳۰ روز.",
        "liquidations": "تاریخچه عمومی سفارش‌های اجباری فقط پنجره کوتاه دارد؛ برای ۳۰/۳۶۵ روز رأی خالی است.",
        "market_structure": "شکست محدوده ۲۰ کندل قبلی و جاروب/بازپس‌گیری سقف یا کف.",
        "market_regime": "روند/رنج/نوسان بالا با بازده ۲۴ساعته، EMA50 و دامنه کندل‌ها.",
        "cross_market": "قدرت نسبی بازده ۴ساعته آلت‌کوین‌ها در برابر BTC و BTC در برابر ETH.",
        "news_event_risk": "آرشیو خبری تاریخی در این پروژه موجود نیست؛ رأی خالی می‌ماند.",
    }
    for label, period_start in periods:
        subset = [r for r in all_factor_rows if period_start <= int(r["timestamp_ms"]) < end_ms]
        period_dir = args.output_dir / label
        period_dir.mkdir(parents=True, exist_ok=True)
        _save_votes(period_dir / f"factor_votes_{label}.csv.gz", subset)
        accuracy = evaluate_accuracy(subset, label)
        _write_csv(period_dir / "factor_accuracy.csv", accuracy, list(accuracy[0].keys()) if accuracy else [])
        meta = {
            "source": "Binance USD-M public futures API (external reference, not KCEX-native)",
            "period": label, "start_utc": _utc(period_start / 1000),
            "end_utc": _utc(end_ms / 1000), "bar_interval": "15m",
            "symbols_downloaded": sorted(datasets), "factor_definitions_fa": factor_meta,
            "factor_votes_rows": len(subset),
            "method": "directional votes are evaluated against future close-to-close return; near-flat outcomes <=0.05% are omitted from accuracy only",
            "note": "blank vote = unavailable source/data; NEUTRAL = available but no directional edge by the defined threshold",
        }
        (period_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        report_lines = [
            "گزارش پژوهش عوامل بازار — فقط تحقیق، بدون تغییر استراتژی زنده",
            "=" * 65,
            f"دوره: {label}", f"UTC: {meta['start_utc']} تا {meta['end_utc']}",
            f"نمادهای دارای داده: {', '.join(sorted(datasets))}",
            f"تعداد ردیف رأی: {len(subset):,}",
            "",
            "روش ارزیابی:",
            "- کندل پایه ۱۵ دقیقه است؛ افق ارزیابی ۱، ۴ و ۲۴ ساعت است.",
            "- دقت فقط روی رأی LONG/SHORT و بازده آینده غیرخنثی (بیش از ۰٫۰۵٪ قدرمطلق) محاسبه می‌شود.",
            "- رأی خالی یعنی منبع تاریخی در دسترس نیست؛ NEUTRAL یعنی داده بوده ولی آستانه جهت‌دار فعال نشده.",
            "- این دقت جهت‌گیری است، نه نرخ برد معامله و نه سودآوری استراتژی.",
            "",
            "محدودیت پوشش داده:",
            "- CVD از taker-buy quote volume داخل کندل Binance ساخته می‌شود؛ پروکسی است، نه جریان سفارش کامل.",
            "- Open Interest و Long/Short در API عمومی فقط حدود ۳۰ روز قابل بازیابی‌اند؛ در بخش قدیمی‌تر سال خالی‌اند.",
            "- دفتر سفارش تاریخی/دیوار نقدینگی، لیکوییدیشن‌های قدیمی‌تر و آرشیو تاریخی خبر در داده این پروژه وجود ندارد؛ جعل نمی‌شوند.",
            "- منبع کندل و مشتقات Binance است؛ قیمت و ساختار بازار KCEX/MEXC را دقیقاً نمایندگی نمی‌کند.",
            "- نتیجه مثبت گذشته تضمین‌کننده عملکرد آینده نیست.",
            "",
            "فایل‌ها:", "- factor_votes_*.csv.gz: رأی تمام عوامل در هر کندل و بازده‌های آینده.",
            "- factor_accuracy.csv: دقت جهت هر عامل در افق‌های مختلف.",
            "- summary.json: تنظیمات و تعریف عوامل.",
        ]
        (period_dir / "report_fa.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    (args.output_dir / "data_coverage.json").write_text(
        json.dumps({"symbols": coverage, "factor_sources": factor_meta}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\nResearch outputs saved in: {args.output_dir.resolve()}")
    print("No strategy parameters or live trading logic were changed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Independent market-factor vote research")
    parser.add_argument("--days", type=int, default=365, help="OHLCV/funding history window (default: 365)")
    parser.add_argument("--symbols", default="", help="Comma-separated USDT perpetual symbols")
    parser.add_argument("--symbols-file", type=Path, default=Path(__file__).with_name("factor_research_symbols.txt"))
    parser.add_argument("--max-symbols", type=int, default=0, help="0 = all symbols in the selected list")
    parser.add_argument("--output-dir", type=Path, default=Path("factor_research_results"))
    parser.add_argument("--cache-dir", type=Path, default=Path("factor_research_cache"))
    parser.add_argument("--request-delay", type=float, default=0.08)
    parser.add_argument("--refresh", action="store_true", help="Ignore cached source files")
    return parser


if __name__ == "__main__":
    cli = build_parser().parse_args()
    if cli.days < 30:
        print("--days must be at least 30 so both 30d and requested-window reports can be created.", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(run(cli))
