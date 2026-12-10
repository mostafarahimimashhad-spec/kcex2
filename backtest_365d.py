#!/usr/bin/env python3
"""One-year OHLCV replay of the active KCEX Quality V2 signal pipeline.

The strategy evaluator is imported from pipeline.py (the same evaluator used by
bot.py). Historical MEXC futures 5m candles are used as the OHLCV source because
the existing live client already uses MEXC as its public-data fallback.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import statistics
import sys
import time
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import requests

import config
from analysis_engine import LONG, SHORT
from pipeline import evaluate_symbol
from signal_selection import rank_entry_options, select_ranked_options
from tracker import evaluate as evaluate_open_trade, r_multiple

BASE_URL = "https://contract.mexc.com/api/v1/contract/kline"
BAR_SECONDS = 300
BARS_PER_DAY = 288
MEXC_MAX_CANDLES = 2000
DEFAULT_SYMBOLS_FILE = Path(__file__).with_name("kcex_symbols.txt")


@dataclass
class CandleSeries:
    """Columnar OHLCV storage to keep 1-year / multi-symbol data memory-safe."""
    times: array
    opens: array
    highs: array
    lows: array
    closes: array
    volumes: array
    quote_volumes: array

    @classmethod
    def from_rows(cls, rows: list[dict[str, float]]) -> "CandleSeries":
        rows = sorted(rows, key=lambda x: int(x["time"]))
        cols = [array("q"), array("d"), array("d"), array("d"), array("d"), array("d"), array("d")]
        last_t = None
        for row in rows:
            t = int(float(row["time"]))
            if last_t == t:
                continue
            last_t = t
            o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
            v = float(row.get("volume", 0.0) or 0.0)
            qv = float(row.get("quote_volume", 0.0) or 0.0)
            if t <= 0 or min(o, h, l, c) <= 0 or h < l or v < 0 or qv < 0:
                continue
            cols[0].append(t); cols[1].append(o); cols[2].append(h); cols[3].append(l)
            cols[4].append(c); cols[5].append(v); cols[6].append(qv)
        return cls(*cols)

    def __len__(self) -> int:
        return len(self.times)

    def rows(self, start: int = 0, end: int | None = None) -> list[dict[str, float]]:
        stop = len(self) if end is None else min(len(self), end)
        start = max(0, start)
        return [{"time": float(self.times[i]), "open": self.opens[i], "high": self.highs[i],
                 "low": self.lows[i], "close": self.closes[i], "volume": self.volumes[i],
                 "quote_volume": self.quote_volumes[i]}
                for i in range(start, stop)]

    def quote_prefix(self) -> array:
        result = array("d", [0.0])
        running = 0.0
        for value in self.quote_volumes:
            running += float(value)
            result.append(running)
        return result

    def gap_count(self, interval: int = BAR_SECONDS) -> int:
        return sum(1 for i in range(1, len(self)) if self.times[i] - self.times[i - 1] != interval)


def _mexc_symbol(symbol: str) -> str:
    s = str(symbol).upper().replace("/", "").replace(":", "").replace("_", "")
    if s.endswith("USDT"):
        return s[:-4] + "_USDT"
    return s


def parse_mexc_kline_payload(payload: dict[str, Any]) -> list[dict[str, float]]:
    """Parse the documented MEXC data-of-arrays kline response."""
    if not isinstance(payload, dict) or payload.get("success") is False:
        raise ValueError(f"MEXC rejected kline request: {str(payload)[:250]}")
    data = payload.get("data", payload)
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected MEXC kline body: {str(payload)[:250]}")
    required = ("time", "open", "high", "low", "close")
    if not all(isinstance(data.get(k), list) for k in required):
        raise ValueError(f"Kline response missing one of {required}")
    arrays = [data[k] for k in required]
    volume = data.get("vol", data.get("volume", []))
    amount = data.get("amount", data.get("quoteVolume", []))
    n = min(len(x) for x in arrays)
    rows = []
    for i in range(n):
        try:
            t = int(float(arrays[0][i]))
            o, h, l, c = (float(arrays[j][i]) for j in range(1, 5))
            v = float(volume[i]) if i < len(volume) and volume[i] not in (None, "") else 0.0
            qv = float(amount[i]) if i < len(amount) and amount[i] not in (None, "") else v * c
            if t > 10_000_000_000:
                t //= 1000
            if t > 0 and min(o, h, l, c) > 0 and h >= l:
                rows.append({"time": float(t), "open": o, "high": h, "low": l,
                             "close": c, "volume": v, "quote_volume": max(0.0, qv)})
        except (TypeError, ValueError, IndexError):
            continue
    return rows


def fetch_mexc_5m(
    symbol: str, start_ts: int, end_ts: int, cache_dir: Path,
    session: requests.Session, refresh: bool = False, request_delay: float = 0.11,
) -> tuple[CandleSeries, dict[str, Any]]:
    """Download complete 5m candles in API-safe <=1900-candle windows."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{symbol}_{start_ts}_{end_ts}_5m.csv"
    if cache_path.exists() and not refresh:
        rows = []
        with cache_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    rows.append({k: float(row[k]) for k in
                                 ("time", "open", "high", "low", "close", "volume", "quote_volume")})
                except (KeyError, TypeError, ValueError):
                    continue
        series = CandleSeries.from_rows(rows)
        return series, {"cache": True, "path": str(cache_path), "requests": 0,
                        "quote_volume_estimated": False}

    api_symbol = _mexc_symbol(symbol)
    rows_by_time: dict[int, dict[str, float]] = {}
    cursor = start_ts - (start_ts % BAR_SECONDS)
    calls = 0
    estimated = False
    chunk_seconds = BAR_SECONDS * (MEXC_MAX_CANDLES - 100)
    while cursor <= end_ts:
        chunk_end = min(end_ts, cursor + chunk_seconds)
        params = {"interval": "Min5", "start": int(cursor), "end": int(chunk_end)}
        url = f"{BASE_URL}/{api_symbol}"
        payload = None
        last_error: Exception | None = None
        for attempt in range(7):
            try:
                response = session.get(url, params=params, timeout=30)
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    pause = float(retry_after) if retry_after else min(20.0, 1.0 + attempt * 2.0)
                    time.sleep(pause)
                    continue
                response.raise_for_status()
                payload = response.json()
                break
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                time.sleep(min(15.0, 0.8 * (2 ** attempt)))
        if payload is None:
            raise RuntimeError(f"{symbol}: MEXC request failed at {cursor}: {last_error}")
        parsed = parse_mexc_kline_payload(payload)
        calls += 1
        data_obj = payload.get("data", payload) if isinstance(payload, dict) else {}
        if isinstance(data_obj, dict) and not data_obj.get("amount") and not data_obj.get("quoteVolume"):
            estimated = True
        for row in parsed:
            t = int(row["time"])
            if start_ts <= t < end_ts and t + BAR_SECONDS <= end_ts:
                rows_by_time[t] = row
        cursor = chunk_end + BAR_SECONDS
        if request_delay > 0:
            time.sleep(request_delay)

    rows = [rows_by_time[k] for k in sorted(rows_by_time)]
    if not rows:
        raise RuntimeError(f"{symbol}: no MEXC 5m candles returned in requested date range")
    series = CandleSeries.from_rows(rows)
    with cache_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=("time", "open", "high", "low", "close", "volume", "quote_volume"))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return series, {"cache": False, "path": str(cache_path), "requests": calls,
                    "quote_volume_estimated": estimated}


def aggregate_ohlcv(series: CandleSeries, bars_per_group: int) -> CandleSeries:
    """Aggregate only complete, contiguous, UTC-aligned candles."""
    seconds = BAR_SECONDS * bars_per_group
    output: list[dict[str, float]] = []
    i = 0
    n = len(series)
    while i < n:
        t = int(series.times[i])
        bucket = (t // seconds) * seconds
        expected_first = bucket
        if t != expected_first:
            i += 1
            continue
        if i + bars_per_group > n:
            break
        idxs = range(i, i + bars_per_group)
        expected = [bucket + j * BAR_SECONDS for j in range(bars_per_group)]
        if any(int(series.times[i + j]) != expected[j] for j in range(bars_per_group)):
            i += 1
            continue
        group = list(idxs)
        output.append({"time": float(bucket), "open": float(series.opens[group[0]]),
                       "high": max(float(series.highs[k]) for k in group),
                       "low": min(float(series.lows[k]) for k in group),
                       "close": float(series.closes[group[-1]]),
                       "volume": sum(float(series.volumes[k]) for k in group),
                       "quote_volume": sum(float(series.quote_volumes[k]) for k in group)})
        i += bars_per_group
    return CandleSeries.from_rows(output)


def _last_completed_index(series: CandleSeries, now: int, candle_seconds: int) -> int:
    """Index of latest candle whose close time is <= now."""
    lo, hi = 0, len(series)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(series.times[mid]) + candle_seconds <= now:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def _fmt_ts(ts: float | int | None) -> str:
    if ts is None:
        return ""
    return datetime.fromtimestamp(float(ts), timezone.utc).isoformat(timespec="seconds")


def _metric_set(trades: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [float(t["net_r"]) for t in trades if t.get("net_r") not in (None, "")]
    gross = [float(t["gross_r"]) for t in trades if t.get("gross_r") not in (None, "")]
    positives = sum(x for x in vals if x > 0)
    negatives = -sum(x for x in vals if x < 0)
    equity = peak = max_dd = 0.0
    loss_streak = max_loss_streak = 0
    for value in vals:
        equity += value
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        loss_streak = loss_streak + 1 if value < 0 else 0
        max_loss_streak = max(max_loss_streak, loss_streak)
    return {
        "trades": len(vals),
        "win_rate_pct": round(sum(x > 0 for x in vals) / len(vals) * 100.0, 2) if vals else 0.0,
        "total_gross_r": round(sum(gross), 4),
        "total_net_r": round(sum(vals), 4),
        "avg_net_r": round(statistics.mean(vals), 4) if vals else 0.0,
        "profit_factor": round(positives / negatives, 4) if negatives else (None if positives == 0 else "inf"),
        "max_drawdown_r": round(max_dd, 4),
        "max_losing_streak": max_loss_streak,
        "avg_quality": round(statistics.mean(float(t.get("quality") or 0) for t in trades), 2) if trades else 0.0,
        "long_trades": sum(1 for t in trades if t.get("direction") == LONG),
        "short_trades": sum(1 for t in trades if t.get("direction") == SHORT),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class Replay:
    def __init__(self, datasets: dict[str, CandleSeries], start_ts: int, end_ts: int,
                 scan_bars: int = 3, quote_volume_estimated: bool = False, audit: Any | None = None):
        self.datasets = datasets
        self.start_ts = start_ts
        self.end_ts = end_ts
        self.scan_bars = max(1, int(scan_bars))
        self.quote_volume_estimated = quote_volume_estimated
        self.audit = audit
        self.skipped_low_volume = 0
        self.skipped_no_window = 0
        self.aggregates = {s: {"15m": aggregate_ohlcv(d, 3), "1h": aggregate_ohlcv(d, 12)}
                           for s, d in datasets.items()}
        self.prefix = {s: d.quote_prefix() for s, d in datasets.items()}
        self.active: list[dict[str, Any]] = []
        self.completed: list[dict[str, Any]] = []
        self.all_signals: list[dict[str, Any]] = []
        self.evaluations: list[dict[str, Any]] = []
        self.evaluation_by_id: dict[str, dict[str, Any]] = {}
        self.rejects: Counter[str] = Counter()
        self.scan_count = 0
        self.evaluated_count = 0
        self.batch_count = 0
        self.scan_cursor = 0
        self.cooldown_until: dict[tuple[str, str], int] = {}
        self.sl_lock_until: dict[str, int] = {}
        self.loss_streak = 0
        self.pause_until = 0

    def _ticker(self, symbol: str, index: int, now: int) -> dict[str, Any] | None:
        raw = self.datasets[symbol]
        if index < BARS_PER_DAY or now - int(raw.times[index]) > BAR_SECONDS:
            return None
        quote_prefix = self.prefix[symbol]
        start_i = max(0, index + 1 - BARS_PER_DAY)
        turnover = float(quote_prefix[index + 1] - quote_prefix[start_i])
        old_close = float(raw.closes[index - BARS_PER_DAY])
        close = float(raw.closes[index])
        if old_close <= 0:
            return None
        change = (close / old_close - 1.0) * 100.0
        return {"symbol": symbol, "last_price": close, "turnover_usdt": turnover,
                "change_pct": change, "bid": None, "ask": None,
                "price_source": "MEXC historical futures OHLCV"}

    def _market_context(self, tickers: dict[str, dict[str, Any]]) -> dict[str, Any]:
        changes = sorted(float(t["change_pct"]) for t in tickers.values()
                         if float(t.get("turnover_usdt") or 0) >= config.MIN_24H_TURNOVER_USDT)
        if len(changes) < 5:
            return {}
        return {"median_change": changes[len(changes) // 2],
                "breadth_pct": sum(x > 0 for x in changes) / len(changes) * 100.0}

    def _window(self, symbol: str, now: int) -> tuple[list[dict[str, float]], list[dict[str, float]], list[dict[str, float]], int] | None:
        raw = self.datasets[symbol]
        i5 = _last_completed_index(raw, now, BAR_SECONDS)
        if i5 < 219:
            return None
        a15 = self.aggregates[symbol]["15m"]
        a1h = self.aggregates[symbol]["1h"]
        i15 = _last_completed_index(a15, now, 900)
        i1h = _last_completed_index(a1h, now, 3600)
        if i15 < 219 or i1h < 199:
            return None
        c5 = raw.rows(i5 - 219, i5 + 1)
        c15 = a15.rows(max(0, i15 - 219), i15 + 1)
        c1h = a1h.rows(max(0, i1h - 219), i1h + 1)
        return c5, c15, c1h, i5

    def _close_trade(self, active: dict[str, Any], result: str, price: float, now: int) -> None:
        sig = active["sig"]
        sig["status"] = "closed"
        sig["result"] = result
        sig["closed_at"] = now
        sig["exit_price"] = float(price)
        gross_r = float(r_multiple(sig, result, float(price)))
        risk_pct = abs(float(sig["entry"]) - float(sig.get("sl_initial", sig["sl"]))) / float(sig["entry"]) * 100.0
        # Maker entries/TP exits are free; Taker commission applies only to
        # MARKET entry notional and the remaining size closed by SL/BE.
        record = active["record"]
        from execution_costs import estimated_taker_fee_pct
        target_count = sum(1 for key in ("tp1", "tp2", "tp3") if record.get(key) not in (None, ""))
        fee_pct_paid = estimated_taker_fee_pct(
            record.get("entry_type", "MARKET"), result, int(sig.get("tp_hit", 0)),
            target_count, config.TAKER_FEE_PCT,
        )
        cost_pct = fee_pct_paid + config.ASSUMED_SLIPPAGE_PCT
        cost_r = cost_pct / risk_pct if risk_pct > 0 else 0.0
        record = active["record"]
        record.update({"status": "closed", "result": result, "entry": sig["entry"],
                       "sl": sig.get("sl_initial", sig.get("sl")), "exit_price": price,
                       "entry_time": _fmt_ts(sig.get("activated_at")), "exit_time": _fmt_ts(now),
                       "tp_hit": int(sig.get("tp_hit", 0)), "gross_r": round(gross_r, 6),
                       "cost_r": round(cost_r, 6), "net_r": round(gross_r - cost_r, 6),
                       "risk_pct": round(risk_pct, 6)})
        self.completed.append(record.copy())
        evaluation = self.evaluation_by_id.get(str(record.get("evaluation_id") or ""))
        if evaluation is not None:
            evaluation.update({"trade_status": "closed", "trade_result": result,
                               "gross_r": round(gross_r, 6), "net_r": round(gross_r - cost_r, 6)})
        symbol, direction = record["symbol"], record["direction"]
        self.cooldown_until[(symbol, direction)] = now + config.SIGNAL_COOLDOWN_MINUTES * 60
        if result == "SL":
            self.sl_lock_until[symbol] = now + config.SYMBOL_SL_LOCK_HOURS * 3600
            self.loss_streak += 1
        elif result in ("BE", "TP1", "TP2", "TP3"):
            self.loss_streak = 0
        if self.loss_streak >= config.LOSS_STREAK_PAUSE_COUNT:
            self.pause_until = now + config.LOSS_STREAK_PAUSE_MINUTES * 60
            self.loss_streak = 0

    def _cancel_trade(self, active: dict[str, Any], reason: str, now: int, price: float) -> None:
        active["status"] = "cancelled"
        active["record"].update({"status": "cancelled", "result": reason,
                                 "exit_time": _fmt_ts(now), "exit_price": price,
                                 "gross_r": "", "cost_r": "", "net_r": ""})
        evaluation = self.evaluation_by_id.get(str(active["record"].get("evaluation_id") or ""))
        if evaluation is not None:
            evaluation.update({"trade_status": "cancelled", "trade_result": reason})

    def _advance(self, now: int, candle_time: int) -> None:
        survivors = []
        for active in self.active:
            symbol = active["record"]["symbol"]
            raw = self.datasets[symbol]
            j = bisect.bisect_left(raw.times, candle_time)
            if j >= len(raw) or int(raw.times[j]) != candle_time:
                survivors.append(active)
                continue
            bar = raw.rows(j, j + 1)[0]
            status = active["status"]
            sig = active.get("sig")

            if status == "market_wait":
                if candle_time < active["fill_after"]:
                    survivors.append(active)
                    continue
                fill = float(bar["open"])
                direction = active["record"]["direction"]
                sl = float(active["risk"]["sl"])
                tp1 = float(active["risk"]["tp1"])
                invalid = (direction == LONG and (fill <= sl or fill >= tp1)) or (
                    direction == SHORT and (fill >= sl or fill <= tp1))
                if invalid:
                    self._cancel_trade(active, "MARKET_GAP_SKIP", now, fill)
                    continue
                sig = self._make_sig(active, fill, candle_time)
                active["sig"] = sig
                active["status"] = "open"
                active["record"]["entry"] = fill
                status = "open"

            if status == "pending":
                direction = active["record"]["direction"]
                entry = float(active["risk"]["entry"])
                target = float(active["risk"]["tp1"])
                touched = float(bar["low"]) <= entry if direction == LONG else float(bar["high"]) >= entry
                target_missed = float(bar["high"]) >= target if direction == LONG else float(bar["low"]) <= target
                # The live tracker cancels when TP is reached before it can
                # establish the order of TP-vs-entry within the same OHLC bar.
                if target_missed:
                    self._cancel_trade(active, "LIMIT_CANCELLED_TARGET_MISSED", now, float(bar["close"]))
                    continue
                if touched:
                    sig = self._make_sig(active, entry, candle_time)
                    active["sig"] = sig
                    active["status"] = "open"
                    sl = float(sig["sl"])
                    stop_same_bar = float(bar["low"]) <= sl if direction == LONG else float(bar["high"]) >= sl
                    if stop_same_bar:
                        self._close_trade(active, "SL", sl, now)
                        continue
                    status = "open"
                else:
                    survivors.append(active)
                    continue

            if status == "open" and sig is not None:
                events = evaluate_open_trade(sig, [bar], float(now), step=BAR_SECONDS)
                if sig.get("status") == "closed":
                    self._close_trade(active, str(sig.get("result") or "CLOSED"),
                                      float(sig.get("exit_price") or bar["close"]), now)
                    continue
            survivors.append(active)
        self.active = survivors

    def _make_sig(self, active: dict[str, Any], entry: float, candle_time: int) -> dict[str, Any]:
        risk = active["risk"]
        return {"symbol": active["record"]["symbol"], "direction": active["record"]["direction"],
                "entry": float(entry), "sl": float(risk["sl"]), "sl_initial": float(risk["sl"]),
                "tp1": float(risk["tp1"]), "tp2": risk.get("tp2"), "tp3": risk.get("tp3"),
                "status": "open", "tp_hit": 0, "created_at": float(active["created_at"]),
                "activated_at": float(candle_time), "checked_until": float(candle_time),
                "closed_at": None, "result": None, "exit_price": None}

    def _select_symbol_universe(self, tickers: dict[str, dict[str, Any]]) -> list[str]:
        """No per-scan universe cap: evaluate every symbol with current data."""
        return sorted(tickers, key=lambda s: float(tickers[s].get("turnover_usdt") or 0), reverse=True)

    def _scan(self, now: int, candle_time: int) -> None:
        # Even during a strategy pause, evaluate the market and record all
        # eligible votes. The pause is applied as a selection rejection below.
        self.scan_count += 1
        tickers: dict[str, dict[str, Any]] = {}
        windows: dict[str, tuple[list[dict[str, float]], list[dict[str, float]], list[dict[str, float]], int]] = {}
        for symbol in self.datasets:
            raw = self.datasets[symbol]
            j = bisect.bisect_right(raw.times, candle_time) - 1
            if j < 0 or int(raw.times[j]) != candle_time:
                continue
            ticker = self._ticker(symbol, j, now)
            if ticker is None:
                continue
            try:
                turnover = float(ticker.get("turnover_usdt") or 0.0)
            except (TypeError, ValueError):
                turnover = 0.0
            # The requested research population intentionally excludes very
            # illiquid markets to keep the audit bounded and executable.
            if turnover < config.MIN_24H_TURNOVER_USDT:
                self.rejects["below_turnover_excluded_from_audit"] += 1
                self.skipped_low_volume += 1
                continue
            tickers[symbol] = ticker
            win = self._window(symbol, now)
            if win is not None:
                windows[symbol] = win
            else:
                self.skipped_no_window += 1
                self.rejects["insufficient_history_window"] += 1
        if not tickers:
            return
        market_context = self._market_context(tickers)
        candidates: list[dict[str, Any]] = []
        captured_rows: list[tuple[dict[str, Any], CandleSeries, int]] = []
        for symbol in self._select_symbol_universe(tickers):
            if symbol not in windows:
                continue
            win = windows[symbol]
            c5, c15, c1h, i5 = win
            direction_active = any(x["record"]["symbol"] == symbol for x in self.active)

            def precheck(direction: str, sym: str = symbol, active: bool = direction_active) -> str | None:
                if now < self.pause_until:
                    return "loss_streak_pause"
                if self.sl_lock_until.get(sym, 0) > now:
                    return "sl_locked"
                if active:
                    return "already_active"
                if self.cooldown_until.get((sym, direction), 0) > now:
                    return "cooldown_suppressed"
                return None

            def capture_evaluation(row: dict[str, Any], series: CandleSeries = self.datasets[symbol],
                                   index: int = i5) -> None:
                captured_rows.append((row, series, index))

            candidate, reject, _detail = evaluate_symbol(
                symbol, tickers[symbol], c5, c15, c1h,
                flow_data={}, oi_change=None, precheck=precheck,
                market_context=market_context, symbol_intel=None, now=float(now),
                evaluation_callback=capture_evaluation)
            self.evaluated_count += 1
            if candidate is None:
                self.rejects[str(reject or "unknown_rejection")] += 1
                continue
            candidate["api_symbol"] = _mexc_symbol(symbol)
            candidates.append(candidate)

        ranked = rank_entry_options(candidates)
        selected, _ = select_ranked_options(ranked)
        selected_ids = {str(item.get("evaluation_id") or "") for item in selected}
        for row, _series, _index in captured_rows:
            if str(row.get("evaluation_id") or "") in selected_ids:
                row["selected"] = True
            if row.get("accepted"):
                self.evaluations.append(row)
                self.evaluation_by_id[str(row.get("evaluation_id") or "")] = row
            if self.audit is not None:
                self.audit.record(row, _series, _index)

        if not selected:
            return
        self.batch_count += 1
        for item in selected:
            risk = dict(item["risk"])
            entry_type = str(item.get("entry_type", "MARKET")).upper()
            signal_time = now
            record = {
                "evaluation_id": item.get("evaluation_id", ""),
                "signal_time": _fmt_ts(signal_time), "symbol": item["symbol"],
                "direction": item["direction"], "entry_type": entry_type,
                "status": "pending" if entry_type == "LIMIT" else "market_wait",
                "result": "", "quality": round(float(item.get("quality_score", 0.0)), 4),
                "trend_pct": round(float(item.get("weighted_score", 0.0)), 4),
                **{f"vote_{key.replace(':', '_')}": (value or "") for key, value in (item.get("indicator_votes") or {}).items()},
                "entry": float(risk["entry"]), "sl": float(risk["sl"]),
                "tp1": float(risk["tp1"]), "tp2": risk.get("tp2", ""), "tp3": risk.get("tp3", ""),
                "exit_price": "", "entry_time": "", "exit_time": "", "tp_hit": 0,
                "gross_r": "", "cost_r": "", "net_r": "", "risk_pct": float(risk.get("risk_pct", 0)),
            }
            active = {"record": record, "risk": risk, "created_at": now,
                      "status": "pending" if entry_type == "LIMIT" else "market_wait",
                      "fill_after": candle_time + BAR_SECONDS, "sig": None}
            self.active.append(active)
            self.all_signals.append(record)

    def run(self) -> dict[str, Any]:
        # Use a fixed UTC 5m clock, not the first symbol's timestamps. A gap in
        # one reference symbol must not suppress scans for every other market.
        scan_anchor = self.start_ts - (self.start_ts % BAR_SECONDS)
        for candle_time in range(scan_anchor, self.end_ts, BAR_SECONDS):
            now = candle_time + BAR_SECONDS
            if now < self.start_ts or now > self.end_ts:
                continue
            self._advance(now, candle_time)
            if ((now - scan_anchor) // BAR_SECONDS) % self.scan_bars == 0:
                self._scan(now, candle_time)
        # Open positions at the end of the downloaded interval remain incomplete;
        # they are not silently marked as wins or losses.
        for active in self.active:
            active["record"].update({"status": "incomplete", "result": "BACKTEST_END_OPEN"})
            evaluation = self.evaluation_by_id.get(str(active["record"].get("evaluation_id") or ""))
            if evaluation is not None:
                evaluation.update({"trade_status": "incomplete", "trade_result": "BACKTEST_END_OPEN"})
        done = [x for x in self.completed if x.get("status") == "closed"]
        split_ts = self.start_ts + int((self.end_ts - self.start_ts) * (1.0 - config.OOS_FRACTION))
        is_trades = [x for x in done if datetime.fromisoformat(x["exit_time"]).timestamp() < split_ts]
        oos_trades = [x for x in done if datetime.fromisoformat(x["exit_time"]).timestamp() >= split_ts]
        by_result = dict(Counter(str(x.get("result")) for x in done))
        by_symbol = {s: _metric_set([x for x in done if x["symbol"] == s]) for s in sorted({x["symbol"] for x in done})}
        by_direction = {d: _metric_set([x for x in done if x["direction"] == d]) for d in (LONG, SHORT)}
        summary = {
            "backtest_type": "OHLCV walk-forward replay of pipeline.evaluate_symbol on a fixed UTC 5m scan clock",
            "start_utc": _fmt_ts(self.start_ts), "end_utc": _fmt_ts(self.end_ts),
            "days_requested": round((self.end_ts - self.start_ts) / 86400, 2),
            "scan_cadence_minutes": self.scan_bars * 5,
            "symbols": sorted(self.datasets.keys()),
            "signals_selected": len(self.all_signals), "signal_vote_rows": len(self.evaluations),
            "accepted_evaluation_vote_rows": len(self.evaluations),
            "completed_trades": len(done),
            "cancelled_signals": sum(1 for x in self.all_signals if x.get("status") == "cancelled"),
            "incomplete_signals": sum(1 for x in self.all_signals if x.get("status") == "incomplete"),
            "scans": self.scan_count, "symbol_evaluations": self.evaluated_count,
            "all_eligible_evaluations": (self.audit.evaluation_count if self.audit is not None else self.evaluated_count),
            "below_min_turnover_skipped": self.skipped_low_volume,
            "insufficient_history_window_skipped": self.skipped_no_window,
            "selected_batches": self.batch_count,
            "quality_threshold": config.MIN_QUALITY_SCORE,
            "early_fast_min_pct": config.EARLY_FAST_MIN_PCT,
            "early_htf_max_oppose_pct": config.EARLY_HTF_MAX_OPPOSE_PCT,
            "weighted_direction_min_pct": config.MIN_WEIGHTED_DIRECTION_PCT,
            "direction_mode": "BOTH",
            "symbol_selection": "all selected symbols; no per-scan candidate cap",
            "signal_caps": "no per-scan total, LIMIT, direction, or symbol-count cap; one active setup per symbol",
            "evaluation_population": "all symbols with current 5m candle, sufficient indicator windows, and 24h turnover at or above MIN_24H_TURNOVER_USDT; operational trade locks/pause are recorded as rejection reasons after votes",
            "time_expiry": "removed; no time-based exit for open trades and no time-based expiry for pending LIMIT entries",

            "data_source": "MEXC public futures 5m OHLCV historical API",
            "quote_volume_estimated_for_any_symbol": self.quote_volume_estimated,
            "orderbook_spread_historical": "unavailable; spread set to zero in entry cost gate",
            "historical_flow_oi_news": "unavailable; not fabricated, flow/OI/news inputs omitted",
            "execution_model": "next 5m open for MARKET; conservative OHLC activation for LIMIT; SL wins ambiguous SL/TP bar; max one target per candle; no time-based trade exit or pending-limit expiry",
            "cost_model": f"Maker 0%; Taker {config.TAKER_FEE_PCT:.4f}% on MARKET entry and remaining market exits; assumed round-trip slippage {config.ASSUMED_SLIPPAGE_PCT:.4f}%; no historical spread",
            "metrics": _metric_set(done),
            "in_sample": _metric_set(is_trades), "out_of_sample": _metric_set(oos_trades),
            "oos_split_utc": _fmt_ts(split_ts),
            "by_result": by_result, "by_direction": by_direction, "by_symbol": by_symbol,
            "rejection_counts": dict(self.rejects),
        }
        return summary


def _read_symbols(args: argparse.Namespace) -> list[str]:
    if args.symbols:
        symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    else:
        if not args.symbols_file.exists():
            raise FileNotFoundError(f"Symbols file not found: {args.symbols_file}")
        symbols = [line.strip().upper() for line in args.symbols_file.read_text(encoding="utf-8").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
    symbols = [s for s in dict.fromkeys(symbols) if not config.is_excluded_symbol(s)]
    return symbols[:args.max_symbols] if args.max_symbols > 0 else symbols


def main() -> int:
    parser = argparse.ArgumentParser(description="365-day KCEX Quality V2 OHLCV backtest")
    parser.add_argument("--days", type=int, default=365, help="test window in days (default: 365)")
    parser.add_argument("--symbols", default="", help="comma-separated USDT futures symbols")
    parser.add_argument("--symbols-file", type=Path, default=DEFAULT_SYMBOLS_FILE)
    parser.add_argument("--max-symbols", type=int, default=0, help="0 = all symbols in the symbols file")
    parser.add_argument("--scan-bars", type=int, default=3,
                        help="evaluate every N completed 5m bars; 3=15m (default), 1=5m exact cadence")
    parser.add_argument("--start", default="", help="UTC start date YYYY-MM-DD (default: --days before end)")
    parser.add_argument("--end", default="", help="UTC end date YYYY-MM-DD (default: now)")
    parser.add_argument("--cache-dir", type=Path, default=Path("backtest_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("backtest_365d_results"))
    parser.add_argument("--refresh", action="store_true", help="redownload historical OHLCV even when cached")
    parser.add_argument("--request-delay", type=float, default=0.11)
    parser.add_argument("--min-coverage", type=float, default=98.0,
                        help="minimum fraction of expected 5m bars inside the requested test window (default: 98)")
    parser.add_argument("--cf-sl-atr", type=float, default=1.5,
                        help="counterfactual initial stop distance in 15m ATR units (default: 1.5)")
    parser.add_argument("--cf-tp1-atr", type=float, default=1.0, help="counterfactual TP1 distance in ATR (default: 1)")
    parser.add_argument("--cf-tp2-atr", type=float, default=2.0, help="counterfactual TP2 distance in ATR (default: 2)")
    parser.add_argument("--cf-tp3-atr", type=float, default=3.0, help="counterfactual TP3 distance in ATR (default: 3)")
    args = parser.parse_args()

    if args.days < 30:
        parser.error("--days must be at least 30")
    if args.scan_bars < 1:
        parser.error("--scan-bars must be >= 1")
    end_dt = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1) if args.end else datetime.now(timezone.utc)
    start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc) if args.start else end_dt - timedelta(days=args.days)
    start_ts, end_ts = int(start_dt.timestamp()), int(end_dt.timestamp())
    if end_ts <= start_ts:
        parser.error("--end must be after --start")
    data_start = start_ts - 14 * 86400  # warmup used by the live 220-candle windows
    symbols = _read_symbols(args)
    if not symbols:
        parser.error("No symbols selected")

    print(f"365D BACKTEST | period={_fmt_ts(start_ts)} -> {_fmt_ts(end_ts)}")
    print(f"Symbols requested={len(symbols)} | scan cadence={args.scan_bars * 5}m")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 KCEX-Quality-Backtest/1.0", "Accept": "application/json"})
    datasets: dict[str, CandleSeries] = {}
    coverage: dict[str, Any] = {}
    quote_volume_estimated = False
    for number, symbol in enumerate(symbols, 1):
        try:
            series, info = fetch_mexc_5m(symbol, data_start, end_ts, args.cache_dir,
                                         session, refresh=args.refresh, request_delay=args.request_delay)
            datasets[symbol] = series
            quote_volume_estimated = quote_volume_estimated or bool(info.get("quote_volume_estimated"))
            # Measure the advertised backtest window separately from the
            # indicator pre-roll. Missing pre-roll candles must not dilute the
            # 365-day test-window coverage percentage.
            expected = max(1, (end_ts - start_ts) // BAR_SECONDS)
            core_bars = sum(1 for t in series.times if start_ts <= int(t) < end_ts)
            core_coverage = core_bars / expected * 100.0
            warmup_bars = sum(1 for t in series.times if int(t) < start_ts)
            coverage[symbol] = {
                **info, "bars": len(series), "expected_bars": expected,
                "test_window_bars": core_bars,
                "warmup_bars": warmup_bars,
                "coverage_pct": round(core_coverage, 2),
                "download_coverage_pct_including_warmup": round(
                    len(series) / max(1, (end_ts - data_start) // BAR_SECONDS) * 100.0, 2),
                "first_utc": _fmt_ts(series.times[0]), "last_utc": _fmt_ts(series.times[-1]),
                "gaps": series.gap_count(),
            }
            print(f"[{number}/{len(symbols)}] {symbol}: {core_bars:,}/{expected:,} test bars | "
                  f"{coverage[symbol]['coverage_pct']:.1f}% core coverage | "
                  f"warmup={warmup_bars:,} bars | requests={info['requests']}")
        except Exception as exc:
            coverage[symbol] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[{number}/{len(symbols)}] SKIP {symbol}: {exc}")
    if not datasets:
        print("No historical OHLCV downloaded. Check network access and MEXC contract symbols.", file=sys.stderr)
        return 2

    # Enforce near-complete history. A newly listed coin is not silently allowed
    # to contribute only a few weeks to a purported one-year result.
    eligible: dict[str, CandleSeries] = {}
    for symbol, series in datasets.items():
        expected = max(1, (end_ts - start_ts) // BAR_SECONDS)
        core_bars = sum(1 for t in series.times if start_ts <= int(t) < end_ts)
        coverage_pct = core_bars / expected * 100.0
        # Do not impose a separate 24h first/last-candle gate: it conflicts
        # with the explicit coverage threshold and was excluding every symbol
        # even when the requested 365-day window had >=98% real candles.
        # Missing bars remain missing; Replay joins on timestamps and never
        # synthesizes OHLCV. The report exposes the exact core-window count.
        enough_history = len(series) >= 220 * 12 + 288
        if coverage_pct >= args.min_coverage and enough_history:
            eligible[symbol] = series
        else:
            coverage[symbol]["excluded_from_replay"] = True
            coverage[symbol]["exclusion_reason"] = (
                f"test_window_coverage={coverage_pct:.2f}% (required {args.min_coverage:.2f}%), "
                f"minimum_history={enough_history}"
            )
            print(f"EXCLUDE {symbol}: {coverage[symbol]['exclusion_reason']}")
    datasets = eligible
    if not datasets:
        print("No symbols meet the test-window history requirement. Check core-window coverage and available contracts.", file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from counterfactual_audit import CounterfactualAudit
    audit = CounterfactualAudit(
        args.output_dir, datasets, start_ts, end_ts,
        sl_atr=args.cf_sl_atr,
        tp_atr=(args.cf_tp1_atr, args.cf_tp2_atr, args.cf_tp3_atr),
    )
    replay = Replay(datasets, start_ts, end_ts, scan_bars=args.scan_bars,
                    quote_volume_estimated=quote_volume_estimated, audit=audit)
    try:
        summary = replay.run()
        summary.update(audit.finalize())
    except Exception:
        # Close gzip handles before propagating an interrupted/failed replay.
        audit._eval_fh.close()
        audit._cf_fh.close()
        raise
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    fields = ["evaluation_id", "signal_time", "symbol", "direction", "entry_type", "status", "result", "quality",
              "trend_pct", "entry", "sl", "tp1", "tp2", "tp3", "entry_time", "exit_time",
              "exit_price", "tp_hit", "risk_pct", "gross_r", "cost_r", "net_r"]
    vote_fields = sorted({key for row in replay.all_signals for key in row if key.startswith("vote_")})
    fields.extend(vote_fields)
    _write_csv(args.output_dir / "signals.csv", replay.all_signals, fields)
    _write_csv(args.output_dir / "trades.csv", replay.completed, fields)
    import evaluation_log
    evaluation_log.write_rows(replay.evaluations, args.output_dir / "indicator_votes.csv")
    from indicator_audit import write_indicator_audit
    write_indicator_audit(args.output_dir / "indicator_analysis.csv", replay.completed,
                          gross_key="gross_r")
    _write_csv(args.output_dir / "rejections.csv",
               [{"reason": k, "count": v} for k, v in sorted(replay.rejects.items())], ["reason", "count"])
    with (args.output_dir / "data_coverage.json").open("w", encoding="utf-8") as fh:
        json.dump(coverage, fh, ensure_ascii=False, indent=2)

    m = summary["metrics"]
    report = [
        "KCEX QUALITY V2 — BACKTEST 365 DAYS", "=" * 52,
        f"Period UTC: {summary['start_utc']} to {summary['end_utc']}",
        f"Symbols: {', '.join(summary['symbols'])}",
        f"Scan cadence: every {summary['scan_cadence_minutes']} minutes",
        f"Signals: {summary['signals_selected']} | Closed trades: {m['trades']} | Cancelled: {summary['cancelled_signals']} | Incomplete: {summary['incomplete_signals']}",
        f"All eligible evaluations: {summary.get('all_eligible_evaluations', summary['symbol_evaluations'])} | Counterfactual direction rows: {summary.get('counterfactual_direction_rows', 0)}",
        f"Win rate: {m['win_rate_pct']:.2f}% | Net R: {m['total_net_r']:.4f} | Avg net R: {m['avg_net_r']:.4f}",
        f"Profit factor: {m['profit_factor']} | Max drawdown: {m['max_drawdown_r']:.4f}R | Losing streak: {m['max_losing_streak']}",
        f"In-sample: {summary['in_sample']} ", f"Out-of-sample: {summary['out_of_sample']}",
        "", "IMPORTANT LIMITATIONS:",
        "- Historical MEXC futures OHLCV is used; KCEX/MEXC price basis may differ.",
        "- Historical orderbook spread, funding, open interest, flow and news are not backfilled.",
        "- KCEX fee model: Maker 0%; Taker fee applies only to modeled market executions; slippage is separate.",
        "- Resting LIMIT entries and TP exits are assumed Maker; stop/time exits are assumed Taker on remaining size.",
        "- all_evaluations.csv.gz records every pipeline evaluation for eligible symbols, including rejected candidates; below-turnover and insufficient-history symbols are excluded by design.",
        "- counterfactual_results.csv.gz simulates both LONG and SHORT independently from each evaluation using the fixed ATR ladder in counterfactual_config.json.",
        "- Counterfactual outcomes are gross of fees/slippage, use stop-first handling for ambiguous OHLC bars, and allow at most one partial target per candle.",
        "- If a simulated position remains open at a complete horizon, remaining size is marked to market at that horizon close; if it closed before a later data gap/end, the realized R is retained but that horizon's forward price return is unavailable.",
        "- indicator_edge_analysis.csv compares indicator votes with forward price direction over 1h/4h/24h and with always-long/always-short base rates.",
        "- indicator_stability.csv, indicator_symbol_analysis.csv, filter_effectiveness.csv and context_feature_analysis.csv summarize split, per-symbol and context results.",
        "- Normal-approximation p/q values are diagnostic only because repeated observations overlap and are not independent.",
        "- This is an OHLCV research replay, not an exchange matching-engine simulation.",
        "- Open trades at the end of the period are marked incomplete, never counted as closed results.",
    ]
    (args.output_dir / "report_fa.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nReports saved to: {args.output_dir.resolve()} (including all-evaluation and counterfactual research outputs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
