#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""بک‌تست سه‌ماهه (پیش‌فرض ۹۰ روز) برای ربات KCEX.

این اسکریپت همان منطق واقعی ربات را بازپخش می‌کند:
  * سیگنال‌ها از pipeline.evaluate_symbol (همان شورای رأی‌گیری) می‌آیند؛
  * انتخاب سیگنال‌ها با signal_selection (سقف تعداد، سقف هم‌جهت، لیمیت)؛
  * نتیجه‌ی معامله با tracker.evaluate (TP1/TP2/TP3 ۴۰/۳۰/۳۰ و انتقال SL به ورود
    بعد از TP1؛ بدون خروج زمانی و بدون انقضای زمانی سفارش لیمیت)؛
  * قفل SL، کول‌داون، توقف بعد از باخت پیاپی مثل ربات زنده.

هیچ نگاه‌به‌آینده‌ای وجود ندارد: در هر لحظه‌ی t فقط کندل‌های «بسته‌شده» تا t دیده می‌شود
(مثل ربات زنده که کندل در حال شکل‌گیری را حذف می‌کند). فقط داده‌ی عمومی استفاده
می‌شود؛ هیچ سفارشی ثبت نمی‌شود.

اجرای نمونه:
    python backtest.py                       # ۹۰ روز، همهٔ ارزهای واجد شرایط
    python backtest.py --top 30 --days 90    # حداکثر ۳۰ ارز
    python backtest.py --symbols ETHUSDT,SOLUSDT,XRPUSDT
    python backtest.py --offline             # فقط از کش (بدون اینترنت)
    python backtest.py --synthetic           # تست سلامت با داده‌ی مصنوعی

تنظیمات استراتژی (آستانه‌ها) همان متغیرهای محیطی ربات هستند، مثلاً:
    MIN_WEIGHTED_DIRECTION_PCT=60 python backtest.py
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import config
import tracker
from analysis_engine import LONG, SHORT
from pipeline import evaluate_symbol
from signal_selection import rank_entry_options, select_ranked_options

STEP5 = 300
WARMUP_DAYS = 12          # برای ۲۲۰ کندل ۱ساعته + ۴ساعته‌ی ساخته‌شده از آن
MIN_CANDLES = 80          # مثل کلاینت زنده

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------
# داده
# ----------------------------------------------------------------------------
def resample(rows: list[dict[str, float]], seconds: int) -> list[dict[str, float]]:
    """ساخت کندل بزرگ‌تر از کندل ۵دقیقه‌ای (UTC، هم‌تراز با صرافی)."""
    out: list[dict[str, float]] = []
    cur: dict[str, float] | None = None
    cur_key: int | None = None
    for r in rows:
        key = int(r["time"] // seconds) * seconds
        if key != cur_key:
            if cur is not None:
                out.append(cur)
            cur = {"time": float(key), "open": r["open"], "high": r["high"], "low": r["low"],
                   "close": r["close"], "volume": r["volume"]}
            cur_key = key
        else:
            assert cur is not None
            if r["high"] > cur["high"]:
                cur["high"] = r["high"]
            if r["low"] < cur["low"]:
                cur["low"] = r["low"]
            cur["close"] = r["close"]
            cur["volume"] += r["volume"]
    if cur is not None:
        out.append(cur)
    return out


class SymbolData:
    """همه‌ی کندل‌های یک نماد + نمای «فقط بسته‌شده‌ها» در هر لحظه."""

    def __init__(self, symbol: str, rows5: list[dict[str, float]], turnover: float) -> None:
        self.symbol = symbol
        self.turnover = float(turnover)
        self.c5 = rows5
        self.t5 = [r["time"] for r in rows5]
        self.c15 = resample(rows5, 900)
        self.t15 = [r["time"] for r in self.c15]
        self.c1h = resample(rows5, 3600)
        self.t1h = [r["time"] for r in self.c1h]

    def view(self, t: float, limit: int):
        i5 = bisect.bisect_left(self.t5, t)                 # کندل‌هایی که قبل از t باز شده‌اند
        k15 = bisect.bisect_right(self.t15, t - 900)        # کندل ۱۵م که تا t بسته شده
        k1h = bisect.bisect_right(self.t1h, t - 3600)
        return (self.c5[max(0, i5 - limit):i5],
                self.c15[max(0, k15 - limit):k15],
                self.c1h[max(0, k1h - limit):k1h], i5)

    def ticker_at(self, i5: int) -> dict[str, Any]:
        price = self.c5[i5 - 1]["close"]
        change = None
        if i5 - 1 - 288 >= 0 and self.c5[i5 - 1 - 288]["close"] > 0:
            change = (price / self.c5[i5 - 1 - 288]["close"] - 1.0) * 100.0
        return {
            "symbol": self.symbol, "last_price": price, "change_pct": change,
            # گردش مالی ۲۴ساعته‌ی تاریخی از API عمومی در دسترس نیست؛ مقدار امروز ثابت فرض می‌شود.
            "turnover_usdt": self.turnover,
            "bid": None, "ask": None, "funding_rate": None, "open_interest": None,
        }


def _clean_rows(rows: list[dict[str, float]], now: float) -> list[dict[str, float]]:
    got: dict[float, dict[str, float]] = {}
    for r in rows:
        try:
            if not all(math.isfinite(float(r[k])) for k in ("time", "open", "high", "low", "close")):
                continue
            if float(r["close"]) <= 0 or float(r["high"]) <= 0 or float(r["low"]) <= 0:
                continue
            if float(r["time"]) + STEP5 > now:            # کندل ناقص
                continue
            got[float(r["time"])] = {
                "time": float(r["time"]), "open": float(r["open"]), "high": float(r["high"]),
                "low": float(r["low"]), "close": float(r["close"]),
                "volume": float(r.get("volume", 0.0) or 0.0),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return [got[k] for k in sorted(got)]


def fetch_symbol(client: Any, symbol: str, start: int, end: int, cache_dir: str,
                 offline: bool = False) -> list[dict[str, float]]:
    """دانلود کندل ۵دقیقه‌ای با کش دیسکی؛ اجرای مجدد فقط بخش جاافتاده را می‌گیرد."""
    path = os.path.join(cache_dir, f"{symbol}_5m.pkl")
    cached: list[dict[str, float]] = []
    if os.path.exists(path):
        try:
            with open(path, "rb") as fh:
                cached = pickle.load(fh)
        except Exception:
            cached = []
    have_start = cached[0]["time"] if cached else None
    have_end = cached[-1]["time"] if cached else None
    covered = bool(cached) and have_start <= start + 3600 and have_end >= end - 3 * 3600
    if offline or covered:
        return [r for r in cached if start <= r["time"] <= end]

    fetch_from = start
    if cached and have_start <= start + 3600:
        fetch_from = int(have_end) - STEP5                 # فقط ادامه‌ی جاافتاده
    last_exc: Exception | None = None
    rows: list[dict[str, float]] = []
    for attempt in range(3):
        try:
            rows = client.get_klines_range(symbol, "Min5", int(fetch_from), int(end))
            break
        except Exception as exc:                            # noqa: BLE001
            last_exc = exc
            time.sleep(2 + 3 * attempt)
    else:
        if not cached:
            raise RuntimeError(f"{symbol}: {type(last_exc).__name__}: {str(last_exc)[:200]}")
    merged = _clean_rows(list(cached) + list(rows), time.time())
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(merged, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return [r for r in merged if start <= r["time"] <= end]


def pick_universe(client: Any, top: int, min_turnover: float) -> list[tuple[str, float]]:
    from kcex_compat_client import normalize_ticker
    rows: dict[str, float] = {}
    for raw in client.get_tickers():
        tk = normalize_ticker(raw)
        if not tk:
            continue
        sym, turnover = tk["symbol"], tk.get("turnover_usdt")
        if not sym.endswith("USDT") or turnover is None or turnover < min_turnover:
            continue
        if config.is_excluded_symbol(sym):
            continue
        rows[sym] = max(rows.get(sym, 0.0), float(turnover))
    ordered = sorted(rows.items(), key=lambda kv: kv[1], reverse=True)
    return ordered[:top] if top > 0 else ordered


def make_synthetic(symbol: str, start: int, end: int, seed: int) -> list[dict[str, float]]:
    """داده‌ی مصنوعی با رژیم‌های روند/رنج برای تست سلامت کد (نه برای ارزیابی استراتژی)."""
    rng = random.Random(seed)
    price = rng.uniform(0.5, 300.0)
    drift, left = 0.0, 0
    rows = []
    t = (start // STEP5) * STEP5
    while t < end:
        if left <= 0:
            drift = rng.choice([-1, 0, 0, 1]) * rng.uniform(0.00005, 0.0004)
            left = rng.randint(200, 900)
        left -= 1
        vol = 0.0014 * (1.8 if rng.random() < 0.03 else 1.0)
        o = price
        c = max(1e-6, o * (1.0 + drift + rng.gauss(0, vol)))
        hi = max(o, c) * (1.0 + abs(rng.gauss(0, vol / 2)))
        lo = min(o, c) * (1.0 - abs(rng.gauss(0, vol / 2)))
        rows.append({"time": float(t), "open": o, "high": hi, "low": lo, "close": c,
                     "volume": rng.lognormvariate(10, 0.6)})
        price = c
        t += STEP5
    return rows


# ----------------------------------------------------------------------------
# تولید سیگنال‌ها (بخش سنگین؛ موازی بر اساس نماد)
# ----------------------------------------------------------------------------
def _code_fingerprint() -> str:
    h = hashlib.sha256()
    for name in ("pipeline.py", "council.py", "indicators.py", "analysis_engine.py",
                 "entry_planner.py", "trend_filters.py", "backtest.py"):
        try:
            with open(os.path.join(HERE, name), "rb") as fh:
                h.update(fh.read())
        except OSError:
            pass
    def _stable(v: Any) -> str:
        if isinstance(v, (set, frozenset)):          # ترتیب set بین اجراها ثابت نیست
            v = sorted(v)
        return repr(v)

    cfg = {k: _stable(getattr(config, k)) for k in sorted(dir(config))
           if k.isupper() and "TOKEN" not in k and "CHAT" not in k}
    h.update(json.dumps(cfg, sort_keys=True).encode())
    return h.hexdigest()[:12]


def _slim(cand: dict[str, Any], t: float) -> dict[str, Any]:
    support = cand.get("support") or {}
    return {
        "t": t, "symbol": cand["symbol"], "direction": cand["direction"],
        "entry_type": cand.get("entry_type", "MARKET"), "risk": cand["risk"],
        "entry_options": [
            {"entry_type": o["entry_type"], "risk": o["risk"],
             "quality_score": o.get("quality_score", 0.0), "distance_atr": o.get("distance_atr", 0.0)}
            for o in (cand.get("entry_options") or [])
        ],
        "quality_score": cand.get("quality_score", 0.0),
        "master_vote": {"consensus_pct": float((cand.get("master_vote") or {}).get("consensus_pct", 0.0))},
        "ticker": {"turnover_usdt": float((cand.get("ticker") or {}).get("turnover_usdt") or 0.0),
                    "last_price": float((cand.get("ticker") or {}).get("last_price") or 0.0)},
        "support": {k: support.get(k) for k in ("agree_pct", "oppose_pct", "active")},
        "signal_reasons": list(cand.get("signal_reasons") or [])[:6],
        "indicator_votes": dict(cand.get("indicator_votes") or {}),
        "weighted_score": cand.get("weighted_score"),
        "atr_pct": (cand.get("metrics") or {}).get("atr_pct"),
    }


def scan_symbol(job: dict[str, Any]) -> dict[str, Any]:
    """همه‌ی گام‌های زمانی یک نماد را با pipeline.evaluate_symbol می‌سنجد."""
    symbol = job["symbol"]
    cpath = os.path.join(job["cache_dir"], f"cands_{symbol}_{job['key']}.pkl")
    if os.path.exists(cpath):
        try:
            with open(cpath, "rb") as fh:
                res = pickle.load(fh)
            res["from_cache"] = True
            return res
        except Exception:
            pass
    rows = job["rows"]
    if rows is None:
        with open(os.path.join(job["cache_dir"], f"{symbol}_5m.pkl"), "rb") as fh:
            rows = pickle.load(fh)
    data = SymbolData(symbol, rows, job["turnover"])
    limit = int(config.KLINE_LIMIT)
    out: list[dict[str, Any]] = []
    rejects: Counter = Counter()
    evaluated = 0
    t = float(job["t_start"])
    t_end, step = float(job["t_end"]), float(job["step"])
    started = time.time()
    while t <= t_end:
        c5, c15, c1h, i5 = data.view(t, limit)
        if len(c5) < MIN_CANDLES or len(c15) < MIN_CANDLES or len(c1h) < MIN_CANDLES:
            rejects["no_history"] += 1
            t += step
            continue
        ticker = data.ticker_at(i5)
        try:
            cand, reason, _detail = evaluate_symbol(
                symbol, ticker, c5, c15, c1h, {}, None,
                precheck=None, market_context=None, symbol_intel=None, now=t,
            )
        except Exception as exc:                            # noqa: BLE001
            rejects[f"error:{type(exc).__name__}"] += 1
            t += step
            continue
        evaluated += 1
        if cand is None:
            rejects[str(reason)] += 1
        else:
            out.append(_slim(cand, t))
        t += step
    res = {"symbol": symbol, "cands": out, "rejects": dict(rejects), "evaluated": evaluated,
           "seconds": time.time() - started, "from_cache": False}
    try:
        with open(cpath, "wb") as fh:
            pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except OSError:
        pass
    return res


# ----------------------------------------------------------------------------
# شبیه‌سازی معامله (همان tracker.evaluate)
# ----------------------------------------------------------------------------
def simulate_trade(item: dict[str, Any], t: float, data: SymbolData,
                   fee_pct: float, slip_pct: float, data_end: float) -> dict[str, Any] | None:
    risk, direction = item["risk"], item["direction"]
    entry_type = str(item.get("entry_type", "MARKET")).upper()
    entry, stop = float(risk["entry"]), float(risk["sl"])
    sig: dict[str, Any] = {
        "symbol": item["symbol"], "direction": direction, "entry_type": entry_type,
        "entry": entry, "sl": stop, "sl_initial": stop, "tp_hit": 0,
        "status": tracker.PENDING if entry_type == "LIMIT" else tracker.OPEN,
        "created_at": float(t), "activated_at": None, "checked_until": float(t),
    }
    for i in (1, 2, 3):
        if risk.get(f"tp{i}") not in (None, ""):
            sig[f"tp{i}"] = float(risk[f"tp{i}"])
    targets = tracker.target_prices(sig, direction)
    if not targets or (direction == LONG and stop >= entry) or (direction == SHORT and stop <= entry):
        return None

    base = {
        "signal_time": t, "symbol": item["symbol"], "direction": direction, "entry_type": entry_type,
        "entry": entry, "sl": stop, "tp1": targets[0],
        "tp2": targets[1] if len(targets) > 1 else "", "tp3": targets[2] if len(targets) > 2 else "",
        "risk_pct": abs(entry - stop) / entry * 100.0,
        "quality": float(item.get("quality_score", 0.0)),
        "trend_pct": float((item.get("master_vote") or {}).get("consensus_pct", 0.0)),
        "support_agree": (item.get("support") or {}).get("agree_pct"),
        **{f"vote_{key.replace(':', '_')}": (value or "") for key, value in (item.get("indicator_votes") or {}).items()},
    }
    i0 = bisect.bisect_left(data.t5, t)
    c5 = data.c5

    activated_at = float(t)
    activation_stop = False
    if entry_type == "LIMIT":
        activated_at_opt: float | None = None
        cancel_reason = None
        j = i0
        while j < len(c5):
            c = c5[j]
            hi, lo = c["high"], c["low"]
            touched = lo <= entry if direction == LONG else hi >= entry
            missed = hi >= targets[0] if direction == LONG else lo <= targets[0]
            if missed:                                       # مثل tracker: ابتدا لغو محافظه‌کارانه
                cancel_reason = "LIMIT_CANCELLED_TARGET_MISSED"
                break
            if touched:
                activated_at_opt = float(c["time"])
                activation_stop = (lo <= stop) if direction == LONG else (hi >= stop)
                break
            j += 1
        if activated_at_opt is None:
            if cancel_reason is None:
                return {**base, "result": "INCOMPLETE", "status": "incomplete", "tp_hit": 0,
                        "r_gross": 0.0, "cost_r": 0.0, "r_net": 0.0,
                        "entry_time": "", "exit_time": data_end, "exit_price": ""}
            end_t = float(c5[j]["time"]) if j < len(c5) else data_end
            return {**base, "result": cancel_reason, "status": "cancelled", "tp_hit": 0,
                    "r_gross": 0.0, "cost_r": 0.0, "r_net": 0.0,
                    "entry_time": "", "exit_time": end_t, "exit_price": ""}
        activated_at = activated_at_opt

    sig["status"] = tracker.OPEN
    sig["activated_at"] = activated_at
    sig["checked_until"] = activated_at
    window_end = data_end + STEP5

    if activation_stop:
        sig["status"], sig["result"], sig["exit_price"] = tracker.CLOSED, "SL", stop
        exit_time = activated_at + STEP5
        result, exit_price = "SL", stop
    else:
        a = bisect.bisect_left(data.t5, activated_at)
        b = bisect.bisect_left(data.t5, window_end)
        window = c5[a:b]
        if not window:
            return {**base, "result": "INCOMPLETE", "status": "incomplete", "tp_hit": 0,
                    "r_gross": 0.0, "cost_r": 0.0, "r_net": 0.0,
                    "entry_time": activated_at, "exit_time": data_end, "exit_price": ""}
        events = tracker.evaluate(sig, window, window_end, STEP5)
        if sig.get("status") == tracker.CLOSED:
            result = str(sig["result"])
            exit_price = float(sig["exit_price"])
            exit_time = (float(events[-1][2]) + STEP5) if events else window_end
        else:
            return {**base, "result": "INCOMPLETE", "status": "incomplete", "tp_hit": int(sig.get("tp_hit", 0)),
                    "r_gross": 0.0, "cost_r": 0.0, "r_net": 0.0,
                    "entry_time": activated_at, "exit_time": data_end, "exit_price": ""}

    r_gross = tracker.r_multiple(sig, result, exit_price)
    risk_pct = base["risk_pct"]
    # KCEX futures: Maker 0%, Taker config/default 0.01% (per executed notional).
    # Resting LIMIT entries and TP limit exits are modeled as Maker; MARKET entries,
    # SL/BE remainder closes are modeled as Taker. Slippage remains a
    # separate round-trip assumption and is not mislabeled as exchange commission.
    from execution_costs import estimated_taker_fee_pct
    fee_paid_pct = estimated_taker_fee_pct(
        entry_type, result, int(sig.get("tp_hit", 0)), len(targets), fee_pct
    )
    cost_r = (fee_paid_pct + slip_pct) / risk_pct if risk_pct > 0 else 0.0
    return {**base, "result": result, "status": "closed", "tp_hit": int(sig.get("tp_hit", 0)),
            "r_gross": r_gross, "cost_r": cost_r, "r_net": r_gross - cost_r,
            "entry_time": activated_at, "exit_time": exit_time, "exit_price": exit_price}


# ----------------------------------------------------------------------------
# معکوس‌سازی خروجی نهایی (همان تابع bot.reverse_final_signal_output)
# فقط برای آزمایش خلاف‌واقع؛ منطق تولید/انتخاب کاندیدها دست‌نخورده می‌ماند.
# ----------------------------------------------------------------------------
def reverse_selected_output(item: dict[str, Any]) -> dict[str, Any]:
    out = dict(item)
    risk = dict(item.get("risk") or {})
    old_entry = float(risk["entry"])
    old_stop = float(risk["sl"])
    old_direction = str(item["direction"]).upper()
    new_direction = SHORT if old_direction == LONG else LONG
    entry_type = str(item.get("entry_type", "MARKET")).upper()
    new_entry = old_entry
    if entry_type == "LIMIT":
        market_price = float((item.get("ticker") or {}).get("last_price") or 0.0)
        if market_price > 0:
            mirrored = 2.0 * market_price - old_entry
            if mirrored > 0:
                new_entry = mirrored
    stop_distance = abs(old_entry - old_stop)
    risk["entry"] = new_entry
    risk["sl"] = new_entry + stop_distance if new_direction == SHORT else new_entry - stop_distance
    risk["risk_pct"] = stop_distance / new_entry * 100.0
    for index in (1, 2, 3):
        key = f"tp{index}"
        if risk.get(key) in (None, ""):
            break
        distance = abs(float(risk[key]) - old_entry)
        risk[key] = new_entry - distance if new_direction == SHORT else new_entry + distance
        if risk[key] <= 0:
            raise ValueError(f"reversed {key} is not a valid positive price")
    out["analysis_direction"] = old_direction
    out["direction"] = new_direction
    out["risk"] = risk
    return out


# ----------------------------------------------------------------------------
# بازپخش ترتیبی (محدودیت‌های مدیریت ریسک ربات)
# ----------------------------------------------------------------------------
def replay(cands: list[dict[str, Any]], datas: dict[str, SymbolData],
           fee_pct: float, slip_pct: float, data_end: float,
           reverse_output: bool = False) -> tuple[list[dict[str, Any]], Counter]:
    by_t: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        by_t[c["t"]].append(c)

    cooldown_s = max(0, int(config.SIGNAL_COOLDOWN_MINUTES)) * 60.0
    lock_s = float(config.SYMBOL_SL_LOCK_HOURS) * 3600.0

    trades: list[dict[str, Any]] = []
    notes: Counter = Counter()
    sent_at: dict[tuple[str, str], float] = {}
    sl_lock: dict[str, float] = {}
    live: list[dict[str, Any]] = []        # معاملات باز/در انتظار (با exit_time شناخته‌شده)
    exits_pending: list[dict[str, Any]] = []
    loss_streak = 0
    pause_until = 0.0

    def process_exits(now: float) -> None:
        nonlocal loss_streak, pause_until
        exits_pending.sort(key=lambda x: x["exit_time"])
        while exits_pending and exits_pending[0]["exit_time"] <= now:
            tr = exits_pending.pop(0)
            if tr["status"] != "closed":
                continue
            res = tr["result"]
            if res == "SL":
                loss_streak += 1
                sl_lock[tr["symbol"]] = tr["exit_time"] + lock_s
            elif res == "BE" or res.startswith("TP") or (res == "TIME_EXIT" and tr["tp_hit"] >= 1):
                loss_streak = 0
            if loss_streak >= int(config.LOSS_STREAK_PAUSE_COUNT):
                pause_until = tr["exit_time"] + int(config.LOSS_STREAK_PAUSE_MINUTES) * 60.0
                loss_streak = 0

    for t in sorted(by_t):
        process_exits(t)
        live = [x for x in live if x["exit_time"] > t]
        if t < pause_until:
            notes["scans_skipped_loss_pause"] += 1
            continue
        usable = []
        for c in by_t[t]:
            sym, d = c["symbol"], c["direction"]
            if t < sl_lock.get(sym, 0.0):
                notes["sl_locked"] += 1
                continue
            open_same = any(x["symbol"] == sym for x in live)
            if open_same or (t - sent_at.get((sym, d), -1e18)) < cooldown_s:
                notes["cooldown_suppressed"] += 1
                continue
            usable.append(c)
        if not usable:
            continue
        ranked = rank_entry_options(usable)
        chosen, _ = select_ranked_options(ranked)
        for selected in chosen:
            # Cooldown/selection remain based on the original analytical direction.
            # Only after selection do we mirror the final delivered signal, matching bot.py.
            item = reverse_selected_output(selected) if reverse_output else selected
            tr = simulate_trade(item, t, datas[item["symbol"]], fee_pct, slip_pct, data_end)
            if tr is None:
                notes["invalid_levels"] += 1
                continue
            sent_at[(item["symbol"], item["direction"])] = t
            trades.append(tr)
            live.append(tr)
            exits_pending.append(tr)

    return trades, notes


# ----------------------------------------------------------------------------
# آمار و گزارش
# ----------------------------------------------------------------------------
def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def summarize(trades: list[dict[str, Any]]) -> dict[str, Any]:
    closed = sorted((x for x in trades if x["status"] == "closed"), key=lambda x: x["exit_time"])
    cancelled = [x for x in trades if x["status"] == "cancelled"]
    incomplete = [x for x in trades if x["status"] == "incomplete"]
    n = len(closed)
    out: dict[str, Any] = {
        "signals": len(trades), "filled": n, "cancelled_limits": len(cancelled),
        "incomplete": len(incomplete),
    }
    if n == 0:
        return out
    rn = [x["r_net"] for x in closed]
    rg = [x["r_gross"] for x in closed]
    wins = [x for x in rn if x > 0]
    losses = [x for x in rn if x <= 0]
    gp, gl = sum(wins), -sum(losses)
    cum = peak = max_dd = 0.0
    streak = max_streak = 0
    equity = []
    for x in closed:
        cum += x["r_net"]
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
        streak = streak + 1 if x["r_net"] <= 0 else 0
        max_streak = max(max_streak, streak)
        equity.append((x["exit_time"], cum))
    res_count = Counter(x["result"] for x in closed)
    out.update({
        "win_rate_pct": len(wins) / n * 100.0,
        "tp1_reached_pct": sum(1 for x in closed if x["tp_hit"] >= 1) / n * 100.0,
        "tp2_reached_pct": sum(1 for x in closed if x["tp_hit"] >= 2) / n * 100.0,
        "tp3_reached_pct": sum(1 for x in closed if x["tp_hit"] >= 3) / n * 100.0,
        "sl_pct": res_count.get("SL", 0) / n * 100.0,
        "results": dict(res_count),
        "avg_r_net": sum(rn) / n, "avg_r_gross": sum(rg) / n,
        "total_r_net": sum(rn), "total_r_gross": sum(rg),
        "avg_win_r": (gp / len(wins)) if wins else 0.0,
        "avg_loss_r": (-gl / len(losses)) if losses else 0.0,
        "profit_factor": (gp / gl) if gl > 0 else float("inf"),
        "max_drawdown_r": max_dd, "max_losing_streak": max_streak,
        "avg_hours_held": sum((x["exit_time"] - x["entry_time"]) for x in closed) / n / 3600.0,
        "avg_cost_r": sum(x["cost_r"] for x in closed) / n,
        "equity": equity,
    })
    return out


def group_table(closed: list[dict[str, Any]], keyfn) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in closed:
        groups[keyfn(x)].append(x)
    rows = []
    for k, xs in groups.items():
        n = len(xs)
        rn = [x["r_net"] for x in xs]
        rows.append({"key": k, "n": n, "win_pct": sum(1 for v in rn if v > 0) / n * 100.0,
                     "avg_r": sum(rn) / n, "total_r": sum(rn)})
    return rows


def build_report(args: argparse.Namespace, summary: dict[str, Any], trades: list[dict[str, Any]],
                 notes: Counter, rejects: Counter, t_start: float, t_end: float,
                 symbols: list[str], evaluated: int) -> str:
    L: list[str] = []
    add = L.append
    closed = [x for x in trades if x["status"] == "closed"]
    add("═══════════ گزارش بک‌تست ربات KCEX ═══════════")
    add(f"بازه‌ی سیگنال‌دهی: {_fmt_ts(t_start)} تا {_fmt_ts(t_end)} (UTC) | {args.days} روز")
    add(f"ارزها ({len(symbols)}): {', '.join(s[:-4] for s in symbols)}")
    add(f"گام اسکن: {args.step_min} دقیقه | اسکن آزاد و هم‌پوشان | بدون سقف سیگنال در هر اسکن")
    add(f"هزینه‌ها: Maker=0%؛ Taker={args.fee_pct}% فقط روی حجم اجرای تیکر + لغزش مفروض {args.slip_pct}% (جدا از کارمزد)")
    add(f"تعداد ارزیابی‌ها (ارز×زمان): {evaluated:,}")
    add("")
    add(f"سیگنال صادرشده: {summary['signals']} | معامله‌ی واردشده: {summary['filled']} | "
        f"لیمیت لغوشده: {summary['cancelled_limits']} | ناتمام: {summary['incomplete']}")
    if summary["filled"] == 0:
        add("\nهیچ معامله‌ای ثبت نشد. آستانه‌ها یا بازه/ارزها را بررسی کنید و جدول دلایل رد را ببینید.")
    else:
        s = summary
        pf = "∞" if math.isinf(s["profit_factor"]) else f"{s['profit_factor']:.2f}"
        add("")
        add("── نتیجه‌ی کلی ──")
        add(f"نرخ برد (R خالص > 0): {s['win_rate_pct']:.1f}%")
        add(f"رسیدن به TP1: {s['tp1_reached_pct']:.1f}% | TP2: {s['tp2_reached_pct']:.1f}% | "
            f"TP3: {s['tp3_reached_pct']:.1f}% | حد ضرر کامل: {s['sl_pct']:.1f}%")
        add(f"میانگین R خالص هر معامله (امید ریاضی): {s['avg_r_net']:+.3f}R  (قبل از هزینه {s['avg_r_gross']:+.3f}R)")
        add(f"مجموع R خالص: {s['total_r_net']:+.1f}R | ضریب سود: {pf}")
        add(f"میانگین برد: {s['avg_win_r']:+.2f}R | میانگین باخت: {s['avg_loss_r']:+.2f}R")
        add(f"بیشترین افت سرمایه: {s['max_drawdown_r']:.1f}R | بیشترین باخت پیاپی: {s['max_losing_streak']}")
        add(f"میانگین مدت نگهداری: {s['avg_hours_held']:.2f} ساعت | میانگین هزینه: {s['avg_cost_r']:.3f}R")
        risk = args.risk_pct
        add(f"اگر در هر معامله {risk:g}% سرمایه ریسک می‌شد (بدون مرکب): بازده ≈ {s['total_r_net'] * risk:+.1f}%")
        add("نتایج پایانی: " + " | ".join(f"{k}={v}" for k, v in sorted(s["results"].items())))

        def table(title: str, rows: list[dict[str, Any]], limit: int | None = None, reverse: bool = False,
                  sort_key: str = "key") -> None:
            add("")
            add(f"── {title} ──")
            rows = sorted(rows, key=lambda r: r[sort_key], reverse=reverse)
            for r in (rows[:limit] if limit else rows):
                add(f"{str(r['key']):<14} n={r['n']:<4} برد={r['win_pct']:5.1f}%  میانگین={r['avg_r']:+.2f}R  مجموع={r['total_r']:+.1f}R")

        table("به تفکیک جهت", group_table(closed, lambda x: x["direction"]))
        table("به تفکیک نوع ورود", group_table(closed, lambda x: x["entry_type"]))
        table("به تفکیک ماه (زمان خروج)", group_table(
            closed, lambda x: datetime.fromtimestamp(x["exit_time"], tz=timezone.utc).strftime("%Y-%m")))
        table("به تفکیک هفته", group_table(
            closed, lambda x: datetime.fromtimestamp(x["exit_time"], tz=timezone.utc).strftime("%G-W%V")))
        table("به تفکیک قدرت اجماع روند", group_table(
            closed, lambda x: "<60%" if x["trend_pct"] < 60 else ("60-70%" if x["trend_pct"] < 70 else "70%+")))
        sym_rows = group_table(closed, lambda x: x["symbol"][:-4])
        table("بهترین ارزها (مجموع R)", sym_rows, limit=8, reverse=True, sort_key="total_r")
        table("بدترین ارزها (مجموع R)", sym_rows, limit=8, reverse=False, sort_key="total_r")

        half = (t_start + t_end) / 2.0
        a = [x for x in closed if x["signal_time"] < half]
        b = [x for x in closed if x["signal_time"] >= half]
        add("")
        add("── ثبات: نیمه‌ی اول در برابر نیمه‌ی دوم بازه ──")
        for name, xs in (("نیمه‌ی اول", a), ("نیمه‌ی دوم", b)):
            if xs:
                add(f"{name}: n={len(xs)} برد={sum(1 for x in xs if x['r_net'] > 0) / len(xs) * 100:.1f}% "
                    f"میانگین={sum(x['r_net'] for x in xs) / len(xs):+.3f}R مجموع={sum(x['r_net'] for x in xs):+.1f}R")

    add("")
    add("── چرا سیگنال صادر نشد؟ (بیشترین دلایل رد) ──")
    total_rej = sum(rejects.values()) or 1
    for k, v in rejects.most_common(10):
        add(f"{k:<28} {v:>8,}  ({v / total_rej * 100:4.1f}%)")
    if notes:
        add("")
        add("── اثر محدودیت‌های مدیریت ریسک ──")
        for k, v in notes.most_common():
            add(f"{k:<32} {v:>8,}")
    add("")
    add("── محدودیت‌های این بک‌تست (حتماً بخوانید) ──")
    add("• داده‌ی جریان سفارش، دفتر سفارش، فاندینگ، OI و اخبار تاریخی در دسترس نیست؛ «درصد تأییدیه‌ها» فقط")
    add("  با مولفه‌های قابل‌محاسبه از کندل ساخته می‌شود. رأی‌های روند (که جهت را تعیین می‌کنند) کامل‌اند.")
    add("• ارزها از لیست پرحجم‌های «امروز» انتخاب شده‌اند و حجم ۲۴ساعته‌ی امروز ثابت فرض شده (سوگیری بقا).")
    add("• اگر KCEX در دسترس نباشد داده از MEXC می‌آید و کاملاً با KCEX یکی نیست؛ اسپرد صفر فرض شده است.")
    add("• ترتیب لمس TP/SL داخل یک کندل ۵دقیقه‌ای نامعلوم است؛ مثل ربات، SL مقدم و حداکثر یک TP در هر کندل.")
    add("• نتیجه‌ی گذشته تضمین آینده نیست. قبل از پول واقعی، چند هفته حالت مشاهده‌ای را هم بسنجید.")
    return "\n".join(L)


def telegram_summary(summary: dict[str, Any], args: argparse.Namespace, n_symbols: int) -> str:
    if summary.get("filled", 0) == 0:
        return f"📊 بک‌تست {args.days} روزه: هیچ معامله‌ای ثبت نشد."
    pf = "∞" if math.isinf(summary["profit_factor"]) else f"{summary['profit_factor']:.2f}"
    return "\n".join([
        f"📊 بک‌تست {args.days} روز اخیر · {n_symbols} ارز · اسکن آزاد و بدون سقف سیگنال",
        f"معاملات: {summary['filled']} | نرخ برد: {summary['win_rate_pct']:.1f}%",
        f"TP1: {summary['tp1_reached_pct']:.0f}% | TP3: {summary['tp3_reached_pct']:.0f}% | SL: {summary['sl_pct']:.0f}%",
        f"امید ریاضی: {summary['avg_r_net']:+.3f}R | مجموع: {summary['total_r_net']:+.1f}R | PF: {pf}",
        f"بیشترین افت: {summary['max_drawdown_r']:.1f}R | باخت پیاپی: {summary['max_losing_streak']}",
        "ℹ️ نتیجه‌ی گذشته تضمین آینده نیست.",
    ])


def write_outputs(out_dir: str, report: str, summary: dict[str, Any], trades: list[dict[str, Any]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    slim_summary = {k: v for k, v in summary.items() if k != "equity"}
    slim_summary = {k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in slim_summary.items()}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(slim_summary, fh, ensure_ascii=False, indent=2)
    cols = ["signal_time", "symbol", "direction", "entry_type", "status", "result", "tp_hit", "entry", "sl",
            "tp1", "tp2", "tp3", "risk_pct", "r_gross", "cost_r", "r_net", "entry_time", "exit_time",
            "exit_price", "quality", "trend_pct", "support_agree"]
    vote_cols = sorted({key for trade in trades for key in trade if key.startswith("vote_")})
    cols.extend(vote_cols)
    with open(os.path.join(out_dir, "trades.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for x in sorted(trades, key=lambda r: r["signal_time"]):
            row = []
            for c in cols:
                v = x.get(c, "")
                if c in ("signal_time", "entry_time", "exit_time") and v != "":
                    v = _fmt_ts(v)
                elif isinstance(v, float):
                    v = f"{v:.8g}"
                row.append(v)
            w.writerow(row)
    from indicator_audit import write_indicator_audit
    write_indicator_audit(os.path.join(out_dir, "indicator_analysis.csv"), trades, gross_key="r_gross")
    eq = summary.get("equity") or []
    with open(os.path.join(out_dir, "equity.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_utc", "cumulative_r_net"])
        for ts, v in eq:
            w.writerow([_fmt_ts(ts), f"{v:.4f}"])
    try:                                                      # نمودار اختیاری
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if eq:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot([datetime.fromtimestamp(t, tz=timezone.utc) for t, _ in eq], [v for _, v in eq])
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_title("Cumulative net R")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "equity.png"), dpi=120)
            plt.close(fig)
    except Exception:                                         # noqa: BLE001
        pass


# ----------------------------------------------------------------------------
# اجرا
# ----------------------------------------------------------------------------
def _scan_line(r: dict[str, Any]) -> str:
    how = "کش" if r.get("from_cache") else "%.0fs" % r["seconds"]
    return "  %s: %d کاندید (%s)" % (r["symbol"], len(r["cands"]), how)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="بک‌تست سه‌ماهه‌ی ربات KCEX")
    p.add_argument("--days", type=int, default=90, help="طول بازه‌ی سیگنال‌دهی (روز)")
    p.add_argument("--end", default="", help="پایان بازه به‌صورت YYYY-MM-DD (UTC). پیش‌فرض: ابتدای امروز UTC "
                   "تا نتایج کش‌شده بین اجراها قابل استفاده باشد")
    p.add_argument("--end-now", action="store_true", help="پایان بازه = همین لحظه (کش کاندیدها دوباره‌استفاده نمی‌شود)")
    p.add_argument("--top", type=int, default=0, help="0 = همه‌ی ارزهای واجد شرایط؛ عدد مثبت = محدودیت تعداد")
    p.add_argument("--symbols", default="", help="لیست دستی، مثل ETHUSDT,SOLUSDT")
    p.add_argument("--min-turnover", type=float, default=config.MIN_24H_TURNOVER_USDT)
    p.add_argument("--step-min", type=int, default=15, help="فاصله‌ی اسکن‌ها (دقیقه، مضرب ۵)")
    p.add_argument("--fee-pct", type=float, default=config.TAKER_FEE_PCT, help="کارمزد تیکر هر اجرای تیکر (درصد؛ KCEX پیش‌فرض 0.01؛ میکر 0 است)")
    p.add_argument("--slip-pct", type=float, default=config.ASSUMED_SLIPPAGE_PCT, help="لغزش کل (درصد)")
    p.add_argument("--risk-pct", type=float, default=1.0, help="درصد ریسک هر معامله برای گزارش بازده")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--cache-dir", default=os.path.join(HERE, "backtest_cache"))
    p.add_argument("--out", default=os.path.join(HERE, "backtest_out"))
    p.add_argument("--offline", action="store_true", help="فقط از کش دیسکی (بدون اینترنت)")
    p.add_argument("--synthetic", action="store_true", help="داده‌ی مصنوعی برای تست سلامت")
    p.add_argument("--telegram", action="store_true", help="ارسال خلاصه به تلگرام")
    p.add_argument("--compare-reverse", action="store_true",
                   help="اجرای مقایسه‌ی سیگنال عادی و خروجی معکوس روی همان کاندیدها؛ پیش‌فرض ۹۰ روز")
    args = p.parse_args(argv)
    args.step_min = max(5, (args.step_min // 5) * 5)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    step = args.step_min * 60

    now = int(time.time()) // STEP5 * STEP5
    if args.end:
        end = int(datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    elif args.end_now:
        end = now
    else:
        end = now // 86400 * 86400                      # ابتدای امروز UTC: پایدار در طول روز
    end = min(end, now)
    t_end = end // step * step
    t_start = (t_end - args.days * 86400) // step * step + step
    data_start = t_start - WARMUP_DAYS * 86400
    os.makedirs(args.cache_dir, exist_ok=True)

    # ---- ۱) انتخاب ارزها و دانلود داده ----
    client = None
    universe: list[tuple[str, float]] = []
    if args.synthetic:
        universe = [(f"SYN{i}USDT", 80_000_000.0) for i in range(max(1, min(args.top or 8, 8)))]
    elif args.symbols.strip():
        universe = [(s.strip().upper(), 0.0) for s in args.symbols.split(",") if s.strip()]
    if not args.synthetic:
        if args.offline:
            if not universe:
                names = sorted(f[:-7] for f in os.listdir(args.cache_dir) if f.endswith("_5m.pkl"))
                universe = [(n, 0.0) for n in names[:args.top]] if args.top > 0 else [(n, 0.0) for n in names]
        else:
            from kcex_compat_client import KcexClient
            client = KcexClient()
            if not universe:
                print("در حال گرفتن فهرست ارزهای پرحجم ...", flush=True)
                universe = pick_universe(client, args.top, args.min_turnover)
            else:
                try:                                        # حجم امروز فقط برای فیلتر pipeline لازم است
                    from kcex_compat_client import normalize_ticker
                    tmap = {}
                    for raw in client.get_tickers():
                        tk = normalize_ticker(raw)
                        if tk and tk.get("turnover_usdt"):
                            tmap[tk["symbol"]] = float(tk["turnover_usdt"])
                    universe = [(s, tmap.get(s, 0.0)) for s, _ in universe]
                except Exception:                           # noqa: BLE001
                    pass
    if not universe:
        print("هیچ ارزی برای بک‌تست پیدا نشد (اتصال/کش را بررسی کنید).", file=sys.stderr)
        return 2

    print(f"ارزها: {', '.join(s for s, _ in universe)}", flush=True)
    rows_by_symbol: dict[str, list[dict[str, float]]] = {}
    turnover_of = dict(universe)

    def _load(sym: str) -> tuple[str, list[dict[str, float]] | None, str]:
        try:
            if args.synthetic:
                return sym, make_synthetic(sym, data_start, end, seed=zlib.crc32(sym.encode()) % 10_000), ""
            return sym, fetch_symbol(client, sym, data_start, end, args.cache_dir, args.offline), ""
        except Exception as exc:                            # noqa: BLE001
            return sym, None, f"{type(exc).__name__}: {str(exc)[:160]}"

    print(f"دریافت کندل ۵دقیقه‌ای ({args.days + WARMUP_DAYS} روز) ...", flush=True)
    with ThreadPoolExecutor(max_workers=min(4, len(universe))) as pool:
        for sym, rows, err in pool.map(_load, [s for s, _ in universe]):
            need = (end - data_start) / STEP5
            if rows is None or len(rows) < need * 0.6:
                print(f"  ✗ {sym}: داده‌ی کافی نیست ({err or len(rows or [])} کندل) — حذف شد", flush=True)
                continue
            rows_by_symbol[sym] = rows
            print(f"  ✓ {sym}: {len(rows):,} کندل", flush=True)
    if not rows_by_symbol:
        print("هیچ داده‌ای دریافت نشد. اگر KCEX/MEXC مسدود است، از شبکه‌ی دیگری اجرا کنید یا --offline با کش بزنید.",
              file=sys.stderr)
        return 2

    # ---- ۲) تولید سیگنال‌ها (موازی) ----
    code_key = _code_fingerprint()
    jobs = []
    for sym in rows_by_symbol:
        key = hashlib.sha256(
            f"{sym}|{t_start}|{t_end}|{step}|{code_key}|{len(rows_by_symbol[sym])}|"
            f"{rows_by_symbol[sym][-1]['time']}|{turnover_of.get(sym, 0.0)}".encode()).hexdigest()[:14]
        use_disk = not args.synthetic and os.path.exists(os.path.join(args.cache_dir, f"{sym}_5m.pkl"))
        jobs.append({"symbol": sym, "key": key, "cache_dir": args.cache_dir,
                     "rows": None if use_disk else rows_by_symbol[sym],
                     "turnover": turnover_of.get(sym, 0.0) or config.MIN_24H_TURNOVER_USDT,
                     "t_start": t_start, "t_end": t_end, "step": step})
    n_steps = int((t_end - t_start) // step) + 1
    print(f"ارزیابی {len(jobs)} ارز × {n_steps:,} گام (گام {args.step_min} دقیقه) ...", flush=True)
    results = []
    t0 = time.time()
    workers = max(1, min(args.workers, len(jobs)))
    if workers == 1:
        for j in jobs:
            r = scan_symbol(j)
            results.append(r)
            print(_scan_line(r), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(scan_symbol, jobs):
                results.append(r)
                print(_scan_line(r), flush=True)
    print(f"تولید سیگنال‌ها {time.time() - t0:.0f} ثانیه طول کشید.", flush=True)

    cands = [c for r in results for c in r["cands"]]
    rejects: Counter = Counter()
    evaluated = 0
    for r in results:
        rejects.update(r["rejects"])
        evaluated += r["evaluated"]

    # ---- ۳) بازپخش با قوانین ربات و شبیه‌سازی معاملات ----
    datas = {sym: SymbolData(sym, rows, turnover_of.get(sym, 0.0)) for sym, rows in rows_by_symbol.items()}
    data_end = float(end)
    trades, notes = replay(cands, datas, args.fee_pct, args.slip_pct, data_end)
    summary = summarize(trades)
    report = build_report(args, summary, trades, notes, rejects, t_start, t_end,
                          sorted(rows_by_symbol), evaluated)
    write_outputs(args.out, report, summary, trades)
    print("\n" + report)
    print(f"\nفایل‌ها در: {args.out}  (report.txt, trades.csv, indicator_analysis.csv, equity.csv, summary.json)")

    if args.compare_reverse:
        reverse_trades, reverse_notes = replay(
            cands, datas, args.fee_pct, args.slip_pct, data_end, reverse_output=True
        )
        reverse_summary = summarize(reverse_trades)
        reverse_report = build_report(
            args, reverse_summary, reverse_trades, reverse_notes, rejects,
            t_start, t_end, sorted(rows_by_symbol), evaluated
        )
        write_outputs(os.path.join(args.out, "reverse"), reverse_report, reverse_summary, reverse_trades)

        def metric_line(label: str, stats: dict[str, Any]) -> str:
            if not stats.get("filled"):
                return f"{label}: معامله‌ی بسته‌شده‌ای وجود ندارد."
            pfv = stats.get("profit_factor", 0.0)
            pf_text = "∞" if math.isinf(pfv) else f"{pfv:.2f}"
            return (f"{label}: تعداد={stats['filled']} | برد={stats['win_rate_pct']:.1f}% | "
                    f"TP1={stats['tp1_reached_pct']:.1f}% | SL={stats['sl_pct']:.1f}% | "
                    f"میانگین={stats['avg_r_net']:+.3f}R | مجموع={stats['total_r_net']:+.1f}R | PF={pf_text}")
        comparison = "\n".join([
            "مقایسه‌ی سه‌ماهه: خروجی اصلی در برابر خروجی معکوس",
            f"بازه: {_fmt_ts(t_start)} تا {_fmt_ts(t_end)} UTC",
            "هر دو حالت از همان کاندیدها، زمان‌ها، انتخاب‌ها و هزینه‌ها استفاده می‌کنند؛ "
            "در حالت معکوس فقط پس از انتخاب نهایی، جهت و سطوح ورود/SL/TP آینه‌ای می‌شوند.",
            "",
            metric_line("اصلی", summary),
            metric_line("معکوس", reverse_summary),
            "",
            "فایل گزارش معکوس: reverse/report.txt",
            "فایل معاملات معکوس: reverse/trades.csv",
        ])
        with open(os.path.join(args.out, "comparison.txt"), "w", encoding="utf-8") as fh:
            fh.write(comparison + "\n")
        print("\n" + comparison)

    if args.telegram:
        try:
            from telegram_sender import send_message
            send_message(telegram_summary(summary, args, len(rows_by_symbol)))
        except Exception as exc:                            # noqa: BLE001
            print(f"ارسال تلگرام ناموفق بود: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
