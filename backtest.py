"""Replay the live signal logic over the last N days of KCEX history.

Usage:  python backtest.py --days 30 --symbols 40 --step-min 15 --telegram

The decision code is the very same `pipeline.evaluate_symbol` the live bot uses,
and trades are followed with the same TP/SL rules as `tracker.evaluate`
(stop is assumed to hit first when stop and target are inside one candle).

Known limits (printed in the report): no historical order-book / open-interest /
funding data, symbols are today's most liquid ones (survivorship), fills are at the
5m close of the signal candle, spread is not modelled (fee + slippage only).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import sys
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import config
import tracker
from analysis_engine import LONG, SHORT
from bot import eligible_contracts, merge_flow
from kcex_client import KcexClient, normalize_ticker
from pipeline import NON_CRYPTO_NO_BTC_FILTER, evaluate_symbol
from signal_log import symbol_group

INTERVALS = {"Min5": 300, "Min15": 900, "Min60": 3600}


def enable_backtest_api_protection(client: Any, min_interval: float = 2.5) -> None:
    """Apply a conservative request pace to this backtest client only.

    The live bot creates its own client and is not affected by this instance-level
    override. The lock is shared by all backtest worker calls.
    """
    lock = threading.Lock()
    next_request_at = [0.0]

    def wait_for_backtest_request_slot() -> None:
        with lock:
            wait = max(0.0, next_request_at[0] - time.monotonic())
            if wait:
                time.sleep(wait)
            next_request_at[0] = time.monotonic() + min_interval

    # KcexClient._get calls this hook before every HTTP request/retry.
    # Assigning it to this instance leaves config.py and the live bot unchanged.
    if hasattr(client, "_wait_for_request_slot"):
        client._wait_for_request_slot = wait_for_backtest_request_slot


class Series:
    def __init__(self, candles: list[dict[str, float]], step: int) -> None:
        self.candles = candles
        self.step = step
        self.times = [c["time"] for c in candles]

    def upto(self, t: float, limit: int) -> list[dict[str, float]]:
        idx = bisect.bisect_right(self.times, t - self.step)  # candles fully closed by t
        return self.candles[max(0, idx - limit):idx]


def load_symbol(client: Any, api_symbol: str, start: int, end: int) -> dict[str, Series] | None:
    out: dict[str, Series] = {}
    try:
        for interval, step in INTERVALS.items():
            warm = step * (config.KLINE_LIMIT + 5)
            for attempt in range(6):
                try:
                    rows = client.get_klines_range(api_symbol, interval, start - warm, end)
                    break
                except Exception as exc:  # noqa: BLE001
                    message = str(exc).lower()
                    rate_limited = (
                        "code=510" in message
                        or "frequency limit" in message
                        or "http 429" in message
                        or "too many requests" in message
                    )
                    if not rate_limited or attempt >= 5:
                        raise
                    delay = min(60, 10 * (2 ** attempt))
                    print(
                        f"BACKTEST RATE LIMIT | {api_symbol} {interval} | "
                        f"retry {attempt + 1}/5 in {delay}s"
                    )
                    time.sleep(delay)
            if len(rows) < 80:
                return None
            out[interval] = Series(rows, step)
    except Exception as exc:  # noqa: BLE001
        print(f"DOWNLOAD FAILED | {api_symbol}: {type(exc).__name__}: {exc}")
        return None
    return out


def make_ticker(base: dict[str, Any], c5: list, c1h: list) -> dict[str, Any]:
    t = dict(base)
    t["last_price"] = c5[-1]["close"]
    if len(c1h) >= 25 and c1h[-25]["close"] > 0:
        t["change_pct"] = (c1h[-1]["close"] / c1h[-25]["close"] - 1.0) * 100.0
    last24 = c1h[-24:]
    if last24:
        t["high_24h"] = max(c["high"] for c in last24)
        t["low_24h"] = min(c["low"] for c in last24)
    t["funding_rate"] = None
    t["open_interest"] = None
    t["bid"] = t["ask"] = t["bid_size"] = t["ask_size"] = None
    return t


def run_backtest(
    client: Any, days: float, n_symbols: int, step_min: int, out_dir: str,
    min_quality_score: float = 0.0, end_time: int | None = None,
    start_time: int | None = None,
) -> dict[str, Any]:
    """Replay the shared signal pipeline; optional quality gate is backtest-only.

    A zero threshold preserves the baseline. Positive thresholds reject weak
    candidates without changing the live scanner or its configuration.
    """
    # This throttling applies only to the client passed into this backtest.
    enable_backtest_api_protection(client)
    end = int(end_time if end_time is not None else time.time())
    start = int(start_time) if start_time is not None else end - int(days * 86400)
    if start >= end:
        raise ValueError("backtest start time must be earlier than end time")
    actual_days = (end - start) / 86400
    contracts, _ = eligible_contracts(client.get_contracts())
    tickers: dict[str, dict[str, Any]] = {}
    for raw in client.get_tickers():
        nt = normalize_ticker(raw)
        if nt:
            tickers[nt["symbol"]] = nt
    ranked = sorted(
        (s for s in contracts if s in tickers and (tickers[s].get("turnover_usdt") or 0) >= config.MIN_24H_TURNOVER_USDT),
        key=lambda s: tickers[s]["turnover_usdt"], reverse=True,
    )
    chosen = ranked[:n_symbols]
    if "BTCUSDT" in contracts and "BTCUSDT" not in chosen:
        chosen.append("BTCUSDT")
    start_label = datetime.fromtimestamp(start, timezone.utc).strftime("%Y-%m-%d")
    end_label = datetime.fromtimestamp(end, timezone.utc).strftime("%Y-%m-%d")
    print(f"BACKTEST | {len(chosen)} symbols, {start_label} to {end_label} UTC (end exclusive), {actual_days:g} days, step {step_min} min")

    data: dict[str, dict[str, Series]] = {}
    # Historical downloads are deliberately sequential to avoid KCEX API bursts.
    # This affects only backtest data collection, not the live scanner.
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = {s: pool.submit(load_symbol, client, str(contracts[s]["_api_symbol"]), start, end) for s in chosen}
        for symbol, fut in futures.items():
            series = fut.result()
            if series:
                data[symbol] = series
    print(f"BACKTEST | data loaded for {len(data)}/{len(chosen)} symbols")
    if not data:
        raise RuntimeError("no historical data could be downloaded")
    btc = data.get("BTCUSDT")

    # ---- simulation state ----
    open_trades: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    cooldown: dict[tuple[str, str], float] = {}
    sl_lock: dict[str, float] = {}
    loss_streak, pause_until = 0, 0.0
    cooldown_s = config.SIGNAL_COOLDOWN_MINUTES * 60
    max_send = min(4, config.MAX_SIGNALS_PER_SCAN)
    rejects: dict[str, int] = {}
    steps = 0
    t = start - (start % 300) + 300
    t0 = time.time()

    def close_trade(sig: dict[str, Any], price: float, t_now: float) -> None:
        result = str(sig["result"])
        price = float(sig["tp3"]) if result == "TP3" else float(price)
        gross = tracker.r_multiple(sig, result, price)
        cost_r = float(sig["cost_ratio"])
        sig["gross_r"], sig["net_r"], sig["closed_at_bt"] = gross, gross - cost_r, t_now
        closed.append(sig)

    while t <= end:
        steps += 1
        # 1) follow open trades with 5m candles
        for sig in list(open_trades):
            s5 = data[sig["symbol"]]["Min5"]
            lo = bisect.bisect_left(s5.times, float(sig["checked_until"]) - 300)
            hi = bisect.bisect_right(s5.times, t - 300)
            events = tracker.evaluate(sig, s5.candles[lo:hi], t, 300)
            for name, _price, _ts in events:
                if name == "SL":
                    loss_streak += 1
                    sl_lock[sig["symbol"]] = t + config.SYMBOL_SL_LOCK_HOURS * 3600
                elif name in ("TP1", "TP2", "TP3"):
                    loss_streak = 0
            if sig["status"] == tracker.CLOSED:
                last = events[-1][1] if events else s5.candles[hi - 1]["close"]
                open_trades.remove(sig)
                close_trade(sig, last, t)
            elif t - float(sig["created_at"]) > config.TRACK_MAX_HOURS * 3600:
                sig["status"], sig["result"] = tracker.CLOSED, "EXPIRED"
                open_trades.remove(sig)
                close_trade(sig, s5.candles[hi - 1]["close"], t)
        if loss_streak >= config.LOSS_STREAK_PAUSE_COUNT:
            pause_until, loss_streak = t + config.LOSS_STREAK_PAUSE_MINUTES * 60, 0

        # 2) new signals (not while paused)
        if t >= pause_until:
            block_long = block_short = False
            if btc and config.BTC_FILTER_ENABLED:
                b15 = btc["Min15"].upto(t, 40)
                if len(b15) >= 6:
                    chg = (b15[-1]["close"] / b15[-5]["close"] - 1.0) * 100.0
                    block_long, block_short = chg <= -config.BTC_FILTER_MOVE_PCT, chg >= config.BTC_FILTER_MOVE_PCT
            candidates: list[dict[str, Any]] = []
            for symbol, series in data.items():
                c5 = series["Min5"].upto(t, config.KLINE_LIMIT)
                c15 = series["Min15"].upto(t, config.KLINE_LIMIT)
                c1h = series["Min60"].upto(t, config.KLINE_LIMIT)
                if min(len(c5), len(c15), len(c1h)) < 80:
                    continue
                ticker = make_ticker(tickers[symbol], c5, c1h)
                flow, oi_change, _ = merge_flow(ticker, {}, symbol, None, None, {})

                def precheck(direction: str, symbol: str = symbol) -> str | None:
                    if t < sl_lock.get(symbol, 0.0):
                        return "sl_locked"
                    if any(s["symbol"] == symbol and s["direction"] == direction for s in open_trades):
                        return "cooldown_suppressed"
                    if t - cooldown.get((symbol, direction), -1e18) < cooldown_s:
                        return "cooldown_suppressed"
                    return None

                try:
                    cand, reject, _detail = evaluate_symbol(
                        symbol, ticker, c5, c15, c1h, flow, oi_change,
                        block_long=block_long, block_short=block_short, precheck=precheck,
                    )
                except Exception as exc:  # noqa: BLE001
                    rejects["errors"] = rejects.get("errors", 0) + 1
                    continue
                if cand is None:
                    rejects[reject] = rejects.get(reject, 0) + 1
                else:
                    quality = float(cand.get("quality_score", 0.0) or 0.0)
                    if quality < max(0.0, min(100.0, min_quality_score)):
                        rejects["quality_floor_rejected"] = rejects.get("quality_floor_rejected", 0) + 1
                        continue
                    candidates.append(cand)
            # Keep the baseline ordering byte-for-byte equivalent when the
            # experimental filter is disabled. In experiment mode, rank by the
            # independent quality score first, then use the old tie-breakers.
            if min_quality_score > 0:
                candidates.sort(key=lambda c: (
                    float(c.get("quality_score", 0.0)),
                    float(c["master_vote"].get("consensus_pct", 0.0)),
                    float(c["decision"].get("confidence", 0.0)),
                    float(c["ticker"].get("turnover_usdt") or 0.0)),
                    reverse=True)
            else:
                candidates.sort(key=lambda c: (
                    float(c["master_vote"].get("consensus_pct", 0.0)),
                    float(c.get("quality_score", 0.0)),
                    float(c["decision"].get("confidence", 0.0)),
                    float(c["ticker"].get("turnover_usdt") or 0.0)),
                    reverse=True)
            open_dir = {LONG: 0, SHORT: 0}
            for s in open_trades:
                open_dir[s["direction"]] += 1
            sent = 0
            for cand in candidates:
                if sent >= max_send:
                    break
                if open_dir[cand["direction"]] >= config.MAX_OPEN_SAME_DIRECTION:
                    rejects["corr_capped"] = rejects.get("corr_capped", 0) + 1
                    continue
                risk, symbol, direction = cand["risk"], cand["symbol"], cand["direction"]
                open_dir[direction] += 1
                sent += 1
                cooldown[(symbol, direction)] = t
                open_trades.append({
                    "symbol": symbol, "direction": direction, "group": symbol_group(symbol),
                    "entry": float(risk["entry"]), "sl": float(risk["sl"]), "sl_initial": float(risk["sl"]),
                    "tp1": float(risk["tp1"]), "tp2": float(risk["tp2"]), "tp3": float(risk["tp3"]),
                    "status": tracker.OPEN, "tp_hit": 0, "created_at": t, "checked_until": t,
                    "risk_pct": float(risk["risk_pct"]),
                    "cost_ratio": (2 * config.TAKER_FEE_PCT + config.ASSUMED_SLIPPAGE_PCT) / max(1e-9, float(risk["risk_pct"])),
                    "triggers": "|".join(cand.get("triggers") or []),
                    "votes_pct": float(cand["master_vote"].get("consensus_pct", 0.0)),
                    "quality_score": float(cand.get("quality_score", 0.0) or 0.0),
                })
        if steps % 200 == 0:
            print(f"BACKTEST PROGRESS | step {steps} | signals so far {len(closed) + len(open_trades)} | {time.time() - t0:.0f}s")
        t += step_min * 60

    # trades still open at the end are reported separately
    report = summarize(closed, open_trades, rejects, actual_days, len(data))
    report["start_time"] = start
    report["end_time"] = end
    report["min_quality_score"] = max(0.0, min(100.0, min_quality_score))
    write_outputs(closed, report, out_dir)
    return report


def _pf(values: list[float]) -> float:
    wins = sum(v for v in values if v > 0)
    losses = -sum(v for v in values if v < 0)
    return wins / losses if losses else float("inf")


def _max_dd(values: list[float]) -> float:
    peak = cum = worst = 0.0
    for v in values:
        cum += v
        peak = max(peak, cum)
        worst = max(worst, peak - cum)
    return worst


def summarize(closed: list[dict[str, Any]], still_open: list[dict[str, Any]], rejects: dict[str, int],
              days: float, symbols: int) -> dict[str, Any]:
    closed = sorted(closed, key=lambda s: s["closed_at_bt"])
    n = len(closed)
    res = lambda r: sum(1 for s in closed if s["result"] == r)  # noqa: E731
    positive = sum(1 for s in closed if s["tp_hit"] >= 1)
    negative = res("SL")
    nets = [s["net_r"] for s in closed]

    def group_stats(key) -> dict[str, dict[str, float]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for s in closed:
            groups.setdefault(str(key(s)), []).append(s)
        return {k: {"n": len(v), "tp1_rate": sum(1 for s in v if s["tp_hit"] >= 1) / len(v),
                    "avg_net_r": sum(s["net_r"] for s in v) / len(v)} for k, v in sorted(groups.items())}

    # variant: close everything at TP1 (+tp1 distance) or stop out (-1R)
    tp1_only = []
    for s in closed:
        risk = abs(s["entry"] - s["sl_initial"])
        if s["tp_hit"] >= 1:
            tp1_only.append(abs(s["tp1"] - s["entry"]) / risk - s["cost_ratio"])
        elif s["result"] == "SL":
            tp1_only.append(-1.0 - s["cost_ratio"])
        else:
            tp1_only.append(s["net_r"])
    report = {
        "days": days, "symbols": symbols, "signals": n, "still_open": len(still_open),
        "positive_tp1_plus": positive, "tp2_plus": sum(1 for s in closed if s["tp_hit"] >= 2),
        "tp3": res("TP3"), "negative_sl": negative, "breakeven": res("BE"), "expired": res("EXPIRED"),
        "tp1_rate": positive / n if n else 0.0,
        "avg_net_r": sum(nets) / n if n else 0.0, "total_net_r": sum(nets),
        "profit_factor": _pf(nets), "max_drawdown_r": _max_dd(nets),
        "tp1_only_total_r": sum(tp1_only), "tp1_only_avg_r": sum(tp1_only) / n if n else 0.0,
        "tp1_only_pf": _pf(tp1_only),
        "by_direction": group_stats(lambda s: s["direction"]),
        "by_group": group_stats(lambda s: s["group"]),
        "by_trigger": group_stats(lambda s: (s["triggers"].split("|")[0] if s["triggers"] else "-")),
        "by_hour6": group_stats(lambda s: f"{int((s['created_at'] % 86400) // 21600) * 6:02d}-{int((s['created_at'] % 86400) // 21600) * 6 + 6:02d}h"),
        "rejects": rejects,
    }
    by_symbol: dict[str, float] = {}
    for s in closed:
        by_symbol[s["symbol"]] = by_symbol.get(s["symbol"], 0.0) + s["net_r"]
    ordered = sorted(by_symbol.items(), key=lambda kv: kv[1])
    report["worst_symbols"] = ordered[:5]
    report["best_symbols"] = ordered[-5:][::-1]
    return report


def write_outputs(closed: list[dict[str, Any]], report: dict[str, Any], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fields = ["symbol", "direction", "group", "created_at", "entry", "sl_initial", "tp1", "tp2", "tp3",
              "result", "tp_hit", "gross_r", "net_r", "risk_pct", "votes_pct", "quality_score", "triggers"]
    with open(os.path.join(out_dir, "backtest_trades.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for s in sorted(closed, key=lambda x: x["created_at"]):
            writer.writerow(s)
    with open(os.path.join(out_dir, "backtest_report.txt"), "w", encoding="utf-8") as handle:
        handle.write(format_report(report))


def format_report(r: dict[str, Any]) -> str:
    n = r["signals"]
    lines = [
        f"بک‌تست {r['days']:g} روز گذشته | {r['symbols']} ارز | همان منطق ربات",
        f"حداقل امتیاز کیفیت آزمایشی: {r.get('min_quality_score', 0):.0f}/100 | این فیلتر فقط در بک‌تست فعال است",
        "━━━━━━━━━━━━━━━━━━━━━━",
        f"کل سیگنال‌های بسته‌شده: {n}  (هنوز باز: {r['still_open']})",
        f"✅ مثبت (حداقل TP1): {r['positive_tp1_plus']}  ({r['tp1_rate'] * 100:.0f}٪)",
        f"   که TP2+: {r['tp2_plus']} | TP3 کامل: {r['tp3']}",
        f"❌ منفی (SL): {r['negative_sl']}",
        f"⚖️ سربه‌سر: {r['breakeven']} | منقضی: {r['expired']}",
        "",
        f"میانگین هر معامله (بعد از هزینه): {r['avg_net_r']:+.2f}R | جمع: {r['total_net_r']:+.1f}R",
        f"Profit Factor: {r['profit_factor']:.2f} | بیشترین افت: {r['max_drawdown_r']:.1f}R",
        f"نسخه «خروج کامل در TP1»: میانگین {r['tp1_only_avg_r']:+.2f}R | جمع {r['tp1_only_total_r']:+.1f}R | PF {r['tp1_only_pf']:.2f}",
        "",
    ]
    for title, key in (("جهت", "by_direction"), ("گروه", "by_group"), ("تریگر", "by_trigger"), ("ساعت UTC", "by_hour6")):
        lines.append(f"بر اساس {title}:")
        for name, v in r[key].items():
            lines.append(f"  {name}: {v['n']} سیگنال | TP1: {v['tp1_rate'] * 100:.0f}٪ | میانگین {v['avg_net_r']:+.2f}R")
    lines.append("بدترین نمادها: " + ", ".join(f"{s} {v:+.1f}R" for s, v in r["worst_symbols"]))
    lines.append("بهترین نمادها: " + ", ".join(f"{s} {v:+.1f}R" for s, v in r["best_symbols"]))
    lines += [
        "",
        "محدودیت‌ها: داده‌ی تاریخی اوردربوک/OI/فاندینگ نبود؛ ارزها همان پرگردش‌های امروزند؛ ورود روی بسته‌شدن کندل ۵m؛ اسپرد حساب نشده؛ اگر SL و TP در یک کندل باشند SL فرض شده.",
        "نتیجه‌ی گذشته تضمین آینده نیست.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=float, default=30)
    parser.add_argument("--symbols", type=int, default=40)
    parser.add_argument("--step-min", type=int, default=15)
    parser.add_argument("--out", default="backtest_out")
    parser.add_argument(
        "--min-quality-score", type=float, default=0.0,
        help="Backtest-only quality gate (0 disables it; try 55/60/65/70).",
    )
    parser.add_argument(
        "--end-time", type=int, default=None,
        help="Fixed Unix timestamp so baseline and experiments replay identical dates.",
    )
    parser.add_argument(
        "--previous-2-months", action="store_true",
        help="Use the two most recently completed UTC calendar months (exclude current month).",
    )
    parser.add_argument("--telegram", action="store_true")
    args = parser.parse_args()
    start_time = None
    end_time = args.end_time
    if args.previous_2_months:
        now = datetime.now(timezone.utc)
        current_month_start = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
        end_dt = current_month_start
        if current_month_start.month <= 2:
            start_dt = datetime(current_month_start.year - 1, current_month_start.month + 10, 1, tzinfo=timezone.utc)
        else:
            start_dt = datetime(current_month_start.year, current_month_start.month - 2, 1, tzinfo=timezone.utc)
        start_time = int(start_dt.timestamp())
        end_time = int(end_dt.timestamp())
        print(f"DATE RANGE | {start_dt:%Y-%m-%d} to {end_dt:%Y-%m-%d} UTC (end exclusive)")
    report = run_backtest(
        KcexClient(), args.days, args.symbols, args.step_min, args.out,
        min_quality_score=args.min_quality_score, end_time=end_time,
        start_time=start_time,
    )
    text = format_report(report)
    print(text)
    if args.telegram and os.getenv("TELEGRAM_TOKEN"):
        try:
            from telegram_sender import send_message
            send_message(text[:3900])
        except Exception as exc:  # noqa: BLE001
            print(f"TELEGRAM ERROR | {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
