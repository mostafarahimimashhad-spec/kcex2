"""30-day research backtest: BTC regime + EMA200/TSMOM + Donchian breakout.

Read-only market data only. No order endpoints, API keys, or live-trading code.
Entry is the next 1h candle open after a fully closed 1h signal candle.
When stop and target are both touched in one candle, stop is assumed first.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from bot import eligible_contracts
from kcex_client import KcexClient, normalize_ticker

HOUR = 3600
FOUR_HOURS = 4 * HOUR
WARMUP_HOURS_DEFAULT = 1100
EMA_PERIOD = 200
MOMENTUM_PERIOD = 20
DONCHIAN_PERIOD = 20
ATR_PERIOD = 14
ATR_STOP_MULT = 1.5
TARGET_R = 3.0
VOLUME_MULT = 1.2
MAX_HOLD_HOURS = 72


def enable_request_pacing(client: Any, min_interval: float = 2.5) -> None:
    lock = threading.Lock()
    next_at = [0.0]

    def wait_slot() -> None:
        with lock:
            delay = max(0.0, next_at[0] - time.monotonic())
            if delay:
                time.sleep(delay)
            next_at[0] = time.monotonic() + min_interval

    if hasattr(client, "_wait_for_request_slot"):
        client._wait_for_request_slot = wait_slot


def ema(values: list[float], period: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) < period or period <= 0:
        return result
    alpha = 2.0 / (period + 1.0)
    current = sum(values[:period]) / period
    result[period - 1] = current
    for i in range(period, len(values)):
        current = alpha * values[i] + (1.0 - alpha) * current
        result[i] = current
    return result


def atr(candles: list[dict[str, float]], period: int = ATR_PERIOD) -> list[float | None]:
    tr: list[float] = []
    for i, bar in enumerate(candles):
        previous_close = candles[i - 1]["close"] if i else bar["close"]
        tr.append(max(
            bar["high"] - bar["low"],
            abs(bar["high"] - previous_close),
            abs(bar["low"] - previous_close),
        ))
    out: list[float | None] = [None] * len(candles)
    if len(tr) < period:
        return out
    current = sum(tr[:period]) / period
    out[period - 1] = current
    for i in range(period, len(tr)):
        current = ((current * (period - 1)) + tr[i]) / period
        out[i] = current
    return out


def aggregate_4h(hourly: list[dict[str, float]]) -> list[dict[str, float]]:
    buckets: dict[int, list[dict[str, float]]] = defaultdict(list)
    for bar in hourly:
        bucket = int(bar["time"] // FOUR_HOURS) * FOUR_HOURS
        buckets[bucket].append(bar)
    result: list[dict[str, float]] = []
    for start in sorted(buckets):
        rows = sorted(buckets[start], key=lambda x: x["time"])
        if len(rows) != 4:
            continue
        if any(int(rows[i]["time"]) != start + i * HOUR for i in range(4)):
            continue
        result.append({
            "time": float(start),
            "close_time": float(start + FOUR_HOURS),
            "open": rows[0]["open"],
            "high": max(x["high"] for x in rows),
            "low": min(x["low"] for x in rows),
            "close": rows[-1]["close"],
            "volume": sum(x.get("volume", 0.0) for x in rows),
        })
    return result


def btc_regimes(hourly_btc: list[dict[str, float]]) -> tuple[list[float], list[int]]:
    bars = aggregate_4h(hourly_btc)
    closes = [b["close"] for b in bars]
    ema200 = ema(closes, EMA_PERIOD)
    close_times = [b["close_time"] for b in bars]
    regimes: list[int] = []
    for i, close in enumerate(closes):
        direction = 0
        average = ema200[i]
        if average is not None and i >= MOMENTUM_PERIOD:
            mom = close / closes[i - MOMENTUM_PERIOD] - 1.0
            if close > average and mom > 0:
                direction = 1
            elif close < average and mom < 0:
                direction = -1
        regimes.append(direction)
    return close_times, regimes


def get_btc_regime(timestamp: float, close_times: list[float], regimes: list[int]) -> int:
    index = bisect.bisect_right(close_times, timestamp) - 1
    return regimes[index] if index >= 0 else 0


def make_signal(
    candles: list[dict[str, float]], index: int,
    ema_values: list[float | None], atr_values: list[float | None],
    btc_direction: int,
) -> dict[str, float | str] | None:
    if index < max(EMA_PERIOD - 1, DONCHIAN_PERIOD, MOMENTUM_PERIOD, ATR_PERIOD):
        return None
    average = ema_values[index]
    current_atr = atr_values[index]
    if average is None or current_atr is None or current_atr <= 0:
        return None
    bar = candles[index]
    previous = candles[index - DONCHIAN_PERIOD:index]
    upper = max(x["high"] for x in previous)
    lower = min(x["low"] for x in previous)
    momentum = bar["close"] / candles[index - MOMENTUM_PERIOD]["close"] - 1.0
    previous_volumes = [x.get("volume", 0.0) for x in previous]
    avg_volume = sum(previous_volumes) / len(previous_volumes) if previous_volumes else 0.0
    vol_ratio = bar.get("volume", 0.0) / avg_volume if avg_volume > 0 else 0.0

    direction = ""
    if (
        btc_direction == 1 and bar["close"] > average and momentum > 0
        and bar["close"] > upper and vol_ratio >= VOLUME_MULT
    ):
        direction = "LONG"
    elif (
        btc_direction == -1 and bar["close"] < average and momentum < 0
        and bar["close"] < lower and vol_ratio >= VOLUME_MULT
    ):
        direction = "SHORT"
    if not direction:
        return None
    return {
        "direction": direction,
        "signal_close": bar["close"],
        "signal_time": bar["time"] + HOUR,
        "atr": current_atr,
        "volume_ratio": vol_ratio,
        "momentum_pct": momentum * 100.0,
        "btc_regime": "BULL" if btc_direction > 0 else "BEAR",
    }


def close_position(pos: dict[str, Any], exit_price: float, exit_time: float,
                   reason: str, bar_index: int) -> dict[str, Any]:
    sign = 1.0 if pos["direction"] == "LONG" else -1.0
    gross_r = ((exit_price - pos["entry"]) * sign) / pos["risk_distance"]
    net_r = gross_r - pos["cost_r"]
    return {
        **pos,
        "exit_time": int(exit_time),
        "exit_price": float(exit_price),
        "exit_reason": reason,
        "bars_held": max(1, bar_index - pos["entry_index"] + 1),
        "gross_r": gross_r,
        "cost_r": pos["cost_r"],
        "net_r": net_r,
    }


def simulate_symbol(
    symbol: str, candles: list[dict[str, float]], start: int, end: int,
    btc_close_times: list[float], btc_regime_values: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(candles) < EMA_PERIOD + DONCHIAN_PERIOD + 30:
        return [], []
    closes = [x["close"] for x in candles]
    ema_values = ema(closes, EMA_PERIOD)
    atr_values = atr(candles)
    closed: list[dict[str, Any]] = []
    still_open: list[dict[str, Any]] = []
    position: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None

    for i, bar in enumerate(candles):
        bar_close_time = bar["time"] + HOUR
        if bar_close_time > end:
            break

        # First, manage any position already open before this candle.
        if position is not None:
            direction = position["direction"]
            if direction == "LONG":
                stop_hit = bar["low"] <= position["stop"]
                target_hit = bar["high"] >= position["target"]
            else:
                stop_hit = bar["high"] >= position["stop"]
                target_hit = bar["low"] <= position["target"]
            if stop_hit:  # conservative: stop wins if both levels touched
                closed.append(close_position(position, position["stop"], bar_close_time, "SL", i))
                position = None
            elif target_hit:
                closed.append(close_position(position, position["target"], bar_close_time, "TP", i))
                position = None
            elif i - position["entry_index"] + 1 >= MAX_HOLD_HOURS:
                closed.append(close_position(position, bar["close"], bar_close_time, "TIME", i))
                position = None

        # Pending entries are filled at this candle's open, never at signal close.
        if position is None and pending is not None:
            # A missing next-hour candle invalidates the setup; never fill late.
            if int(bar["time"]) != int(pending["signal_time"]):
                pending = None
            else:
                entry = float(bar["open"])
                direction = str(pending["direction"])
                risk_distance = ATR_STOP_MULT * float(pending["atr"])
                if entry > 0 and risk_distance > 0 and math.isfinite(entry + risk_distance):
                    sign = 1.0 if direction == "LONG" else -1.0
                    stop = entry - sign * risk_distance
                    target = entry + sign * TARGET_R * risk_distance
                    risk_pct = risk_distance / entry * 100.0
                    cost_pct = 2.0 * config.TAKER_FEE_PCT + config.ASSUMED_SLIPPAGE_PCT
                    cost_r = cost_pct / max(risk_pct, 1e-12)
                    position = {
                        "symbol": symbol,
                        "direction": direction,
                        "signal_time": int(pending["signal_time"]),
                        "entry_time": int(bar["time"]),
                        "entry_index": i,
                        "entry": entry,
                        "stop": stop,
                        "target": target,
                        "risk_distance": risk_distance,
                        "risk_pct": risk_pct,
                        "cost_r": cost_r,
                        "volume_ratio": float(pending["volume_ratio"]),
                        "momentum_pct": float(pending["momentum_pct"]),
                        "btc_regime": str(pending["btc_regime"]),
                    }
                    # Include the entry candle in stop/target checks.
                    if direction == "LONG":
                        stop_hit = bar["low"] <= stop
                        target_hit = bar["high"] >= target
                    else:
                        stop_hit = bar["high"] >= stop
                        target_hit = bar["low"] <= target
                    if stop_hit:
                        closed.append(close_position(position, stop, bar_close_time, "SL", i))
                        position = None
                    elif target_hit:
                        closed.append(close_position(position, target, bar_close_time, "TP", i))
                        position = None
            pending = None

        # Evaluate a new setup only after this candle is fully closed and while flat.
        if position is None and pending is None and start <= bar_close_time < end and i + 1 < len(candles):
            regime = get_btc_regime(bar_close_time, btc_close_times, btc_regime_values)
            if regime:
                candidate = make_signal(candles, i, ema_values, atr_values, regime)
                if candidate:
                    pending = candidate

    if position is not None:
        last = next((b for b in reversed(candles) if b["time"] + HOUR <= end), None)
        if last:
            sign = 1.0 if position["direction"] == "LONG" else -1.0
            unrealized = ((last["close"] - position["entry"]) * sign) / position["risk_distance"] - position["cost_r"]
            still_open.append({
                **position,
                "mark_time": int(last["time"] + HOUR),
                "mark_price": float(last["close"]),
                "unrealized_net_r": unrealized,
            })
    return closed, still_open


def max_drawdown(trades: list[dict[str, Any]]) -> float:
    equity = peak = 0.0
    worst = 0.0
    for trade in sorted(trades, key=lambda x: x["exit_time"]):
        equity += float(trade["net_r"])
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return abs(worst)


def stats(trades: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(x["net_r"]) for x in trades]
    wins = sum(x > 0 for x in values)
    gross_profit = sum(x for x in values if x > 0)
    gross_loss = abs(sum(x for x in values if x < 0))
    return {
        "trades": len(values),
        "wins": wins,
        "losses": sum(x < 0 for x in values),
        "breakeven": sum(x == 0 for x in values),
        "win_rate_pct": wins / len(values) * 100.0 if values else 0.0,
        "total_net_r": sum(values),
        "avg_net_r": sum(values) / len(values) if values else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss else (None if not gross_profit else 999.0),
        "max_drawdown_r": max_drawdown(trades),
        "double_cost_avg_net_r": (
            sum(float(x["gross_r"]) - 2.0 * float(x["cost_r"]) for x in trades) / len(trades)
            if trades else 0.0
        ),
    }


def write_outputs(out_dir: str, closed: list[dict[str, Any]], opened: list[dict[str, Any]], report: dict[str, Any]) -> None:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    trade_fields = [
        "symbol", "direction", "signal_time", "entry_time", "entry", "stop", "target",
        "exit_time", "exit_price", "exit_reason", "bars_held", "risk_pct", "cost_r",
        "volume_ratio", "momentum_pct", "btc_regime", "gross_r", "net_r",
    ]
    with (path / "trades.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=trade_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(closed, key=lambda x: x["exit_time"]))
    open_fields = [
        "symbol", "direction", "signal_time", "entry_time", "entry", "stop", "target",
        "mark_time", "mark_price", "risk_pct", "cost_r", "unrealized_net_r",
        "volume_ratio", "momentum_pct", "btc_regime",
    ]
    with (path / "open_trades.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=open_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(opened)
    (path / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (path / "report_fa.txt").write_text(format_report(report), encoding="utf-8")


def format_report(r: dict[str, Any]) -> str:
    s = r["stats"]
    pf = "∞" if s["profit_factor"] == 999.0 else ("N/A" if s["profit_factor"] is None else f"{s['profit_factor']:.2f}")
    lines = [
        "گزارش بک‌تست ۳۰ روزه | BTC Regime + EMA200 + TSMOM + Donchian",
        f"بازه UTC: {r['start_utc']} تا {r['end_utc']}",
        f"نمادهای بررسی‌شده: {r['symbols_loaded']} از {r['symbols_selected']} | خطای دانلود: {r['download_failures']}",
        f"معاملات بسته: {s['trades']} | برد: {s['wins']} | باخت: {s['losses']} | نرخ برد: {s['win_rate_pct']:.1f}%",
        f"سود خالص: {s['total_net_r']:+.2f}R | میانگین: {s['avg_net_r']:+.3f}R | PF: {pf} | افت سرمایه: {s['max_drawdown_r']:.2f}R",
        f"میانگین با دوبرابر هزینه: {s['double_cost_avg_net_r']:+.3f}R | معاملات باز: {r['open_trades']} (سود/زیان شناور: {r['open_unrealized_net_r']:+.2f}R)",
        f"Long: {r['by_direction']['LONG']['trades']} معامله، {r['by_direction']['LONG']['total_net_r']:+.2f}R | Short: {r['by_direction']['SHORT']['trades']} معامله، {r['by_direction']['SHORT']['total_net_r']:+.2f}R",
        f"بیشترین تعداد پوزیشن هم‌زمان: {r['max_concurrent_positions']}",
        "بهترین نمادها: " + (", ".join(f"{x['symbol']} {x['net_r']:+.1f}R" for x in r["best_symbols"]) or "ندارد"),
        "بدترین نمادها: " + (", ".join(f"{x['symbol']} {x['net_r']:+.1f}R" for x in r["worst_symbols"]) or "ندارد"),
        "",
        "قواعد: BTC چهارساعته EMA200 و مومنتوم۲۰؛ نماد یک‌ساعته EMA200 و مومنتوم۲۰؛ شکست Donchian۲۰ با حجم حداقل ۱.۲ برابر؛ SL=1.5 ATR؛ TP=3R؛ حداکثر نگهداری ۷۲ ساعت.",
        "ورود در Open کندل یک‌ساعته بعد از سیگنال؛ هزینه رفت‌وبرگشت طبق تنظیمات پروژه؛ در برخورد هم‌زمان SL و TP، حدضرر اول فرض شده است.",
        "محدودیت: نمادها بر اساس گردش مالی فعلی انتخاب شده‌اند؛ اسپرد تاریخی و تغییرات تاریخی فهرست نمادها در دسترس نیست.",
        "این اسکریپت فقط داده عمومی را می‌خواند و هیچ سفارش واقعی ثبت نمی‌کند.",
    ]
    return "\n".join(lines)


def run(days: float, symbols_count: int, out_dir: str, end_time: int | None,
        warmup_hours: int, request_delay: float) -> dict[str, Any]:
    client = KcexClient()
    enable_request_pacing(client, request_delay)
    end = int(end_time or time.time())
    start = end - int(days * 86400)
    warm_start = int((start - warmup_hours * HOUR) // HOUR * HOUR)
    contracts, _ = eligible_contracts(client.get_contracts())
    tickers: dict[str, dict[str, Any]] = {}
    for raw in client.get_tickers():
        ticker = normalize_ticker(raw)
        if ticker:
            tickers[ticker["symbol"]] = ticker
    ranked = sorted(
        (symbol for symbol in contracts
         if symbol in tickers and (tickers[symbol].get("turnover_usdt") or 0) >= config.MIN_24H_TURNOVER_USDT),
        key=lambda symbol: float(tickers[symbol].get("turnover_usdt") or 0.0),
        reverse=True,
    )
    chosen = ranked[:max(1, symbols_count)]
    if "BTCUSDT" in contracts and "BTCUSDT" not in chosen:
        chosen.append("BTCUSDT")
    if "BTCUSDT" not in chosen:
        raise RuntimeError("BTCUSDT is unavailable in the active KCEX USDT contracts; BTC regime cannot be built")

    start_label = datetime.fromtimestamp(start, timezone.utc).strftime("%Y-%m-%d %H:%M")
    end_label = datetime.fromtimestamp(end, timezone.utc).strftime("%Y-%m-%d %H:%M")
    print(f"DATE RANGE UTC | {start_label} -> {end_label} | rolling {days:g} days")
    print(f"UNIVERSE | {len(chosen)} symbols including BTCUSDT | warm-up {warmup_hours}h")

    data: dict[str, list[dict[str, float]]] = {}
    failed: list[str] = []
    for number, symbol in enumerate(chosen, 1):
        api_symbol = str(contracts[symbol]["_api_symbol"])
        try:
            candles = client.get_klines_range(api_symbol, "Min60", warm_start, end, chunk=900)
            candles = [x for x in candles if x["time"] + HOUR <= end]
            # De-duplicate and keep chronological order.
            unique = {int(x["time"]): x for x in candles}
            candles = [unique[t] for t in sorted(unique)]
            if len(candles) < EMA_PERIOD + 40:
                raise RuntimeError(f"only {len(candles)} hourly candles")
            data[symbol] = candles
            print(f"DATA {number}/{len(chosen)} | {symbol} | {len(candles)} hourly candles")
        except Exception as exc:  # noqa: BLE001
            failed.append(symbol)
            print(f"DOWNLOAD FAILED | {symbol} | {type(exc).__name__}: {exc}")

    if "BTCUSDT" not in data:
        raise RuntimeError("BTCUSDT hourly history could not be downloaded; aborting rather than fabricating a market regime")
    btc_close_times, btc_regime_values = btc_regimes(data["BTCUSDT"])
    if not any(btc_regime_values):
        print("WARNING | BTC 4h EMA200 regime unavailable or neutral for the selected history")

    all_closed: list[dict[str, Any]] = []
    all_open: list[dict[str, Any]] = []
    for symbol, candles in data.items():
        if symbol == "BTCUSDT":
            continue
        closed, opened = simulate_symbol(symbol, candles, start, end, btc_close_times, btc_regime_values)
        all_closed.extend(closed)
        all_open.extend(opened)
    all_closed.sort(key=lambda x: x["exit_time"])
    result_stats = stats(all_closed)
    by_direction: dict[str, dict[str, Any]] = {}
    for direction in ("LONG", "SHORT"):
        by_direction[direction] = stats([x for x in all_closed if x["direction"] == direction])
    symbol_totals: dict[str, float] = defaultdict(float)
    for trade in all_closed:
        symbol_totals[trade["symbol"]] += float(trade["net_r"])
    sorted_symbols = sorted(symbol_totals.items(), key=lambda x: x[1])
    best = [{"symbol": k, "net_r": v} for k, v in sorted_symbols[-5:][::-1]]
    worst = [{"symbol": k, "net_r": v} for k, v in sorted_symbols[:5]]
    concurrency_events: list[tuple[int, int]] = []
    for trade in all_closed:
        concurrency_events.append((int(trade["entry_time"]), 1))
        concurrency_events.append((int(trade["exit_time"]), -1))
    for trade in all_open:
        concurrency_events.append((int(trade["entry_time"]), 1))
        concurrency_events.append((int(trade["mark_time"]), -1))
    active_positions = peak_positions = 0
    for _timestamp, change in sorted(concurrency_events, key=lambda item: (item[0], item[1])):
        active_positions += change
        peak_positions = max(peak_positions, active_positions)

    report = {
        "strategy": "BTC 4h EMA200+TSMOM20; symbol 1h EMA200+TSMOM20+Donchian20+volume; ATR stop 1.5; target 3R",
        "start_time": start, "end_time": end,
        "start_utc": start_label, "end_utc": end_label,
        "days": days, "symbols_selected": len(chosen), "symbols_loaded": len(data),
        "download_failures": len(failed), "failed_symbols": failed,
        "open_trades": len(all_open),
        "open_unrealized_net_r": sum(float(x["unrealized_net_r"]) for x in all_open),
        "max_concurrent_positions": peak_positions,
        "stats": result_stats, "by_direction": by_direction,
        "best_symbols": best, "worst_symbols": worst,
        "cost_settings": {
            "taker_fee_pct_per_side": config.TAKER_FEE_PCT,
            "assumed_round_trip_slippage_pct": config.ASSUMED_SLIPPAGE_PCT,
        },
    }
    write_outputs(out_dir, all_closed, all_open, report)
    print(format_report(report))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="KCEX 30-day paper backtest; no live orders")
    parser.add_argument("--days", type=float, default=30.0)
    parser.add_argument("--symbols", type=int, default=40)
    parser.add_argument("--out", default="strategy_30d_out")
    parser.add_argument("--end-time", type=int, default=None)
    parser.add_argument("--warmup-hours", type=int, default=WARMUP_HOURS_DEFAULT)
    parser.add_argument("--request-delay", type=float, default=2.5)
    parser.add_argument("--telegram", action="store_true")
    args = parser.parse_args()
    if args.days <= 0 or args.symbols <= 0 or args.warmup_hours < 850 or args.request_delay < 0:
        parser.error("days/symbols must be positive, warmup-hours >= 850, request-delay >= 0")
    try:
        report = run(args.days, args.symbols, args.out, args.end_time, args.warmup_hours, args.request_delay)
    except Exception as exc:  # noqa: BLE001
        print(f"BACKTEST FAILED | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.telegram and os.getenv("TELEGRAM_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"):
        try:
            from telegram_sender import send_message
            send_message(format_report(report)[:3900])
        except Exception as exc:  # noqa: BLE001
            print(f"TELEGRAM ERROR | {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
