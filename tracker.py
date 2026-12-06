"""Open-signal tracking: announce TP1/TP2/TP3, stop-loss, expiry and reversals."""
from __future__ import annotations

import time
from typing import Any

import config
import signal_log
from analysis_engine import LONG, SHORT
from state_manager import lock_symbol_after_sl

OPEN = "open"
CLOSED = "closed"


def _fmt(value: float) -> str:
    value = float(value)
    if value >= 1000:
        return f"{value:,.2f}"
    if value >= 1:
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return f"{value:.10f}".rstrip("0").rstrip(".")


def pnl_pct(direction: str, entry: float, price: float) -> float:
    if entry <= 0:
        return 0.0
    raw = (price / entry - 1.0) * 100.0
    return raw if direction == LONG else -raw


def track_key(symbol: str, direction: str, created_at: float) -> str:
    return f"{symbol}:{direction}:{int(created_at)}"


def add_tracked(state: dict[str, Any], symbol: str, api_symbol: str, direction: str,
                risk: dict[str, float]) -> str:
    tracked = state.setdefault("tracked_signals", {})
    now = time.time()
    key = track_key(symbol, direction, now)
    tracked[key] = {
        "symbol": symbol, "api_symbol": api_symbol, "direction": direction,
        "entry": float(risk["entry"]), "sl": float(risk["sl"]), "sl_initial": float(risk["sl"]),
        "tp1": float(risk["tp1"]), "tp2": float(risk["tp2"]), "tp3": float(risk["tp3"]),
        "status": OPEN, "tp_hit": 0, "created_at": now, "checked_until": now,
        "rev": now, "closed_at": None, "result": None,
    }
    # Hard size cap: drop the oldest closed records, then the oldest open ones.
    if len(tracked) > config.MAX_TRACKED_SIGNALS:
        ordered = sorted(tracked.items(), key=lambda kv: (kv[1].get("status") == OPEN, kv[1].get("created_at", 0)))
        for old_key, _ in ordered[: len(tracked) - config.MAX_TRACKED_SIGNALS]:
            tracked.pop(old_key, None)
    return key


def open_signals(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tracked = state.get("tracked_signals", {})
    if not isinstance(tracked, dict):
        return {}
    return {k: v for k, v in tracked.items() if isinstance(v, dict) and v.get("status") == OPEN}


def _bump_stat(state: dict[str, Any], name: str) -> None:
    stats = state.setdefault("stats", {})
    stats[name] = int(stats.get(name, 0)) + 1


def stats_line(state: dict[str, Any]) -> str:
    stats = state.get("stats", {}) or {}
    if config.SINGLE_TARGET_MODE:
        wins, losses = int(stats.get("tp", 0)), int(stats.get("sl", 0))
        total = wins + losses
        if total == 0:
            return ""
        return f"📈 آمار: مثبت = {wins} | منفی = {losses} | کل = {total} | نرخ برد = {wins / total * 100:.0f}٪"
    reached_tp1 = int(stats.get("tp1", 0))
    back_to_entry = int(stats.get("be", 0))
    stopped = int(stats.get("sl", 0))
    total = reached_tp1 + stopped
    if total == 0:
        return ""
    return (
        f"📈 آمار: رسیده به TP1 = {reached_tp1} (برگشت به ورود: {back_to_entry}) "
        f"| استاپ = {stopped} | کل = {total}"
    )


def evaluate(sig: dict[str, Any], candles: list[dict[str, float]], now: float,
             step: float = 60.0) -> list[tuple[str, float, float]]:
    """Replay finished candles in time order.

    Returns events as (name, price, time). Within one candle the stop is
    assumed to be hit before any target (conservative).
    """
    events: list[tuple[str, float, float]] = []
    direction = sig["direction"]
    start = float(sig.get("checked_until", sig.get("created_at", 0)))
    single = bool(getattr(config, "SINGLE_TARGET_MODE", False))
    for candle in candles:
        t = float(candle["time"])
        if t + step <= start:  # candle finished before the last check
            continue
        high, low = float(candle["high"]), float(candle["low"])
        if single:
            # One target, one stop. Stop wins when both are inside one candle (conservative).
            sl, tp = float(sig["sl_initial"] if "sl_initial" in sig else sig["sl"]), float(sig["tp1"])
            if direction == LONG:
                stop_hit, tp_hit = low <= sl, high >= tp
            else:
                stop_hit, tp_hit = high >= sl, low <= tp
            if stop_hit:
                events.append(("SL", sl, t))
                sig["status"], sig["result"], sig["closed_at"] = CLOSED, "SL", now
                return events
            if tp_hit:
                sig["tp_hit"] = 1
                events.append(("TP", tp, t))
                sig["status"], sig["result"], sig["closed_at"] = CLOSED, "TP", now
                return events
            continue
        while True:
            sl, hit = float(sig["sl"]), int(sig["tp_hit"])
            # After the stop was moved to break-even inside a candle, that candle
            # (and earlier ones) cannot be used to test the new stop.
            moved_at = sig.get("sl_moved_candle")
            stop_testable = moved_at is None or t > float(moved_at)
            if direction == LONG:
                stop_hit = stop_testable and low <= sl
                next_tp = float(sig[f"tp{hit + 1}"]) if hit < 3 else None
                tp_hit = next_tp is not None and high >= next_tp
            else:
                stop_hit = stop_testable and high >= sl
                next_tp = float(sig[f"tp{hit + 1}"]) if hit < 3 else None
                tp_hit = next_tp is not None and low <= next_tp
            if stop_hit:
                name = "BE" if (hit >= 1 and abs(sl - float(sig["entry"])) < 1e-12) else "SL"
                events.append((name, sl, t))
                sig["status"] = CLOSED
                sig["result"] = name
                sig["closed_at"] = now
                return events
            if tp_hit:
                hit += 1
                sig["tp_hit"] = hit
                events.append((f"TP{hit}", float(next_tp), t))
                if hit == 1 and config.TRACK_MOVE_SL_TO_BE_AFTER_TP1:
                    sig["sl"] = float(sig["entry"])
                    sig["sl_moved_candle"] = t
                if hit >= 3:
                    sig["status"] = CLOSED
                    sig["result"] = "TP3"
                    sig["closed_at"] = now
                    return events
                continue  # the same candle may also reach the following target
            break
    sig["checked_until"] = now
    return events


def build_event_message(sig: dict[str, Any], name: str, price: float, state: dict[str, Any]) -> str:
    direction = sig["direction"]
    emoji = "🟢" if direction == LONG else "🔴"
    pct = pnl_pct(direction, float(sig["entry"]), price)
    head = {
        "TP": "✅ <b>هدف سود خورد (مثبت)</b>",
        "TP1": "🎯 <b>هدف اول (TP1) خورد</b>",
        "TP2": "🎯🎯 <b>هدف دوم (TP2) خورد</b>",
        "TP3": "🏆 <b>هدف سوم (TP3) خورد — معامله کامل بسته شد</b>",
        "SL": "❌ <b>حد ضرر (SL) خورد (منفی)</b>",
        "BE": "⚖️ <b>قیمت به نقطه ورود برگشت (سربه‌سر)</b>",
    }[name]
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━",
        head,
        f"{emoji} <b>{sig['symbol']}</b> · {direction}",
        f"ورود │ <code>{_fmt(sig['entry'])}</code>",
        f"قیمت رویداد │ <code>{_fmt(price)}</code> <b>({pct:+.2f}%)</b>",
    ]
    if name == "TP1" and config.TRACK_MOVE_SL_TO_BE_AFTER_TP1 and not config.SINGLE_TARGET_MODE:
        lines.append("💡 پیشنهاد: حد ضرر را به نقطه ورود ببرید (ریسک‌فری).")
    if name == "BE":
        lines.append("پس از TP1، حد ضرر روی نقطه ورود بود؛ ضرری ثبت نشد.")
    summary = stats_line(state)
    if summary and name in ("TP", "TP3", "SL", "BE"):
        lines.append(summary)
    lines.append("━━━━━━━━━━━━━━━━━━━━━━")
    return "\n".join(lines)


def reversal_message(sig: dict[str, Any], new_direction: str, price: float) -> str:
    pct = pnl_pct(sig["direction"], float(sig["entry"]), price)
    return "\n".join([
        "━━━━━━━━━━━━━━━━━━━━━━",
        "🔄 <b>سیگنال برعکس شد — پیشنهاد بستن معامله قبلی</b>",
        f"<b>{sig['symbol']}</b> · معامله باز: {sig['direction']} → سیگنال جدید: {new_direction}",
        f"قیمت فعلی │ <code>{_fmt(price)}</code> <b>({pct:+.2f}%)</b> نسبت به ورود",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])


def expiry_message(sig: dict[str, Any], price: float) -> str:
    pct = pnl_pct(sig["direction"], float(sig["entry"]), price)
    return "\n".join([
        "━━━━━━━━━━━━━━━━━━━━━━",
        f"⌛ <b>پیگیری پایان یافت (بدون برخورد به SL/TP نهایی)</b>",
        f"<b>{sig['symbol']}</b> · {sig['direction']} · TP رسیده: {int(sig.get('tp_hit', 0))}",
        f"قیمت فعلی │ <code>{_fmt(price)}</code> <b>({pct:+.2f}%)</b>",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])


def r_multiple(sig: dict[str, Any], result: str, price: float) -> float:
    """Outcome in R (1R = initial stop distance); full position held to the final result."""
    entry = float(sig["entry"])
    risk = abs(entry - float(sig.get("sl_initial", sig["sl"])))
    if risk <= 0:
        return 0.0
    if result == "SL":
        return -1.0
    if result == "BE":
        return 0.0
    if result == "TP":
        price = float(sig["tp1"])
    move = (price - entry) if sig["direction"] == LONG else (entry - price)
    return move / risk


def finalize_close(key: str, sig: dict[str, Any], price: float) -> None:
    """Write the final result of a closed signal to the CSV journal (once)."""
    if sig.get("logged"):
        return
    sig["logged"] = True
    result = str(sig.get("result") or "")
    price = float(sig["tp3"]) if result == "TP3" else (float(sig["tp1"]) if result == "TP" else float(price))
    try:
        signal_log.set_result(key, result, r_multiple(sig, result, price), int(sig.get("tp_hit", 0)))
    except Exception as exc:
        print(f"SIGNAL LOG ERROR | {sig.get('symbol')}: {type(exc).__name__}: {exc}")


def _utc_day(ts: float) -> int:
    return int(ts // 86400)


def add_day_r(state: dict[str, Any], r_value: float, now: float) -> bool:
    """Accumulate realised R for the UTC day. Returns True when the daily loss limit is hit."""
    day = _utc_day(now)
    book = state.get("day_r")
    if not isinstance(book, dict) or book.get("day") != day:
        book = {"day": day, "r": 0.0}
    book["r"] = float(book.get("r", 0.0)) + float(r_value)
    state["day_r"] = book
    if config.DAILY_LOSS_LIMIT_R > 0 and book["r"] <= -config.DAILY_LOSS_LIMIT_R:
        until = (day + 1) * 86400.0
        if float(state.get("pause_until") or 0) < until:
            state["pause_until"] = until
            print(f"DAILY LOSS LIMIT | {book['r']:.1f}R today; signals paused until next UTC day")
            return True
    return False


def pause_message(streak: int, minutes: int) -> str:
    return "\n".join([
        "━━━━━━━━━━━━━━━━━━━━━━",
        f"⏸ <b>توقف موقت سیگنال‌دهی</b>",
        f"{streak} حد ضرر پشت‌سرهم خورد؛ برای {minutes} دقیقه سیگنال جدید ارسال نمی‌شود.",
        "پیگیری معاملات باز ادامه دارد.",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])


def check_tracked(state: dict[str, Any], client: Any, tickers: dict[str, dict[str, Any]],
                  send: Any) -> int:
    """Check every open signal; send one Telegram message per event. Returns messages sent."""
    sent = 0
    now = time.time()
    for key, sig in list(open_signals(state).items()):
        step = 60.0
        api_symbol = str(sig.get("api_symbol") or sig["symbol"])
        minutes = int((now - float(sig.get("checked_until", sig["created_at"]))) / 60.0) + 10
        try:
            try:
                candles = client.get_klines(api_symbol, "Min1", min(400, max(100, minutes)))
            except Exception:
                step = 300.0
                candles = client.get_klines(api_symbol, "Min5", 120)
        except Exception as exc:  # fall back to ticker price only
            print(f"TRACK KLINE ERROR | {sig.get('symbol')}: {type(exc).__name__}")
            candles = []
            last = (tickers.get(sig["symbol"]) or {}).get("last_price")
            if last:
                candles = [{"time": now - 30, "high": float(last), "low": float(last),
                            "open": float(last), "close": float(last), "volume": 0.0}]
        # Also include the live price as a pseudo-candle so a spike since the last close counts.
        live = (tickers.get(sig["symbol"]) or {}).get("last_price")
        if live:
            candles = list(candles) + [{"time": now - 30, "high": float(live), "low": float(live),
                                         "open": float(live), "close": float(live), "volume": 0.0}]
        events = evaluate(sig, candles, now, step)
        sig["rev"] = now
        for name, price, _t in events:
            if name == "TP":
                _bump_stat(state, "tp")
            elif name == "TP1":
                _bump_stat(state, "tp1")
            elif name == "SL":
                _bump_stat(state, "sl")
            elif name == "BE":
                _bump_stat(state, "be")
            if name == "SL":
                state["loss_streak"] = int(state.get("loss_streak", 0)) + 1
                lock_symbol_after_sl(state, sig["symbol"])
            elif name in ("TP", "TP1", "TP2", "TP3"):
                state["loss_streak"] = 0
            try:
                send(build_event_message(sig, name, price, state))
                sent += 1
                time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
            except Exception as exc:
                print(f"TRACK TELEGRAM ERROR | {sig['symbol']}: {type(exc).__name__}: {exc}")
        if sig["status"] == OPEN and now - float(sig["created_at"]) > config.TRACK_MAX_HOURS * 3600:
            sig["status"] = CLOSED
            sig["result"] = "EXPIRED"
            sig["closed_at"] = now
            price = float(live) if live else float(sig["entry"])
            if config.NOTIFY_EXPIRY:
                try:
                    send(expiry_message(sig, price))
                    sent += 1
                except Exception as exc:
                    print(f"TRACK TELEGRAM ERROR | {sig['symbol']}: {type(exc).__name__}: {exc}")
        if sig["status"] == CLOSED:
            last_price = events[-1][1] if events else (float(live) if live else float(sig["entry"]))
            finalize_close(key, sig, last_price)
            result_name = str(sig.get("result") or "")
            if result_name in ("TP", "SL", "TP3", "BE", "EXPIRED"):
                priced = float(sig["tp3"]) if result_name == "TP3" else (float(sig["tp1"]) if result_name == "TP" else last_price)
                add_day_r(state, r_multiple(sig, result_name, priced), now)
        if events or sig["status"] == CLOSED:
            print(f"TRACK UPDATE | {sig['symbol']} {sig['direction']} events={[e[0] for e in events]} status={sig['status']}")
    if int(state.get("loss_streak", 0)) >= config.LOSS_STREAK_PAUSE_COUNT:
        streak = int(state["loss_streak"])
        state["pause_until"] = now + config.LOSS_STREAK_PAUSE_MINUTES * 60
        state["loss_streak"] = 0
        print(f"LOSS STREAK PAUSE | {streak} stops in a row; new signals paused")
        if config.NOTIFY_PAUSE:
            try:
                send(pause_message(streak, config.LOSS_STREAK_PAUSE_MINUTES))
                sent += 1
            except Exception as exc:
                print(f"TRACK TELEGRAM ERROR | pause: {type(exc).__name__}: {exc}")
    prune_closed(state)
    return sent


def prune_closed(state: dict[str, Any]) -> None:
    tracked = state.get("tracked_signals", {})
    if not isinstance(tracked, dict):
        return
    cutoff = time.time() - config.TRACK_CLOSED_KEEP_HOURS * 3600
    for key, sig in list(tracked.items()):
        if isinstance(sig, dict) and sig.get("status") == CLOSED and float(sig.get("closed_at") or 0) < cutoff:
            tracked.pop(key, None)
