"""Track market alerts, pending pullback entries and staged TP/SL outcomes.

This repository is a read-only signal scanner: a TIME_EXIT closes the tracked
signal at the observed market price in the journal; it does not submit an
exchange order. The market-data client and any external execution service are
not called by this module.
"""
from __future__ import annotations

import time
from typing import Any

import config
import signal_log
from analysis_engine import LONG, SHORT
from state_manager import lock_symbol_after_sl

OPEN = "open"
PENDING = "pending"
CLOSED = "closed"
CANCELLED = "cancelled"
TERMINAL = {CLOSED, CANCELLED}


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
    return f"{symbol}:{direction}:{int(created_at * 1000)}"


def add_tracked(state: dict[str, Any], symbol: str, api_symbol: str, direction: str,
                risk: dict[str, float], batch_id: str | None = None,
                entry_type: str = "MARKET") -> str:
    tracked = state.setdefault("tracked_signals", {})
    now = time.time()
    entry_type = str(entry_type or "MARKET").upper()
    status = PENDING if entry_type == "LIMIT" else OPEN
    key = track_key(symbol, direction, now)
    tracked[key] = {
        "symbol": symbol, "api_symbol": api_symbol, "direction": direction,
        "entry_type": entry_type, "entry": float(risk["entry"]),
        "sl": float(risk["sl"]), "sl_initial": float(risk["sl"]),
        "tp1": float(risk["tp1"]), "tp2": float(risk["tp2"]), "tp3": float(risk["tp3"]),
        "status": status, "tp_hit": 0, "created_at": now,
        "activated_at": now if status == OPEN else None,
        "checked_until": now, "rev": now, "closed_at": None,
        "result": None, "exit_price": None, "batch_id": batch_id,
    }
    # Never discard a live/pending record to satisfy the history size cap.
    if len(tracked) > config.MAX_TRACKED_SIGNALS:
        closed = sorted(
            ((k, v) for k, v in tracked.items() if isinstance(v, dict) and v.get("status") in TERMINAL),
            key=lambda kv: float(kv[1].get("closed_at") or kv[1].get("created_at") or 0),
        )
        for old_key, _ in closed[:max(0, len(tracked) - config.MAX_TRACKED_SIGNALS)]:
            tracked.pop(old_key, None)
    return key


def open_signals(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tracked = state.get("tracked_signals", {})
    if not isinstance(tracked, dict):
        return {}
    return {k: v for k, v in tracked.items()
            if isinstance(v, dict) and v.get("status") == OPEN}


def live_signals(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tracked = state.get("tracked_signals", {})
    if not isinstance(tracked, dict):
        return {}
    return {k: v for k, v in tracked.items()
            if isinstance(v, dict) and v.get("status") in (OPEN, PENDING)}


def _bump_stat(state: dict[str, Any], name: str) -> None:
    stats = state.setdefault("stats", {})
    stats[name] = int(stats.get(name, 0)) + 1


def stats_line(state: dict[str, Any]) -> str:
    stats = state.get("stats", {}) or {}
    wins = int(stats.get("tp3", 0))
    losses = int(stats.get("sl", 0))
    be = int(stats.get("be", 0))
    total = wins + losses + be
    if total == 0:
        return ""
    return f"📈 آمار تجمعی: TP3={wins} | SL={losses} | خروج سربه‌سر/پله‌ای={be} | معاملات بسته={total}"


def _is_multi_target(sig: dict[str, Any]) -> bool:
    vals = [float(sig.get(f"tp{i}", 0.0)) for i in (1, 2, 3)]
    return not (abs(vals[0] - vals[1]) <= 1e-12 and abs(vals[1] - vals[2]) <= 1e-12)


def evaluate(sig: dict[str, Any], candles: list[dict[str, float]], now: float,
             step: float = 60.0) -> list[tuple[str, float, float]]:
    """Replay candles in order. When SL and TP are both touched, SL wins."""
    events: list[tuple[str, float, float]] = []
    direction = sig["direction"]
    start = float(sig.get("checked_until", sig.get("activated_at", sig.get("created_at", 0))))
    signal_created_at = float(sig.get("activated_at") or sig.get("created_at", start))
    multi = _is_multi_target(sig)

    for candle in sorted(candles, key=lambda x: float(x["time"])):
        t = float(candle["time"])
        if t < signal_created_at or t + step <= start:
            continue
        high, low = float(candle["high"]), float(candle["low"])
        if not multi:
            sl = float(sig.get("sl", sig.get("sl_initial", 0.0)))
            tp = float(sig["tp1"])
            stop_hit = low <= sl if direction == LONG else high >= sl
            tp_hit = high >= tp if direction == LONG else low <= tp
            if stop_hit:
                events.append(("SL", sl, t))
                sig["status"], sig["result"], sig["closed_at"] = CLOSED, "SL", now
                sig["exit_price"] = sl
                return events
            if tp_hit:
                sig["tp_hit"] = 1
                events.append(("TP", tp, t))
                sig["status"], sig["result"], sig["closed_at"] = CLOSED, "TP", now
                sig["exit_price"] = tp
                return events
            continue

        while True:
            sl, hit = float(sig["sl"]), int(sig.get("tp_hit", 0))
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
                name = "BE" if hit >= 1 and abs(sl - float(sig["entry"])) < 1e-12 else "SL"
                events.append((name, sl, t))
                sig["status"], sig["result"], sig["closed_at"] = CLOSED, name, now
                sig["exit_price"] = sl
                return events
            if tp_hit:
                hit += 1
                sig["tp_hit"] = hit
                events.append((f"TP{hit}", float(next_tp), t))
                if hit == 1 and config.TRACK_MOVE_SL_TO_BE_AFTER_TP1:
                    sig["sl"] = float(sig["entry"])
                    sig["sl_moved_candle"] = t
                if hit >= 3:
                    sig["status"], sig["result"], sig["closed_at"] = CLOSED, "TP3", now
                    sig["exit_price"] = float(next_tp)
                    return events
                # OHLC candles do not reveal the order of multiple target touches.
                # Record at most one partial target per candle to avoid optimistic fills.
                break
            break

    sig["checked_until"] = now
    return events


def _limit_activation(sig: dict[str, Any], candles: list[dict[str, float]],
                      live_price: float | None, now: float, step: float) -> tuple[bool, str | None]:
    """Activate at the first touched limit; cancel if target ran without entry."""
    direction = sig["direction"]
    entry = float(sig["entry"])
    target = float(sig["tp1"])
    created = float(sig.get("created_at", 0.0))
    for candle in sorted(candles, key=lambda x: float(x["time"])):
        t = float(candle["time"])
        if t < created:
            continue
        high, low = float(candle["high"]), float(candle["low"])
        touched = low <= entry if direction == LONG else high >= entry
        target_missed = high >= target if direction == LONG else low <= target
        # If both entry and target occur in one OHLC candle, sequence is unknown.
        # Conservatively cancel rather than assume the limit filled before TP.
        if target_missed:
            return False, "LIMIT_CANCELLED_TARGET_MISSED"
        if touched:
            sig["status"] = OPEN
            sig["activated_at"] = now
            sig["checked_until"] = now
            sig["rev"] = now
            # For a long, a candle that touches both entry and the lower stop
            # necessarily traversed the entry before the stop. The short case
            # is symmetric. Count it as a filled trade stopped in the same bar.
            stop = float(sig.get("sl", sig.get("sl_initial", 0.0)))
            stop_hit = low <= stop if direction == LONG else high >= stop
            if stop_hit:
                sig["activation_stop_hit"] = True
            return True, None

    if live_price is not None and live_price > 0:
        touched_now = live_price <= entry if direction == LONG else live_price >= entry
        target_missed_now = live_price >= target if direction == LONG else live_price <= target
        if target_missed_now:
            return False, "LIMIT_CANCELLED_TARGET_MISSED"
        if touched_now:
            sig["status"] = OPEN
            sig["activated_at"] = now
            sig["checked_until"] = now
            sig["rev"] = now
            stop = float(sig.get("sl", sig.get("sl_initial", 0.0)))
            stop_hit = live_price <= stop if direction == LONG else live_price >= stop
            if stop_hit:
                sig["activation_stop_hit"] = True
            return True, None
    return False, None


def limit_activation_message(sig: dict[str, Any]) -> str:
    direction = sig["direction"]
    emoji = "🟢" if direction == LONG else "🔴"
    return "\n".join([
        "━━━━━━━━━━━━━━━━━━━━━━",
        "✅ <b>سفارش لیمیت فعال شد؛ پیگیری معامله آغاز شد</b>",
        f"{emoji} <b>{sig['symbol']}</b> · {direction}",
        f"ورود │ <code>{_fmt(float(sig['entry']))}</code>",
        f"حد ضرر │ <code>{_fmt(float(sig['sl']))}</code>",
        f"TP1 │ <code>{_fmt(float(sig['tp1']))}</code>",
        f"TP2 │ <code>{_fmt(float(sig['tp2']))}</code>",
        f"TP3 │ <code>{_fmt(float(sig['tp3']))}</code>",
        f"⏱ مهلت پیگیری از زمان فعال‌شدن: {config.TRACK_MAX_HOURS:g} ساعت",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])


def limit_cancel_message(sig: dict[str, Any], reason: str) -> str:
    why = ("قیمت به تارگت رسید، بدون اینکه نقطه ورود لیمیت فعال شود."
           if reason == "LIMIT_CANCELLED_TARGET_MISSED"
           else "سفارش طی دو ساعت فعال نشد.")
    return "\n".join([
        "━━━━━━━━━━━━━━━━━━━━━━",
        "⛔ <b>سیگنال ورود لیمیت لغو شد</b>",
        f"<b>{sig['symbol']}</b> · {sig['direction']}",
        f"ورود مورد انتظار │ <code>{_fmt(float(sig['entry']))}</code>",
        why,
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])


def time_exit_message(sig: dict[str, Any], price: float) -> str:
    r = r_multiple(sig, "TIME_EXIT", price)
    pct = pnl_pct(sig["direction"], float(sig["entry"]), price)
    return "\n".join([
        "━━━━━━━━━━━━━━━━━━━━━━",
        "⌛ <b>مهلت دو ساعته تمام شد؛ نتیجه در قیمت بازار ثبت شد</b>",
        f"<b>{sig['symbol']}</b> · {sig['direction']}",
        f"قیمت خروج ثبت‌شده │ <code>{_fmt(price)}</code> ({pct:+.2f}٪)",
        f"تارگت‌های رسیده │ {int(sig.get('tp_hit', 0))}/3",
        f"نتیجه بر اساس خروج پله‌ای │ <b>{r:+.2f}R</b>",
        "ℹ️ این فقط خروج ثبت‌شده برای سیگنال است؛ ربات سفارش فروش/بستن پوزیشن واقعی به صرافی ارسال نمی‌کند.",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])


def build_event_message(sig: dict[str, Any], name: str, price: float,
                        state: dict[str, Any]) -> str:
    direction = sig["direction"]
    emoji = "🟢" if direction == LONG else "🔴"
    pct = pnl_pct(direction, float(sig["entry"]), price)
    head = {
        "TP": "✅ <b>هدف سود خورد؛ معامله بسته شد</b>",
        "TP1": "🎯 <b>هدف اول (TP1) خورد؛ ۴۰٪ خروج</b>",
        "TP2": "🎯🎯 <b>هدف دوم (TP2) خورد؛ ۳۰٪ دیگر خروج</b>",
        "TP3": "🏆 <b>هدف سوم (TP3) خورد؛ معامله کامل بسته شد</b>",
        "SL": "❌ <b>حد ضرر (SL) خورد؛ باقی معامله بسته شد</b>",
        "BE": "⚖️ <b>حد ضرر باقی‌مانده به نقطه ورود خورد</b>",
    }.get(name, f"<b>{name}</b>")
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━", head,
        f"{emoji} <b>{sig['symbol']}</b> · {direction}",
        f"ورود │ <code>{_fmt(float(sig['entry']))}</code>",
        f"قیمت رویداد │ <code>{_fmt(price)}</code> <b>({pct:+.2f}٪)</b>",
        f"تارگت‌های ثبت‌شده │ {int(sig.get('tp_hit', 0))}/3",
    ]
    if name in ("TP3", "SL", "BE"):
        lines.append(f"نتیجه تحقق‌یافته │ <b>{r_multiple(sig, str(sig.get('result') or name), price):+.2f}R</b>")
        summary = stats_line(state)
        if summary:
            lines.append(summary)
    lines.append("━━━━━━━━━━━━━━━━━━━━━━")
    return "\n".join(lines)


def r_multiple(sig: dict[str, Any], result: str, price: float) -> float:
    """Realized R for partial exits (40% / 30% / 30%) and the remaining size."""
    entry = float(sig["entry"])
    initial_sl = float(sig.get("sl_initial", sig.get("sl", entry)))
    risk = abs(entry - initial_sl)
    if risk <= 0:
        return 0.0
    direction_sign = 1.0 if sig["direction"] == LONG else -1.0
    if not _is_multi_target(sig):
        if result == "SL":
            return -1.0
        exit_price = float(sig.get("tp1", price)) if result == "TP" else price
        return direction_sign * (exit_price - entry) / risk

    allocations = tuple(float(x) for x in config.TP_ALLOCATION)
    if len(allocations) != 3:
        allocations = (0.40, 0.30, 0.30)
    realized = 0.0
    hit = max(0, min(3, int(sig.get("tp_hit", 0))))
    for idx in range(hit):
        target = float(sig[f"tp{idx + 1}"])
        target_r = direction_sign * (target - entry) / risk
        realized += allocations[idx] * target_r
    remaining = max(0.0, 1.0 - sum(allocations[:hit]))
    if result == "SL":
        realized -= remaining
    elif result in ("BE", "TP3"):
        # After TP1 the remaining stop is at entry; TP3 already realizes all legs.
        pass
    elif result in ("TIME_EXIT", "EXPIRED"):
        realized += remaining * direction_sign * (price - entry) / risk
    return realized


def finalize_close(key: str, sig: dict[str, Any], price: float) -> None:
    """Persist a final trade/cancel result to the CSV journal once."""
    if sig.get("logged"):
        return
    sig["logged"] = True
    result = str(sig.get("result") or "")
    if result.startswith("LIMIT_CANCELLED"):
        realized = None
    else:
        exit_price = float(sig.get("exit_price") or price)
        realized = r_multiple(sig, result, exit_price)
    try:
        signal_log.set_result(key, result, realized, int(sig.get("tp_hit", 0)))
    except Exception as exc:
        print(f"SIGNAL LOG ERROR | {sig.get('symbol')}: {type(exc).__name__}: {exc}")


def _batch_summary(state: dict[str, Any], batch_id: str) -> str | None:
    tracked = state.get("tracked_signals", {})
    rows = [(k, v) for k, v in tracked.items()
            if isinstance(v, dict) and str(v.get("batch_id") or "") == batch_id]
    if not rows or any(sig.get("status") not in TERMINAL for _, sig in rows):
        return None

    wins = losses = flats = cancelled = 0
    total_r = 0.0
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━",
        "📊 <b>گزارش نهایی دوره سیگنال‌ها</b>",
        f"تعداد فرصت‌های انتخاب‌شده: <b>{len(rows)}</b>",
    ]
    for _, sig in rows:
        result = str(sig.get("result") or "نامشخص")
        if result.startswith("LIMIT_CANCELLED"):
            cancelled += 1
            label = "لیمیت فعال نشد / لغو شد"
            lines.append(f"• {sig['symbol']} · {sig['direction']} · <b>{label}</b>")
            continue
        price = float(sig.get("exit_price") or sig.get("entry") or 0.0)
        r = r_multiple(sig, result, price)
        total_r += r
        if r > 1e-9:
            wins += 1
        elif r < -1e-9:
            losses += 1
        else:
            flats += 1
        label_map = {
            "TP3": "TP3 کامل", "SL": "حد ضرر", "BE": f"پس از TP{int(sig.get('tp_hit', 0))} سربه‌سر",
            "TIME_EXIT": "خروج بازار پس از ۲ ساعت", "TP": "تارگت",
        }
        label = label_map.get(result, result)
        lines.append(f"• {sig['symbol']} · {sig['direction']} · {label} · <b>{r:+.2f}R</b>")

    completed_trades = len(rows) - cancelled
    lines.extend([
        "",
        f"معاملات فعال‌شده: <b>{completed_trades}</b> | لیمیت‌های لغوشده: <b>{cancelled}</b>",
        f"مثبت: <b>{wins}</b> | منفی: <b>{losses}</b> | سربه‌سر: <b>{flats}</b>",
        f"مجموع نتیجه تحقق‌یافته: <b>{total_r:+.2f}R</b>",
        "✅ این دوره بسته شد؛ اسکن بعدی می‌تواند سیگنال‌های تازه انتخاب کند.",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])
    return "\n".join(lines)


def _complete_batch_if_ready(state: dict[str, Any], send: Any) -> int:
    batch_id = state.get("active_batch_id")
    if not batch_id:
        return 0
    message = _batch_summary(state, str(batch_id))
    if message is None:
        # Remove stale batch pointers only when no records remain at all.
        tracked = state.get("tracked_signals", {})
        if not any(isinstance(v, dict) and v.get("batch_id") == batch_id for v in tracked.values()):
            state["active_batch_id"] = None
        return 0
    try:
        send(message)
    except Exception as exc:
        print(f"BATCH SUMMARY TELEGRAM ERROR | {type(exc).__name__}: {exc}")
        return 0
    state["last_completed_batch_id"] = str(batch_id)
    state["active_batch_id"] = None
    return 1


def check_tracked(state: dict[str, Any], client: Any, tickers: dict[str, dict[str, Any]],
                  send: Any) -> int:
    """Check pending/active signals, time-close after 2h, then report a finished batch."""
    sent = 0
    now = time.time()
    for key, sig in list(live_signals(state).items()):
        step = 60.0
        api_symbol = str(sig.get("api_symbol") or sig["symbol"])
        reference_time = float(sig.get("checked_until", sig.get("created_at", now)))
        minutes = int(max(0.0, now - reference_time) / 60.0) + 10
        try:
            try:
                candles = client.get_klines(api_symbol, "Min1", min(400, max(100, minutes)))
            except Exception:
                step = 300.0
                candles = client.get_klines(api_symbol, "Min5", 120)
        except Exception as exc:
            print(f"TRACK KLINE ERROR | {sig.get('symbol')}: {type(exc).__name__}")
            candles = []

        live = (tickers.get(sig["symbol"]) or {}).get("last_price")
        try:
            live_price = float(live) if live is not None and float(live) > 0 else None
        except (TypeError, ValueError):
            live_price = None
        if live_price is None and candles:
            live_price = float(candles[-1].get("close", sig["entry"]))

        if sig.get("status") == PENDING:
            activated, cancel_reason = _limit_activation(sig, candles, live_price, now, step)
            if activated:
                try:
                    send(limit_activation_message(sig))
                    sent += 1
                    time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
                except Exception as exc:
                    print(f"TRACK TELEGRAM ERROR | limit activation {sig['symbol']}: {type(exc).__name__}: {exc}")
                # The limit was touched; the two-hour trade timer starts now.
                sig["rev"] = now
                print(f"LIMIT ACTIVATED | {sig['symbol']} {sig['direction']} entry={sig['entry']}")
                if sig.pop("activation_stop_hit", False):
                    # Do not lose an SL touch in the same candle that filled a
                    # limit. The limit crossed entry on its way to the stop.
                    sig["status"] = CLOSED
                    sig["result"] = "SL"
                    sig["closed_at"] = now
                    sig["exit_price"] = float(sig.get("sl", sig["sl_initial"]))
                    _bump_stat(state, "sl")
                    state["loss_streak"] = int(state.get("loss_streak", 0)) + 1
                    lock_symbol_after_sl(state, sig["symbol"])
                    try:
                        send(build_event_message(sig, "SL", float(sig["exit_price"]), state))
                        sent += 1
                    except Exception as exc:
                        print(f"TRACK TELEGRAM ERROR | immediate limit SL {sig['symbol']}: {type(exc).__name__}: {exc}")
                    finalize_close(key, sig, float(sig["exit_price"]))
                continue
            if cancel_reason is None and now - float(sig.get("created_at", now)) >= config.PENDING_LIMIT_MAX_HOURS * 3600:
                cancel_reason = "LIMIT_CANCELLED_TIMEOUT"
            if cancel_reason:
                sig["status"] = CANCELLED
                sig["result"] = cancel_reason
                sig["closed_at"] = now
                sig["exit_price"] = live_price
                sig["rev"] = now
                try:
                    send(limit_cancel_message(sig, cancel_reason))
                    sent += 1
                except Exception as exc:
                    print(f"TRACK TELEGRAM ERROR | limit cancel {sig['symbol']}: {type(exc).__name__}: {exc}")
                finalize_close(key, sig, float(live_price or sig["entry"]))
                continue
            sig["checked_until"] = now
            sig["rev"] = now
            continue

        # Append a point-in-time price observation; OHLC range is zero-width and
        # cannot manufacture an intrabar TP/SL excursion.
        active_candles = list(candles)
        if live_price is not None:
            active_candles.append({
                "time": now - step, "high": live_price, "low": live_price,
                "open": live_price, "close": live_price, "volume": 0.0,
            })
        events = evaluate(sig, active_candles, now, step)
        sig["rev"] = now

        for name, price, _event_time in events:
            if name in ("TP", "TP1", "TP2", "TP3"):
                _bump_stat(state, name.lower())
                state["loss_streak"] = 0
            elif name == "SL":
                _bump_stat(state, "sl")
                state["loss_streak"] = int(state.get("loss_streak", 0)) + 1
                lock_symbol_after_sl(state, sig["symbol"])
            elif name == "BE":
                _bump_stat(state, "be")
                state["loss_streak"] = 0
            try:
                send(build_event_message(sig, name, price, state))
                sent += 1
                time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
            except Exception as exc:
                print(f"TRACK TELEGRAM ERROR | {sig['symbol']}: {type(exc).__name__}: {exc}")

        # Time exit is based on actual activation time, not the original alert time.
        activated_at = float(sig.get("activated_at") or sig.get("created_at", now))
        if sig.get("status") == OPEN and now - activated_at >= config.TRACK_MAX_HOURS * 3600:
            exit_price = live_price
            if exit_price is not None:
                sig["status"] = CLOSED
                sig["result"] = "TIME_EXIT"
                sig["closed_at"] = now
                sig["exit_price"] = float(exit_price)
                sig["rev"] = now
                try:
                    send(time_exit_message(sig, float(exit_price)))
                    sent += 1
                except Exception as exc:
                    print(f"TRACK TELEGRAM ERROR | time exit {sig['symbol']}: {type(exc).__name__}: {exc}")

        if sig.get("status") == CLOSED:
            price = float(sig.get("exit_price") or (events[-1][1] if events else live_price or sig["entry"]))
            finalize_close(key, sig, price)
        if events or sig.get("status") in TERMINAL:
            print(f"TRACK UPDATE | {sig['symbol']} {sig['direction']} events={[e[0] for e in events]} status={sig['status']}")

    if int(state.get("loss_streak", 0)) >= config.LOSS_STREAK_PAUSE_COUNT:
        streak = int(state["loss_streak"])
        state["pause_until"] = now + config.LOSS_STREAK_PAUSE_MINUTES * 60
        state["loss_streak"] = 0
        print(f"LOSS STREAK PAUSE | {streak} stops in a row; new signals paused")

    prune_closed(state)
    sent += _complete_batch_if_ready(state, send)
    return sent


def prune_closed(state: dict[str, Any]) -> None:
    tracked = state.get("tracked_signals", {})
    if not isinstance(tracked, dict):
        return
    cutoff = time.time() - config.TRACK_CLOSED_KEEP_HOURS * 3600
    active_batch = state.get("active_batch_id")
    for key, sig in list(tracked.items()):
        if not isinstance(sig, dict):
            continue
        if sig.get("status") in TERMINAL and sig.get("batch_id") != active_batch:
            if float(sig.get("closed_at") or 0) < cutoff:
                tracked.pop(key, None)
