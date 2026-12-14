"""End-of-day handling: close every open trade, cancel unfilled limits, report the day's results.

The "day" follows config.DAY_UTC_OFFSET_MINUTES (default Tehran, UTC+03:30). At DAY_END_LOCAL
(default 23:50) every trade of that day that is still open is closed at the live price, unfilled
limit orders are cancelled, and one report is sent. The report is sent once per day.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

import config
import tracker
from analysis_engine import LONG

TIME_EXIT = "TIME_EXIT"
DAY_CANCEL = "LIMIT_CANCELLED_DAY_END"


def _local(ts: float) -> datetime:
    tz = timezone(timedelta(minutes=int(config.DAY_UTC_OFFSET_MINUTES)))
    return datetime.fromtimestamp(ts, tz)


def day_key(ts: float) -> str:
    return _local(ts).strftime("%Y-%m-%d")


def _cutoff_minutes() -> int:
    try:
        hour, minute = config.DAY_END_LOCAL.split(":")
        return max(0, min(1439, int(hour) * 60 + int(minute)))
    except (ValueError, AttributeError):
        return 23 * 60 + 50


def in_closing_window(now: float | None = None) -> bool:
    """True from the day-end time until midnight: no new signals are opened in that window."""
    local = _local(now if now is not None else time.time())
    return local.hour * 60 + local.minute >= _cutoff_minutes()


def _signal_day(sig: dict[str, Any]) -> str:
    return day_key(float(sig.get("created_at") or 0.0))


def due_days(state: dict[str, Any], now: float | None = None) -> list[str]:
    """Days that have trades, were not reported yet, and whose day-end has passed."""
    now = now if now is not None else time.time()
    today = day_key(now)
    reported = set(str(x) for x in state.get("reported_days", []) if x)
    days = {_signal_day(s) for s in state.get("tracked_signals", {}).values() if isinstance(s, dict)}
    due = []
    for day in sorted(days):
        if day in reported:
            continue
        if day < today or (day == today and in_closing_window(now)):
            due.append(day)
    return due


def _fmt(value: float) -> str:
    value = float(value)
    if value >= 1000:
        return f"{value:,.2f}"
    if value >= 1:
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return f"{value:.10f}".rstrip("0").rstrip(".")


def _close_at_day_end(state: dict[str, Any], key: str, sig: dict[str, Any],
                      price: float, now: float, send: Any) -> int:
    """Close or cancel one trade at day end and announce it. Returns messages sent."""
    sent = 0
    sig["closed_at"], sig["rev"] = now, now
    if sig.get("status") == tracker.PENDING:
        sig["status"], sig["result"], sig["exit_price"] = tracker.CANCELLED, DAY_CANCEL, price
        text = "\n".join([
            "━━━━━━━━━━━━━━━━━━━━━━",
            "⏰ <b>پایان روز؛ سفارش لیمیت فعال نشده لغو شد</b>",
            f"<b>{sig['symbol']}</b> · {sig['direction']} · ورود <code>{_fmt(float(sig['entry']))}</code>",
            "━━━━━━━━━━━━━━━━━━━━━━",
        ])
    else:
        sig["status"], sig["result"], sig["exit_price"] = tracker.CLOSED, TIME_EXIT, price
        tracker._bump_stat(state, "day_end")
        text = tracker.build_event_message(sig, TIME_EXIT, price, state)
    try:
        send(text)
        sent += 1
        time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
    except Exception as exc:
        print(f"DAY END TELEGRAM ERROR | {sig.get('symbol')}: {type(exc).__name__}: {exc}")
    tracker.finalize_close(key, sig, price)
    return sent


_LABELS = {
    "TP1": "TP1", "TP2": "TP2", "TP3": "TP3 کامل", "SL": "حد ضرر", "TP": "تارگت",
    "BE": "سربه‌سر پس از تارگت", TIME_EXIT: "بسته‌شدن پایان روز",
}


def build_report(state: dict[str, Any], day: str) -> str:
    rows = [(k, s) for k, s in state.get("tracked_signals", {}).items()
            if isinstance(s, dict) and _signal_day(s) == day]
    rows.sort(key=lambda kv: float(kv[1].get("created_at") or 0))
    lines = ["━━━━━━━━━━━━━━━━━━━━━━", f"📅 <b>گزارش روز {day}</b>"]
    total_r, wins, losses, flats, cancelled = 0.0, 0, 0, 0, 0
    best: tuple[float, str] | None = None
    worst: tuple[float, str] | None = None
    for _key, sig in rows:
        result = str(sig.get("result") or "")
        emoji = "🟢" if sig.get("direction") == LONG else "🔴"
        name = f"{emoji} {sig['symbol']}"
        if result.startswith("LIMIT_CANCELLED") or sig.get("status") == tracker.CANCELLED:
            cancelled += 1
            lines.append(f"• {name} · لیمیت فعال نشد")
            continue
        if sig.get("status") != tracker.CLOSED:
            continue
        price = float(sig.get("exit_price") or sig.get("entry") or 0.0)
        r = tracker.r_multiple(sig, result, price)
        total_r += r
        if r > 1e-9:
            wins += 1
        elif r < -1e-9:
            losses += 1
        else:
            flats += 1
        if best is None or r > best[0]:
            best = (r, sig["symbol"])
        if worst is None or r < worst[0]:
            worst = (r, sig["symbol"])
        label = _LABELS.get(result, result)
        if result == TIME_EXIT and int(sig.get("tp_hit", 0)) > 0:
            label += f" (پس از TP{int(sig['tp_hit'])})"
        lines.append(f"• {name} · {label} · <b>{r:+.2f}R</b>")
    closed = wins + losses + flats
    lines.append("")
    if closed == 0:
        lines.append("معامله بسته‌شده‌ای در این روز نبود.")
    else:
        win_rate = wins / closed * 100.0
        lines += [
            f"معاملات: <b>{closed}</b> | سود: <b>{wins}</b> | ضرر: <b>{losses}</b> | سربه‌سر: <b>{flats}</b>"
            + (f" | لیمیت لغوشده: <b>{cancelled}</b>" if cancelled else ""),
            f"درصد موفقیت: <b>{win_rate:.0f}%</b>",
            f"مجموع نتیجه روز: <b>{total_r:+.2f}R</b>",
        ]
        if best and worst and len(rows) > 1:
            lines.append(f"بهترین: {best[1]} ({best[0]:+.2f}R) | بدترین: {worst[1]} ({worst[0]:+.2f}R)")
    lines.append("R یعنی ضریب ریسک؛ ۱R برابر فاصله ورود تا حد ضرر.")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━")
    return "\n".join(lines)


def run_day_end(state: dict[str, Any], tickers: dict[str, dict[str, Any]], client: Any,
                send: Any, now: float | None = None) -> int:
    """Close the trades of every due day and send one report per day. Returns messages sent."""
    now = now if now is not None else time.time()
    sent = 0
    for day in due_days(state, now):
        for key, sig in list(state.get("tracked_signals", {}).items()):
            if not isinstance(sig, dict) or _signal_day(sig) != day:
                continue
            if sig.get("status") not in (tracker.OPEN, tracker.PENDING):
                continue
            price = None
            live = (tickers.get(sig["symbol"]) or {}).get("last_price")
            try:
                price = float(live) if live is not None and float(live) > 0 else None
            except (TypeError, ValueError):
                price = None
            if price is None and client is not None:
                try:
                    candles = client.get_klines(str(sig.get("api_symbol") or sig["symbol"]), "Min5", 120)
                    price = float(candles[-1]["close"])
                except Exception as exc:
                    print(f"DAY END PRICE ERROR | {sig['symbol']}: {type(exc).__name__}")
            if price is None:
                price = float(sig.get("entry") or 0.0)
            sent += _close_at_day_end(state, key, sig, price, now, send)
        try:
            send(build_report(state, day))
            sent += 1
        except Exception as exc:
            print(f"DAY REPORT TELEGRAM ERROR | {day}: {type(exc).__name__}: {exc}")
            continue  # not marked as reported: it is retried on the next run
        reported = [str(x) for x in state.get("reported_days", []) if x]
        reported.append(day)
        state["reported_days"] = sorted(set(reported))[-60:]
        print(f"DAY REPORT SENT | {day}")
    return sent
