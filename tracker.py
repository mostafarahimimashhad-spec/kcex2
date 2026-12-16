"""Track alert-only trades, staged TP/SL outcomes and daily forced exits.

No exchange orders are submitted. Active signals are monitored from public
market data, closed on TP/SL, and flattened at the configured local day cutoff.
"""
from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import config
import signal_log
from analysis_engine import LONG, SHORT
from state_manager import lock_symbol_after_sl

OPEN = "open"
PENDING = "pending"
CLOSED = "closed"
CANCELLED = "cancelled"
TERMINAL = {CLOSED, CANCELLED}


def target_prices(record: dict[str, Any], direction: str | None = None) -> list[float]:
    """Return the contiguous, valid target ladder; TP1 is mandatory."""
    direction = str(direction or record.get("direction") or "").upper()
    try:
        entry = float(record.get("entry"))
    except (TypeError, ValueError):
        entry = 0.0

    targets: list[float] = []
    for index in (1, 2, 3):
        raw = record.get(f"tp{index}")
        if raw in (None, ""):
            break
        try:
            value = float(raw)
        except (TypeError, ValueError):
            break
        if not math.isfinite(value) or value <= 0:
            break
        previous = targets[-1] if targets else entry
        if direction == LONG and value <= previous:
            break
        if direction == SHORT and value >= previous:
            break
        if direction not in (LONG, SHORT) and targets and abs(value - previous) <= 1e-12:
            break
        targets.append(value)
    return targets


def target_allocations(count: int) -> tuple[float, ...]:
    """Allocate all size across the available targets, keeping TP1 at 40% when possible."""
    count = max(0, min(3, int(count)))
    if count == 0:
        return ()
    if count == 1:
        return (1.0,)
    if count == 2:
        return (0.40, 0.60)
    allocations = tuple(float(value) for value in config.TP_ALLOCATION)
    if len(allocations) != 3 or any(value < 0 for value in allocations) or sum(allocations) <= 0:
        return (0.40, 0.30, 0.30)
    total = sum(allocations)
    return tuple(value / total for value in allocations)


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


def _timezone():
    try:
        return ZoneInfo(config.REPORT_TIMEZONE)
    except Exception:
        return datetime.now().astimezone().tzinfo


def _local_datetime(timestamp: float) -> datetime:
    return datetime.fromtimestamp(float(timestamp), tz=_timezone())


def _signal_trade_date(sig: dict[str, Any]) -> str:
    value = str(sig.get("trade_date") or "").strip()
    if value:
        return value
    try:
        return _local_datetime(float(sig.get("created_at") or time.time())).date().isoformat()
    except (TypeError, ValueError, OverflowError):
        return _local_datetime(time.time()).date().isoformat()


def daily_flat_time_reached(now: float | None = None) -> bool:
    """Optional local cutoff; disabled by default so trades stay tracked to TP/SL."""
    if not getattr(config, "DAILY_FLATTEN_ENABLED", False):
        return False
    local = _local_datetime(time.time() if now is None else now)
    cutoff = local.replace(hour=config.DAILY_FLAT_HOUR, minute=config.DAILY_FLAT_MINUTE,
                           second=0, microsecond=0)
    return local >= cutoff


def _daily_flat_due(sig: dict[str, Any], now: float) -> bool:
    if not getattr(config, "DAILY_FLATTEN_ENABLED", False):
        return False
    local = _local_datetime(now)
    today = local.date().isoformat()
    trade_day = _signal_trade_date(sig)
    return trade_day < today or (trade_day <= today and daily_flat_time_reached(now))


def add_tracked(state: dict[str, Any], symbol: str, api_symbol: str, direction: str,
                risk: dict[str, float], batch_id: str | None = None,
                entry_type: str = "MARKET") -> str:
    tracked = state.setdefault("tracked_signals", {})
    now = time.time()
    entry_type = str(entry_type or "MARKET").upper()
    direction = str(direction).upper()
    status = PENDING if entry_type == "LIMIT" else OPEN

    try:
        entry = float(risk["entry"])
        stop = float(risk["sl"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("signal requires valid entry and stop levels") from exc
    targets = target_prices({**risk, "entry": entry}, direction)
    if not targets:
        raise ValueError("TP1 is mandatory and must be a valid directional target")
    if not math.isfinite(entry) or entry <= 0 or not math.isfinite(stop) or stop <= 0:
        raise ValueError("signal entry/stop must be finite positive prices")
    if (direction == LONG and stop >= entry) or (direction == SHORT and stop <= entry):
        raise ValueError("stop must be on the loss side of entry")

    trade_date = _local_datetime(now).date().isoformat()
    daily_sequences = state.setdefault("daily_signal_sequences", {})
    try:
        daily_number = int(daily_sequences.get(trade_date, 0) or 0) + 1
    except (TypeError, ValueError):
        daily_number = 1
    daily_sequences[trade_date] = daily_number

    key = track_key(symbol, direction, now)
    record = {
        "signal_no": daily_number,
        "signal_label": f"{trade_date} · #{daily_number:03d}",
        "symbol": symbol, "api_symbol": api_symbol, "direction": direction,
        "entry_type": entry_type, "entry": entry,
        "sl": stop, "sl_initial": stop,
        "status": status, "tp_hit": 0, "created_at": now,
        "activated_at": now if status == OPEN else None,
        "checked_until": now, "rev": now, "closed_at": None,
        "result": None, "exit_price": None, "batch_id": batch_id,
        "trade_date": trade_date,
    }
    for index, target in enumerate(targets, start=1):
        record[f"tp{index}"] = target
    tracked[key] = record

    # Never discard a live/pending record to satisfy the history size cap.
    if len(tracked) > config.MAX_TRACKED_SIGNALS:
        closed = sorted(
            ((k, v) for k, v in tracked.items()
             if isinstance(v, dict) and v.get("status") in TERMINAL and not v.get("pending_notifications")),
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
    wins = int(stats.get("tp_win", stats.get("tp3", 0)))
    losses = int(stats.get("sl", 0))
    be = int(stats.get("be", 0))
    total = wins + losses + be
    if total == 0:
        return ""
    return f"📈 آمار تجمعی: تارگت نهایی={wins} | SL={losses} | خروج سربه‌سر/پله‌ای={be} | معاملات بسته={total}"


def _is_multi_target(sig: dict[str, Any]) -> bool:
    return len(target_prices(sig)) > 1


def evaluate(sig: dict[str, Any], candles: list[dict[str, float]], now: float,
             step: float = 60.0) -> list[tuple[str, float, float]]:
    """Replay candles in order. When SL and TP are both touched, SL wins."""
    events: list[tuple[str, float, float]] = []
    direction = sig["direction"]
    targets = target_prices(sig, direction)
    if not targets:
        return events

    start = float(sig.get("checked_until") or sig.get("activated_at") or sig.get("created_at") or 0.0)
    signal_created_at = float(sig.get("activated_at") or sig.get("created_at", start))

    for candle in sorted(candles, key=lambda x: float(x["time"])):
        t = float(candle["time"])
        if t < signal_created_at or t + step <= start:
            continue
        high, low = float(candle["high"]), float(candle["low"])

        while True:
            sl = float(sig.get("sl", sig.get("sl_initial", 0.0)))
            hit = max(0, int(sig.get("tp_hit", 0)))
            moved_at = sig.get("sl_moved_candle")
            stop_testable = moved_at is None or t > float(moved_at)
            if direction == LONG:
                stop_hit = stop_testable and low <= sl
                next_tp = targets[hit] if hit < len(targets) else None
                tp_hit = next_tp is not None and high >= next_tp
            else:
                stop_hit = stop_testable and high >= sl
                next_tp = targets[hit] if hit < len(targets) else None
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
                if hit == 1 and config.TRACK_MOVE_SL_TO_BE_AFTER_TP1 and hit < len(targets):
                    sig["sl"] = float(sig["entry"])
                    sig["sl_moved_candle"] = t
                if hit >= len(targets):
                    sig["status"], sig["result"], sig["closed_at"] = CLOSED, f"TP{hit}", now
                    sig["exit_price"] = float(next_tp)
                    return events
                # OHLC candles do not reveal the order of multiple target touches.
                # Record at most one partial target per candle to avoid optimistic fills.
                break
            break

    if candles:
        try:
            latest_end = max(float(row["time"]) + step for row in candles)
            # Never jump the cursor to wall-clock time when the exchange has
            # returned stale bars; the next run can safely replay the gap.
            sig["checked_until"] = max(start, min(float(now), latest_end))
        except (KeyError, TypeError, ValueError):
            pass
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
            # Historical bar is the first confirmed fill. The bar itself is
            # treated conservatively (except an obvious stop touch below).
            sig["activated_at"] = t + step
            sig["checked_until"] = t + step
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
    targets = target_prices(sig, direction)
    allocations = target_allocations(len(targets))
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━",
        "✅ <b>سفارش لیمیت فعال شد؛ پیگیری معامله آغاز شد</b>",
        f"🆔 <b>{sig.get('trade_date', '')} · #{int(sig.get('signal_no', 0)):03d}</b>",
        f"{emoji} <b>{sig['symbol']}</b> · {direction}",
        f"ورود │ <code>{_fmt(float(sig['entry']))}</code>",
        f"حد ضرر │ <code>{_fmt(float(sig['sl']))}</code>",
    ]
    for index, target in enumerate(targets):
        lines.append(f"TP{index + 1} │ <code>{_fmt(target)}</code> · {allocations[index] * 100:.0f}%")
    lines.extend([
        "⏱ پیگیری تا برخورد به حد ضرر یا تارگت؛ بدون خروج زمانی یا انقضای سفارش",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])
    return "\n".join(lines)


def limit_cancel_message(sig: dict[str, Any], reason: str) -> str:
    why = "قیمت به تارگت رسید، بدون اینکه نقطه ورود لیمیت فعال شود."
    return "\n".join([
        "━━━━━━━━━━━━━━━━━━━━━━",
        "⛔ <b>سیگنال ورود لیمیت لغو شد</b>",
        f"🆔 <b>{sig.get('trade_date', '')} · #{int(sig.get('signal_no', 0)):03d}</b>",
        f"<b>{sig['symbol']}</b> · {sig['direction']}",
        f"ورود مورد انتظار │ <code>{_fmt(float(sig['entry']))}</code>",
        why,
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])


def build_event_message(sig: dict[str, Any], name: str, price: float,
                        state: dict[str, Any]) -> str:
    direction = sig["direction"]
    emoji = "🟢" if direction == LONG else "🔴"
    pct = pnl_pct(direction, float(sig["entry"]), price)
    target_count = len(target_prices(sig, direction))
    allocations = target_allocations(target_count)
    if name == "TP1":
        if target_count == 1:
            head = "🎯 <b>هدف اول (TP1) خورد؛ معامله کامل بسته شد</b>"
        else:
            head = f"🎯 <b>هدف اول (TP1) خورد؛ {allocations[0] * 100:.0f}٪ خروج</b>"
    elif name == "TP2":
        head = f"🎯🎯 <b>هدف دوم (TP2) خورد؛ {allocations[1] * 100:.0f}٪ خروج</b>"
    elif name == "TP3":
        head = "🏆 <b>هدف سوم (TP3) خورد؛ معامله کامل بسته شد</b>"
    else:
        head = {
            "TP": "✅ <b>هدف سود خورد؛ معامله بسته شد</b>",
            "SL": "❌ <b>حد ضرر (SL) خورد؛ باقی معامله بسته شد</b>",
            "BE": "⚖️ <b>حد ضرر باقی‌مانده به نقطه ورود خورد</b>",
            "DAY_END": "🌙 <b>پایان روز؛ باقی معامله با قیمت بازار بسته شد</b>",
        }.get(name, f"<b>{name}</b>")
    if (name == "TP1" and target_count > 1 and config.TRACK_MOVE_SL_TO_BE_AFTER_TP1
            and sig.get("status") not in TERMINAL):
        head += "\n🛡 حد ضرر باقی‌مانده به نقطه ورود منتقل شد"
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━", head,
        f"🆔 <b>{sig.get('trade_date', '')} · #{int(sig.get('signal_no', 0)):03d}</b>",
        f"{emoji} <b>{sig['symbol']}</b> · {direction}",
        f"ورود │ <code>{_fmt(float(sig['entry']))}</code>",
        f"قیمت رویداد │ <code>{_fmt(price)}</code> <b>({pct:+.2f}٪)</b>",
        f"تارگت‌های ثبت‌شده │ {int(sig.get('tp_hit', 0))}/{target_count}",
    ]
    if sig.get("status") in TERMINAL:
        lines.append(f"نتیجه تحقق‌یافته │ <b>{r_multiple(sig, str(sig.get('result') or name), price):+.2f}R</b>")
        summary = stats_line(state)
        if summary:
            lines.append(summary)
    lines.append("━━━━━━━━━━━━━━━━━━━━━━")
    return "\n".join(lines)


def r_multiple(sig: dict[str, Any], result: str, price: float) -> float:
    """Realized R across whichever of TP1/TP2/TP3 are actually available."""
    entry = float(sig["entry"])
    initial_sl = float(sig.get("sl_initial", sig.get("sl", entry)))
    risk = abs(entry - initial_sl)
    if risk <= 0:
        return 0.0
    direction_sign = 1.0 if sig["direction"] == LONG else -1.0
    targets = target_prices(sig, sig.get("direction"))
    if not targets:
        return -1.0 if result == "SL" else direction_sign * (price - entry) / risk

    allocations = target_allocations(len(targets))
    hit = max(0, min(len(targets), int(sig.get("tp_hit", 0))))
    if result == "TP" and hit == 0:
        hit = 1  # compatibility with older single-target state records

    realized = 0.0
    for idx in range(hit):
        target_r = direction_sign * (targets[idx] - entry) / risk
        realized += allocations[idx] * target_r
    remaining = max(0.0, 1.0 - sum(allocations[:hit]))
    if result == "SL":
        realized -= remaining
    elif result in ("TIME_EXIT", "EXPIRED", "DAY_END"):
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
            lines.append(f"• #{int(sig.get('signal_no', 0)):03d} · {sig['symbol']} · {sig['direction']} · <b>{label}</b>")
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
            "TP1": "TP1 نهایی", "TP2": "TP2 نهایی", "TP3": "TP3 کامل",
            "SL": "حد ضرر", "BE": f"پس از TP{int(sig.get('tp_hit', 0))} سربه‌سر",
            "TIME_EXIT": "خروج زمانی", "TP": "تارگت",
        }
        label = label_map.get(result, result)
        lines.append(f"• #{int(sig.get('signal_no', 0)):03d} · {sig['symbol']} · {sig['direction']} · {label} · <b>{r:+.2f}R</b>")

    completed_trades = len(rows) - cancelled
    lines.extend([
        "",
        f"معاملات فعال‌شده: <b>{completed_trades}</b> | لیمیت‌های لغوشده: <b>{cancelled}</b>",
        f"مثبت: <b>{wins}</b> | منفی: <b>{losses}</b> | سربه‌سر: <b>{flats}</b>",
        f"مجموع نتیجه تحقق‌یافته: <b>{total_r:+.2f}R</b>",
        "✅ این دسته بسته شد؛ اسکن و جستجوی فرصت‌های تازه ادامه دارد.",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])
    return "\n".join(lines)


def _complete_batch_if_ready(state: dict[str, Any], send: Any) -> int:
    """Send summaries for every finished scan batch, including overlapping ones."""
    tracked = state.get("tracked_signals", {})
    if not isinstance(tracked, dict):
        tracked = {}
    completed = set(str(x) for x in state.get("completed_batches", []) if x)
    batch_ids = sorted({str(sig.get("batch_id") or "") for sig in tracked.values()
                        if isinstance(sig, dict) and sig.get("batch_id")})
    sent_count = 0
    for batch_id in batch_ids:
        if batch_id in completed:
            continue
        message = _batch_summary(state, batch_id)
        if message is None:
            continue
        try:
            send(message)
        except Exception as exc:
            print(f"BATCH SUMMARY TELEGRAM ERROR | {type(exc).__name__}: {exc}")
            continue
        completed.add(batch_id)
        state["last_completed_batch_id"] = batch_id
        sent_count += 1
    state["completed_batches"] = sorted(completed)[-2000:]
    unresolved_batches = {str(sig.get("batch_id") or "") for sig in tracked.values()
                          if isinstance(sig, dict) and sig.get("status") not in TERMINAL
                          and sig.get("batch_id")}
    state["active_batch_id"] = sorted(unresolved_batches)[-1] if unresolved_batches else None
    return sent_count


def _daily_summary_message(state: dict[str, Any], trade_day: str) -> str:
    tracked = state.get("tracked_signals", {})
    rows = [(key, sig) for key, sig in tracked.items()
            if isinstance(sig, dict) and _signal_trade_date(sig) == trade_day]
    rows.sort(key=lambda item: (int(item[1].get("signal_no") or 0),
                                float(item[1].get("created_at") or 0)))
    wins = losses = flats = cancelled = live_count = 0
    total_r = 0.0
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━",
        f"📊 <b>گزارش پایان روز · {trade_day} (فهرست روزانه سیگنال‌ها)</b>",
        f"تعداد کل سیگنال‌ها: <b>{len(rows)}</b>",
        "",
        "<b>فهرست سیگنال‌ها</b>",
    ]
    labels = {
        "TP1": "TP1 نهایی", "TP2": "TP2 نهایی", "TP3": "TP3 کامل",
        "SL": "حد ضرر", "BE": "سربه‌سر پس از هدف",
        "DAY_END": "خروج پایان روز", "TIME_EXIT": "خروج زمانی", "TP": "تارگت",
    }
    for _key, sig in rows:
        number = int(sig.get("signal_no") or 0)
        prefix = f"#{number:03d} · {sig.get('symbol', '?')} · {sig.get('direction', '')}"
        status = sig.get("status")
        if status in (OPEN, PENDING):
            live_count += 1
            state_label = "در حال معامله" if status == OPEN else "در انتظار فعال‌شدن ورود"
            tp_hit = int(sig.get("tp_hit", 0) or 0)
            target_count = len(target_prices(sig))
            lines.append(f"🟡 {prefix} · <b>{state_label}</b> · اهداف {tp_hit}/{target_count}")
        elif status == CANCELLED:
            cancelled += 1
            lines.append(f"⚪ {prefix} · <b>ورود فعال نشد / لغو شد</b>")
        elif status == CLOSED:
            result = str(sig.get("result") or "نامشخص")
            exit_price = float(sig.get("exit_price") or sig.get("entry") or 0.0)
            realized = r_multiple(sig, result, exit_price)
            total_r += realized
            if realized > 1e-9:
                wins += 1
            elif realized < -1e-9:
                losses += 1
            else:
                flats += 1
            emoji = "🟢" if realized > 0 else "🔴" if realized < 0 else "⚖️"
            lines.append(f"{emoji} {prefix} · <b>{labels.get(result, result)}</b> · {realized:+.2f}R")
        else:
            lines.append(f"⚪ {prefix} · <b>وضعیت نامشخص</b>")
    closed = wins + losses + flats
    win_rate = wins / closed * 100.0 if closed else 0.0
    lines.extend([
        "",
        "<b>خلاصه عملکرد</b>",
        f"بسته‌شده: <b>{closed}</b> | در حال معامله: <b>{live_count}</b> | لغوشده: <b>{cancelled}</b>",
        f"مثبت: <b>{wins}</b> | منفی: <b>{losses}</b> | سربه‌سر: <b>{flats}</b>",
        f"نرخ برد معاملات بسته‌شده: <b>{win_rate:.1f}%</b>",
        f"مجموع نتیجه تحقق‌یافته: <b>{total_r:+.2f}R</b>",
        "ℹ️ سیگنال‌های باز همچنان پیگیری می‌شوند و در گزارش روزهای بعد هم دیده خواهند شد.",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ])
    return "\n".join(lines)


def _daily_message_chunks(message: str, max_chars: int = 3500) -> list[str]:
    """Split reports at line boundaries to stay below Telegram's message limit."""
    lines = message.splitlines()
    chunks: list[str] = []
    current = ""
    continuation = "📊 گزارش پایان روز · ادامه\n"
    for line in lines:
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = continuation + line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _send_ready_daily_reports(state: dict[str, Any], send: Any, now: float) -> int:
    if not getattr(config, "DAILY_REPORTS_ENABLED", False):
        return 0
    local = _local_datetime(now)
    today = local.date().isoformat()
    cutoff = local.replace(hour=config.DAILY_FLAT_HOUR, minute=config.DAILY_FLAT_MINUTE,
                           second=0, microsecond=0)
    eligible_days = {
        _signal_trade_date(sig) for sig in state.get("tracked_signals", {}).values()
        if isinstance(sig, dict)
    }
    if local >= cutoff:
        eligible_days.add(today)
    reported = set(str(x) for x in state.get("daily_reported_dates", []) if x)
    sent_count = 0
    for day in sorted(eligible_days):
        if day in reported or (day == today and local < cutoff) or day > today:
            continue
        try:
            report = _daily_summary_message(state, day)
            for part in _daily_message_chunks(report):
                send(part)
        except Exception as exc:
            print(f"DAILY REPORT TELEGRAM ERROR | {day}: {type(exc).__name__}: {exc}")
            continue
        reported.add(day)
        sent_count += 1
    state["daily_reported_dates"] = sorted(reported)[-400:]
    return sent_count


def _refresh_active_batch_id(state: dict[str, Any]) -> None:
    tracked = state.get("tracked_signals", {})
    unresolved = {
        str(sig.get("batch_id")) for sig in tracked.values()
        if isinstance(sig, dict) and sig.get("status") not in TERMINAL and sig.get("batch_id")
    } if isinstance(tracked, dict) else set()
    state["active_batch_id"] = sorted(unresolved)[-1] if unresolved else None


def _queue_notification(sig: dict[str, Any], message: str) -> None:
    """Append a Telegram event to the signal's persistent outbox exactly once."""
    queue = sig.setdefault("pending_notifications", [])
    if not isinstance(queue, list):
        queue = sig["pending_notifications"] = []
    # Event construction happens once per state transition; this extra guard
    # also protects retries after a partially completed run.
    if queue:
        last_item = queue[-1]
        last_text = last_item.get("text") if isinstance(last_item, dict) else str(last_item)
        if last_text == message:
            return
    queue.append({"text": message, "created_at": time.time()})


def _flush_notifications(sig: dict[str, Any], send: Any) -> int:
    """Deliver queued events in order; retain the first failed message for retry."""
    queue = sig.setdefault("pending_notifications", [])
    if not isinstance(queue, list):
        sig["pending_notifications"] = []
        return 0
    delivered = 0
    while queue:
        item = queue[0]
        message = item.get("text") if isinstance(item, dict) else str(item)
        if not message:
            queue.pop(0)
            continue
        try:
            send(message)
        except Exception as exc:
            print(f"TRACK TELEGRAM QUEUED | {sig.get('symbol')}: {type(exc).__name__}: {exc}")
            break
        queue.pop(0)
        delivered += 1
        time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
    if delivered:
        sig["rev"] = time.time()
    return delivered


def _live_price_breaches_next_level(sig: dict[str, Any], price: float) -> bool:
    """Use a quote snapshot only for a clear TP/SL crossing, never as fake OHLC."""
    direction = str(sig.get("direction") or "")
    try:
        stop = float(sig.get("sl", sig.get("sl_initial")))
        hit = max(0, int(sig.get("tp_hit", 0)))
        targets = target_prices(sig, direction)
        next_tp = targets[hit] if hit < len(targets) else None
    except (TypeError, ValueError):
        return False
    if direction == LONG:
        return price <= stop or (next_tp is not None and price >= next_tp)
    if direction == SHORT:
        return price >= stop or (next_tp is not None and price <= next_tp)
    return False


def _completed_tracking_bars(rows: list[dict[str, Any]], step: float, now: float) -> list[dict[str, float]]:
    """Normalize, de-duplicate and keep only fully closed tracking candles."""
    by_time: dict[float, dict[str, float]] = {}
    for row in rows or []:
        try:
            timestamp = float(row["time"])
            if timestamp + step > now:
                continue
            by_time[timestamp] = {
                "time": timestamp,
                "open": float(row["open"]), "high": float(row["high"]),
                "low": float(row["low"]), "close": float(row["close"]),
                "volume": float(row.get("volume", 0.0) or 0.0),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return [by_time[key] for key in sorted(by_time)]


def _recover_tracking_gap(client: Any, api_symbol: str, interval: str, step: float,
                          candles: list[dict[str, float]], reference_time: float,
                          now: float, symbol: str) -> tuple[list[dict[str, float]], bool]:
    """Backfill bars missed during an outage before advancing a signal cursor.

    The normal endpoint returns only the latest 500 bars. If an open/pending
    signal's cursor is older than that window, replay the full gap through the
    client's range endpoint. If the range is unavailable or incomplete, do not
    consume the recent bars: the next run must be allowed to retry the gap.
    """
    recent = _completed_tracking_bars(candles, step, now)
    if not recent:
        return [], False
    oldest = float(recent[0]["time"])
    if reference_time <= 0 or oldest <= reference_time + 1.0:
        return recent, True

    range_fetch = getattr(client, "get_klines_range", None)
    if not callable(range_fetch):
        print(f"TRACK GAP UNRECOVERABLE | {symbol}: range endpoint unavailable")
        return [], False
    start = max(0, int(reference_time // step) * int(step) - int(step))
    try:
        history = range_fetch(api_symbol, interval, start, int(now), chunk=240)
        recovered = _completed_tracking_bars(history, step, now)
        if not recovered or float(recovered[0]["time"]) > reference_time + 1.0:
            print(f"TRACK GAP INCOMPLETE | {symbol}: cursor={reference_time:.0f} oldest={oldest:.0f}")
            return [], False
        print(f"TRACK GAP RECOVERED | {symbol}: candles={len(recovered)} interval={interval}")
        return recovered, True
    except Exception as exc:
        print(f"TRACK GAP RECOVERY ERROR | {symbol}: {type(exc).__name__}: {exc}")
        return [], False


def check_tracked(state: dict[str, Any], client: Any, tickers: dict[str, dict[str, Any]],
                  send: Any) -> int:
    """Check every live alert, preserving unprocessed history and retrying notices."""
    sent = 0
    now = time.time()
    tracked_all = state.get("tracked_signals", {})
    if isinstance(tracked_all, dict):
        # Terminal records can still own undelivered TP/SL messages. Retry them
        # too; otherwise a Telegram outage at close time would lose the result.
        for queued_sig in tracked_all.values():
            if isinstance(queued_sig, dict) and queued_sig.get("pending_notifications"):
                sent += _flush_notifications(queued_sig, send)
    for key, sig in list(live_signals(state).items()):
        api_symbol = str(sig.get("api_symbol") or sig["symbol"])
        reference_time = float(sig.get("checked_until") or sig.get("created_at") or now)
        candles: list[dict[str, float]] = []
        step = 60.0
        interval = "Min1"
        data_ok = False
        try:
            candles = client.get_klines(api_symbol, interval, config.TRACK_KLINE_LOOKBACK)
            if not candles:
                raise RuntimeError("empty 1m candle response")
            data_ok = True
        except Exception as minute_exc:
            print(f"TRACK 1M UNAVAILABLE | {sig.get('symbol')}: {type(minute_exc).__name__}")
            try:
                step = 300.0
                interval = "Min5"
                candles = client.get_klines(api_symbol, interval, config.TRACK_KLINE_LOOKBACK)
                data_ok = bool(candles)
            except Exception as exc:
                print(f"TRACK KLINE ERROR | {sig.get('symbol')}: {type(exc).__name__}")
                candles = []
                data_ok = False

        if data_ok and candles:
            candles, data_ok = _recover_tracking_gap(
                client, api_symbol, interval, step, candles, reference_time, now, str(sig.get("symbol"))
            )

        live = (tickers.get(sig["symbol"]) or {}).get("last_price")
        try:
            live_price = float(live) if live is not None and float(live) > 0 else None
        except (TypeError, ValueError):
            live_price = None
        if live_price is None and candles:
            try:
                live_price = float(candles[-1].get("close", sig["entry"]))
            except (TypeError, ValueError):
                live_price = None

        if sig.get("status") == PENDING:
            if _daily_flat_due(sig, now):
                sig["status"] = CANCELLED
                sig["result"] = "LIMIT_CANCELLED_DAY_END"
                sig["closed_at"] = now
                sig["exit_price"] = live_price
                sig["rev"] = now
                _queue_notification(sig, limit_cancel_message(sig, "LIMIT_CANCELLED_DAY_END"))
                sent += _flush_notifications(sig, send)
                finalize_close(key, sig, float(live_price or sig["entry"]))
                continue
            activated, cancel_reason = _limit_activation(sig, candles, live_price, now, step)
            if activated:
                _queue_notification(sig, limit_activation_message(sig))
                sent += _flush_notifications(sig, send)
                sig["rev"] = time.time()
                print(f"LIMIT ACTIVATED | {sig['symbol']} {sig['direction']} entry={sig['entry']}")
                if sig.pop("activation_stop_hit", False):
                    sig["status"] = CLOSED
                    sig["result"] = "SL"
                    sig["closed_at"] = now
                    sig["exit_price"] = float(sig.get("sl", sig["sl_initial"]))
                    _bump_stat(state, "sl")
                    state["loss_streak"] = int(state.get("loss_streak", 0)) + 1
                    lock_symbol_after_sl(state, sig["symbol"])
                    _queue_notification(sig, build_event_message(sig, "SL", float(sig["exit_price"]), state))
                    sent += _flush_notifications(sig, send)
                    finalize_close(key, sig, float(sig["exit_price"]))
                continue
            if cancel_reason:
                sig["status"] = CANCELLED
                sig["result"] = cancel_reason
                sig["closed_at"] = now
                sig["exit_price"] = live_price
                sig["rev"] = now
                _queue_notification(sig, limit_cancel_message(sig, cancel_reason))
                sent += _flush_notifications(sig, send)
                finalize_close(key, sig, float(live_price or sig["entry"]))
                continue
            # A pending alert only advances when we have fresh exchange bars.
            if data_ok and candles:
                try:
                    latest_end = max(float(row["time"]) + step for row in candles)
                    sig["checked_until"] = max(float(sig.get("checked_until", 0) or 0), min(now, latest_end))
                    sig["rev"] = now
                except (KeyError, TypeError, ValueError):
                    pass
            continue

        active_candles = list(candles) if data_ok else []
        # A quote-only observation is useful only when it has actually crossed
        # the next actionable level. A mid-range quote cannot move the cursor.
        if live_price is not None and _live_price_breaches_next_level(sig, live_price):
            point_time = max(now - step, float(sig.get("activated_at") or sig.get("created_at") or now))
            active_candles.append({
                "time": point_time, "high": live_price, "low": live_price,
                "open": live_price, "close": live_price, "volume": 0.0,
            })
        events = evaluate(sig, active_candles, now, step)
        if events or (data_ok and candles):
            sig["rev"] = now

        for name, price, _event_time in events:
            if name in ("TP", "TP1", "TP2", "TP3"):
                _bump_stat(state, name.lower())
                if sig.get("status") == CLOSED:
                    _bump_stat(state, "tp_win")
                state["loss_streak"] = 0
            elif name == "SL":
                _bump_stat(state, "sl")
                state["loss_streak"] = int(state.get("loss_streak", 0)) + 1
                lock_symbol_after_sl(state, sig["symbol"])
            elif name == "BE":
                _bump_stat(state, "be")
                state["loss_streak"] = 0
            _queue_notification(sig, build_event_message(sig, name, price, state))
            sent += _flush_notifications(sig, send)

        if sig.get("status") == OPEN and _daily_flat_due(sig, now):
            if live_price is not None and math.isfinite(float(live_price)) and float(live_price) > 0:
                sig["status"] = CLOSED
                sig["result"] = "DAY_END"
                sig["closed_at"] = now
                sig["exit_price"] = float(live_price)
                sig["rev"] = now
                _bump_stat(state, "day_end")
                _queue_notification(sig, build_event_message(sig, "DAY_END", float(live_price), state))
                sent += _flush_notifications(sig, send)

        if sig.get("status") == CLOSED:
            price = float(sig.get("exit_price") or (events[-1][1] if events else live_price or sig["entry"]))
            finalize_close(key, sig, price)
        if events or sig.get("status") in TERMINAL:
            print(f"TRACK UPDATE | {sig['symbol']} {sig['direction']} events={[e[0] for e in events]} status={sig['status']}")
        # Queue retries should survive the record's pruning rules and be retried
        # on the next workflow invocation if Telegram is temporarily down.
        if sig.get("pending_notifications"):
            sig["rev"] = max(float(sig.get("rev") or 0), time.time())

    if int(state.get("loss_streak", 0)) >= config.LOSS_STREAK_PAUSE_COUNT:
        streak = int(state["loss_streak"])
        state["pause_until"] = now + config.LOSS_STREAK_PAUSE_MINUTES * 60
        state["loss_streak"] = 0
        print(f"LOSS STREAK PAUSE | {streak} stops in a row; new signals paused")

    sent += _send_ready_daily_reports(state, send, now)
    _refresh_active_batch_id(state)
    prune_closed(state)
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
            if sig.get("pending_notifications"):
                continue
            if float(sig.get("closed_at") or 0) < cutoff:
                tracked.pop(key, None)
