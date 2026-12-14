"""KCEX Futures Consensus Signal Scanner (public-data only)."""

from __future__ import annotations

import argparse
import html
import math
import sys
import time
from typing import Any

import config
from analysis_engine import LONG, SHORT, NEUTRAL
from kcex_client import (
    KcexAPIError, KcexClient, normalize_symbol, normalize_ticker,
)
from state_manager import (
    get_oi_change, load_state, mark_signal_sent, save_state,
    signal_is_on_cooldown, symbol_sl_locked, trading_paused,
)
from kcex_client import aggregate_4h
from weighted_engine import btc_context, evaluate_weighted
import daily_report
from signal_selection import rank_entry_options, select_ranked_options
from telegram_sender import TelegramRateLimitError, send_message
from tracker import add_tracked, check_tracked, live_signals, target_allocations, target_prices
import signal_log
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout


def contract_symbol(contract: dict[str, Any]) -> str:
    return str(contract.get("symbol", contract.get("contractCode", ""))).strip()


def contract_base(contract: dict[str, Any]) -> str:
    base = str(contract.get("baseCoin", contract.get("base", ""))).upper().strip()
    if base:
        return base
    normalized = normalize_symbol(contract_symbol(contract))
    return normalized[:-4] if normalized.endswith("USDT") else normalized


def contract_is_active(contract: dict[str, Any]) -> bool:
    """Use KCEX's state=0 convention; recognize common string status fields."""
    if "state" in contract and contract.get("state") not in (None, ""):
        state = contract.get("state")
        if isinstance(state, bool):
            return state
        try:
            return int(state) == 0
        except (TypeError, ValueError):
            pass
    status = contract.get("status", contract.get("contractStatus"))
    if status is None or status == "":
        return True
    if isinstance(status, bool):
        return status
    text = str(status).strip().lower()
    if text in {"active", "enabled", "online", "trading", "open", "1"}:
        return True
    if text in {"inactive", "disabled", "offline", "closed", "suspended", "delisted", "0"}:
        return False
    # An unrecognized status should be visible for review, not silently
    # discarded. Symbol/quote/turnover checks still apply below.
    return True


def eligible_contracts(contracts: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Return every active USDT-settled USDT-quoted contract, without allowlisting."""
    result: dict[str, dict[str, Any]] = {}
    reasons = {"inactive": 0, "not_usdt_contract": 0, "missing_symbol": 0}
    for contract in contracts:
        raw_symbol = contract_symbol(contract)
        symbol = normalize_symbol(raw_symbol)
        if not symbol:
            reasons["missing_symbol"] += 1
            continue
        if not contract_is_active(contract):
            reasons["inactive"] += 1
            continue
        if config.is_excluded_symbol(symbol):
            reasons["excluded_bitcoin"] = reasons.get("excluded_bitcoin", 0) + 1
            continue

        quote = str(contract.get("quoteCoin", contract.get("quote", ""))).upper().strip()
        settle = str(contract.get("settleCoin", contract.get("settle", ""))).upper().strip()
        # If fields are absent, infer only from the explicit USDT symbol suffix.
        if not quote:
            quote = "USDT" if symbol.endswith("USDT") else ""
        if not settle:
            settle = quote
        if quote != "USDT" or settle != "USDT" or not symbol.endswith("USDT"):
            reasons["not_usdt_contract"] += 1
            continue

        # Keep the original API symbol for kline calls; the normalized symbol
        # is only used to join contracts and tickers.
        contract_copy = dict(contract)
        contract_copy["_api_symbol"] = raw_symbol
        contract_copy["_base_coin"] = contract_base(contract)
        result[symbol] = contract_copy
    return result, reasons


def fmt_price(value: float | None) -> str:
    if value is None:
        return "نامشخص"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "نامشخص"
    if not math.isfinite(value) or value <= 0:
        return "نامشخص"
    if value >= 1000:
        return f"{value:,.2f}"
    if value >= 1:
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return f"{value:.10f}".rstrip("0").rstrip(".")


def fmt_money(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "نامشخص"
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.2f}"


def signed_pct(value: float) -> str:
    return f"{value:+.2f}%"


def directional_return_pct(direction: str, entry: float, price: float) -> float:
    """P&L percent in trade direction, not raw price-change direction."""
    if entry <= 0:
        return 0.0
    raw_move = (price / entry - 1.0) * 100.0
    return raw_move if direction == LONG else -raw_move


def recommended_leverage(change_pct: float | None, atr_pct: float) -> int:
    extreme = change_pct is not None and (
        change_pct >= config.LONG_EXTREME_CHANGE_PCT
        or change_pct <= config.SHORT_EXTREME_CHANGE_PCT
    )
    if extreme:
        return config.LEVERAGE_EXTREME
    if atr_pct >= config.ATR_HIGH_VOL_PCT:
        return config.LEVERAGE_HIGH_VOL
    if atr_pct >= config.ATR_MEDIUM_VOL_PCT:
        return config.LEVERAGE_MEDIUM_VOL
    return config.LEVERAGE_LOW_VOL


def build_signal_message(
    symbol: str,
    ticker: dict[str, Any],
    consensus: dict[str, Any],
    metrics: dict[str, float],
    risk: dict[str, float],
    support: dict[str, Any] | None = None,
    entry_type: str = "MARKET",
    signal_reasons: list[str] | None = None,
) -> str:
    """Short Telegram card: levels + trend consensus % + supporting % only."""
    direction = str(consensus.get("direction", NEUTRAL))
    is_long = direction == LONG
    emoji = "🟢" if is_long else "🔴"
    trend_pct = float(consensus.get("long_pct" if is_long else "short_pct", 0.0) or 0.0)
    entry = float(risk["entry"])
    sl_pct = directional_return_pct(direction, entry, float(risk["sl"]))
    atr_pct = metrics.get("atr_pct", float("nan"))
    leverage = recommended_leverage(
        ticker.get("change_pct"),
        atr_pct if isinstance(atr_pct, (int, float)) and math.isfinite(float(atr_pct)) else 99.0,
    )
    is_limit = str(entry_type).upper() == "LIMIT"
    limit_validity = "بدون انقضای زمانی"
    entry_line = (f"⏳ ورود لیمیت: <code>{fmt_price(entry)}</code> ({limit_validity})"
                  if is_limit else f"⚡ ورود: <code>{fmt_price(entry)}</code>")
    support = support or {}
    if int(support.get("active", 0) or 0) >= config.MIN_SUPPORT_ACTIVE:
        support_line = (f"✅ تأییدیه‌ها: <b>{float(support['agree_pct']):.0f}%</b> موافق"
                        f" · {float(support['oppose_pct']):.0f}% مخالف"
                        f" (از {int(support['active'])} مولفه فعال)")
    else:
        support_line = "✅ تأییدیه‌ها: داده کافی نبود"
    targets = target_prices({**risk, "entry": entry}, direction)
    if not targets:
        raise ValueError("TP1 is required to build a signal message")
    alloc = target_allocations(len(targets))
    grade = "متوسط" if trend_pct < 60.0 else ("خوب" if trend_pct < 70.0 else "قوی")
    lines = [
        f"{emoji} <b>{direction} · {symbol}</b>",
        f"📊 امتیاز وزنی اندیکاتورها: <b>{trend_pct:.0f}% · {grade}</b>",
        support_line,
        "🔎 دلایل سیگنال: " + ("؛ ".join((signal_reasons or [])[:5]) if signal_reasons else "هم‌جهتی اندیکاتورهای اصلی"),
        "ℹ️ درصد، میزان هم‌جهتی شواهد است؛ نه احتمال سود.",
        "",
        entry_line,
        f"⛔ حد ضرر: <code>{fmt_price(float(risk['sl']))}</code> ({signed_pct(sl_pct)})",
    ]
    for index, target in enumerate(targets):
        lines.append(f"🎯 TP{index + 1} <code>{fmt_price(target)}</code> · {alloc[index] * 100:.0f}%")
    lines.append(f"⚙️ اهرم پیشنهادی: {leverage}× · حجم ۲۴س: {fmt_money(float(ticker.get('turnover_usdt') or 0.0))}")
    return "\n".join(lines)


def test_api(client: KcexClient) -> None:
    contracts_raw = client.get_contracts()
    tickers_raw = client.get_tickers()
    contracts, contract_reasons = eligible_contracts(contracts_raw)
    ticker_map: dict[str, dict[str, Any]] = {}
    for raw in tickers_raw:
        normalized = normalize_ticker(raw)
        if normalized:
            ticker_map[normalized["symbol"]] = normalized

    matched = set(contracts).intersection(ticker_map)
    liquid_markets: list[tuple[str, float, float]] = []
    extreme_movers: list[tuple[str, float, float]] = []
    for symbol in matched:
        ticker = ticker_map[symbol]
        turnover, change = ticker.get("turnover_usdt"), ticker.get("change_pct")
        if turnover is None or turnover < config.MIN_24H_TURNOVER_USDT or change is None:
            continue
        liquid_markets.append((symbol, change, turnover))
        if change >= config.LONG_EXTREME_CHANGE_PCT or change <= config.SHORT_EXTREME_CHANGE_PCT:
            extreme_movers.append((symbol, change, turnover))

    print(f"API base (last successful endpoint): {client.last_base} | fallback_used={client.using_fallback}")
    print(f"Raw contracts: {len(contracts_raw)} | active USDT contracts: {len(contracts)}")
    print(f"Contract exclusions: {contract_reasons}")
    print(f"Raw tickers: {len(tickers_raw)} | normalized tickers: {len(ticker_map)} | symbol matches: {len(matched)}")
    print(f"Liquid scan universe (turnover >= {config.MIN_24H_TURNOVER_USDT:,.0f} USDT): {len(liquid_markets)}")
    print(f"Extreme 24h movers inside that universe: {len(extreme_movers)}")
    for symbol, change, turnover in sorted(liquid_markets, key=lambda x: x[2], reverse=True)[:30]:
        print(f"MARKET {symbol}: 24h={change:+.2f}% turnover={turnover:,.0f} USDT")

    sample = next((sym for sym in sorted(matched, key=lambda x: ticker_map[x].get("turnover_usdt") or 0, reverse=True)), None)
    if sample is None:
        raise KcexAPIError("no active USDT market matched a ticker")
    candles = client.get_klines(str(contracts[sample]["_api_symbol"]), "Min60", 100)
    print(f"{sample} 1h candles: {len(candles)}")
    print(f"Latest candle: {candles[-1]}")
    print("Public market-data test passed. No order endpoint was called.")




def send_with_retry(text: str) -> None:
    """Send to Telegram; on a 429 wait the requested time (max 30s) and retry once."""
    try:
        send_message(text)
    except TelegramRateLimitError as exc:
        wait = min(30, max(1, exc.retry_after))
        print(f"TELEGRAM RATE LIMIT | waiting {wait}s")
        time.sleep(wait)
        send_message(text)


def build_weighted_message(item: dict[str, Any]) -> str:
    """Short Telegram card for the weighted 1h/4h engine."""
    direction = str(item["direction"])
    is_long = direction == LONG
    risk, plan, parts, weights = item["risk"], item["plan"], item["parts"], item["weights"]
    entry = float(risk["entry"])
    ticker = item["ticker"]
    atr_pct = float(item["metrics"].get("atr_pct", 99.0) or 99.0)
    leverage = recommended_leverage(ticker.get("change_pct"), atr_pct)
    is_limit = str(item.get("entry_type", "MARKET")).upper() == "LIMIT"
    entry_line = (f"⏳ ورود لیمیت: <code>{fmt_price(entry)}</code> (روی حمایت/مقاومت)"
                  if is_limit else f"⚡ ورود: <code>{fmt_price(entry)}</code>")
    targets = target_prices({**risk, "entry": entry}, direction)
    if not targets:
        raise ValueError("TP1 is required to build a signal message")
    alloc = target_allocations(len(targets))
    r_values = [plan.get("r1"), plan.get("r2"), plan.get("r3")]
    lines = [
        f"{'🟢' if is_long else '🔴'} <b>{direction} · {item['symbol']}</b>",
        f"📊 امتیاز کل: <b>{item['score']:.0f}/100</b>",
        (f"اندیکاتورها {parts['indicators']:.0f}/{weights['indicators']:.0f} · "
         f"کف‌وسقف و حمایت/مقاومت {parts['levels']:.0f}/{weights['levels']:.0f} · "
         f"هم‌جهت با روند {parts['trend']:.0f}/{weights['trend']:.0f} · "
         f"بیت‌کوین {parts['btc']:.0f}/{weights['btc']:.0f}"),
        "",
        entry_line,
        f"⛔ حد ضرر: <code>{fmt_price(float(risk['sl']))}</code> ({signed_pct(directional_return_pct(direction, entry, float(risk['sl'])))}) · پشت سطح {fmt_price(plan['base_price'])}",
    ]
    for index, target in enumerate(targets):
        r_text = f" · {r_values[index]:.1f}R" if r_values[index] else ""
        lines.append(f"🎯 TP{index + 1} <code>{fmt_price(target)}</code> · {alloc[index] * 100:.0f}%{r_text}")
    lines.append(f"⚙️ اهرم پیشنهادی: {leverage}× · حجم ۲۴س: {fmt_money(float(ticker.get('turnover_usdt') or 0.0))}")
    lines.append("ℹ️ امتیاز یعنی هم‌جهتی شواهد؛ نه احتمال سود.")
    return "\n".join(lines)


def _completed_4h(candles_1h: list[dict[str, float]]) -> list[dict[str, float]]:
    """4h candles built from 1h candles (completed buckets only)."""
    rows = aggregate_4h(candles_1h)
    if rows and candles_1h and rows[-1]["time"] + 14400 > float(candles_1h[-1]["time"]) + 3600:
        rows = rows[:-1]
    return rows


def fetch_frames(client: KcexClient, api_symbol: str) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """1h and 4h candles. 4h is requested natively and rebuilt from 1h if the source lacks it."""
    c1h = client.get_klines(api_symbol, "Min60", config.KLINE_LIMIT_1H)
    time.sleep(config.REQUEST_DELAY_SECONDS)
    try:
        c4h = client.get_klines(api_symbol, "Hour4", config.KLINE_LIMIT_4H)
    except Exception:
        c4h = _completed_4h(c1h)
    return c1h, c4h


def fetch_btc_context(client: KcexClient) -> dict[str, Any] | None:
    """Bitcoin 1h/4h trend (used only as a filter; Bitcoin is never signalled)."""
    try:
        c1h, c4h = fetch_frames(client, "BTCUSDT")
        return btc_context(c1h, c4h)
    except Exception as exc:
        print(f"BTC FILTER UNAVAILABLE | {type(exc).__name__}: {str(exc)[:200]}")
        return None


def run_tracking_only(client: KcexClient) -> int:
    """Run the TP/SL monitor and the day-end close without scanning for new setups."""
    state = load_state()
    tracked_events = 0
    has_live = bool(live_signals(state)) or bool(state.get("active_batch_id")) or bool(daily_report.due_days(state))
    if not config.TRACKING_ENABLED or not has_live:
        print("TRACKER | no open or pending signals")
        return 0
    tickers_by_symbol: dict[str, dict[str, Any]] = {}
    try:
        for raw in client.get_tickers():
            normalized = normalize_ticker(raw)
            if normalized:
                tickers_by_symbol[normalized["symbol"]] = normalized
        tracked_events = check_tracked(state, client, tickers_by_symbol, send_with_retry)
        tracked_events += daily_report.run_day_end(state, tickers_by_symbol, client, send_with_retry)
    except Exception as exc:
        print(f"TRACKING ERROR | {type(exc).__name__}: {exc}")
    save_state(state)
    print(f"TRACKER COMPLETE | live={len(live_signals(state))} events={tracked_events}")
    return tracked_events


REJECT_LABELS_FA = {
    "composite_rejected": "اجماع اندیکاتورها کافی نبود",
    "consensus_rejected": "اجماع روند به ۶۰٪ نرسید",
    "trend_rejected": "هم‌جهت با روند ۱H/۴H نبود",
    "trend_alignment_rejected": "روند ۴H و ۱H هم‌جهت نبود",
    "entry_confirmation_rejected": "تأیید قیمت/حجم ۱۵ دقیقه کافی نبود",
    "late_entry_rejected": "ورود بیش از حد دیرهنگام بود",
    "risk_or_room_rejected": "فضای کافی تا TP1 وجود نداشت",
    "structure_rejected": "ورود مناسب نزدیک حمایت/مقاومت نبود",
    "quality_rejected": "فیلتر کیفیت ورود",
    "quality_score_rejected": "امتیاز کیفیت پایین بود",
    "early_rejected": "تایم‌فریم‌های کوتاه هنوز هم‌جهت نیستند",
    "cost_rejected": "اسپرد/هزینه زیاد",
    "volatility_rejected": "نوسان نامناسب",
    "btc_rejected": "فیلتر بیت‌کوین",
    "cooldown": "کول‌داون",
    "cooldown_suppressed": "سیگنال تکراری/کول‌داون فعال است",
    "sl_locked": "قفل بعد از SL",
    "corr_capped": "سقف هم‌جهت",
    "below_turnover": "حجم معاملات کم",
    "critical_news_risk": "ریسک خبری شدید",
    "htf_opposed_rejected": "تایم‌فریم‌های بالا مخالف بودند",
    "data_rejected": "داده کافی برای رأی‌گیری نبود",
    "excluded_symbol": "بیت‌کوین/ارز مستثنی",
    "score_rejected": "امتیاز کل به حداقل نرسید",
    "far_from_level": "قیمت از حمایت/مقاومت دور بود",
    "no_level": "سطح حمایت/مقاومت پیدا نشد",
    "stop_too_far": "حد ضرر منطقی نزدیک نبود",
}


def maybe_send_heartbeat(state: dict[str, Any], stats: dict[str, int], sent: int) -> None:
    """Tell the user why nothing was sent, at most every HEARTBEAT_HOURS."""
    hours = float(getattr(config, "HEARTBEAT_HOURS", 0) or 0)
    now = time.time()
    if sent > 0:
        state["last_signal_or_heartbeat_at"] = now
        return
    if hours <= 0:
        return
    last = float(state.get("last_signal_or_heartbeat_at") or 0)
    if last <= 0:
        state["last_signal_or_heartbeat_at"] = now
        save_state(state)
        return
    if now - last < hours * 3600:
        return
    rows = [(k, int(v)) for k, v in stats.items() if k in REJECT_LABELS_FA and int(v) > 0]
    rows.sort(key=lambda kv: kv[1], reverse=True)
    lines = [
        f"📡 گزارش وضعیت ربات: در {hours:g} ساعت گذشته سیگنالی ارسال نشد",
        f"ارز بررسی‌شده در اسکن آخر: {stats.get('analyzed', 0)}",
        "",
        "بیشترین دلیل رد شدن:",
    ]
    lines += [f"• {REJECT_LABELS_FA[k]}: {v}" for k, v in rows[:5]] or ["• همه ارزها بررسی شدند و شرایط ورود نبود"]
    if stats.get("errors"):
        lines.append(f"\n⚠️ خطا در اسکن: {stats['errors']} (دریافت داده: {stats.get('fetch_errors', 0)})")
    lines.append("\nربات سالم است و اسکن ادامه دارد.")
    try:
        send_with_retry("\n".join(lines))
        state["last_signal_or_heartbeat_at"] = now
        save_state(state)
    except Exception as exc:
        print(f"HEARTBEAT ERROR | {type(exc).__name__}: {exc}")


def run_scan(client: KcexClient) -> tuple[int, int, int]:
    started = time.time()
    deadline = started + max(60, config.SCAN_TIME_BUDGET_SECONDS)
    state = load_state()
    state["last_scan_at"] = started
    contracts_raw = client.get_contracts()
    ticker_raw = client.get_tickers()
    contracts, contract_reasons = eligible_contracts(contracts_raw)

    tickers_by_symbol: dict[str, dict[str, Any]] = {}
    for raw in ticker_raw:
        normalized = normalize_ticker(raw)
        if not normalized:
            continue
        old = tickers_by_symbol.get(normalized["symbol"])
        if old is None or (normalized.get("timestamp") or 0) >= (old.get("timestamp") or 0):
            tickers_by_symbol[normalized["symbol"]] = normalized

    # 1) Follow up on open signals first (TP/SL), then close the day if its end has come.
    tracked_events = 0
    if config.TRACKING_ENABLED:
        try:
            tracked_events = check_tracked(state, client, tickers_by_symbol, send_with_retry)
            tracked_events += daily_report.run_day_end(state, tickers_by_symbol, client, send_with_retry)
            save_state(state)
        except Exception as exc:
            print(f"TRACKING ERROR | {type(exc).__name__}: {exc}")

    if daily_report.in_closing_window(started):
        print("DAY END WINDOW | no new signals until the new day starts")
        save_state(state)
        return 0, 0, 0
    if trading_paused(state):
        print("SIGNALS PAUSED | loss-streak circuit breaker active; tracking only")
        save_state(state)
        return 0, 0, 0

    stats = {
        "contracts_active_usdt": len(contracts), "ticker_matched": 0, "ticker_missing": 0,
        "turnover_missing": 0, "below_turnover": 0, "change_missing": 0, "candidates": 0,
        "analyzed": 0, "signals_found": 0, "errors": 0, "fetch_errors": 0, "time_budget_cut": 0,
        "score_rejected": 0, "trend_rejected": 0, "btc_rejected": 0, "structure_rejected": 0,
        "risk_or_room_rejected": 0, "cost_rejected": 0, "volatility_rejected": 0,
        "cooldown_suppressed": 0, "sl_locked": 0, "data_rejected": 0,
    }

    candidates: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
    for symbol, contract in contracts.items():
        ticker = tickers_by_symbol.get(symbol)
        if ticker is None:
            stats["ticker_missing"] += 1
            continue
        stats["ticker_matched"] += 1
        turnover, change = ticker.get("turnover_usdt"), ticker.get("change_pct")
        if turnover is None:
            stats["turnover_missing"] += 1
            continue
        if turnover < config.MIN_24H_TURNOVER_USDT:
            stats["below_turnover"] += 1
            continue
        candidates.append((turnover, symbol, ticker, contract))
    candidates.sort(key=lambda item: item[0], reverse=True)
    stats["candidates"] = len(candidates)

    btc = fetch_btc_context(client) if config.BTC_FILTER_ENABLED else None
    print(f"BTC TREND | state={None if not btc else btc.get('state')}")
    print(
        f"MARKET INVENTORY | raw_contracts={len(contracts_raw)} active_USDT={len(contracts)} "
        f"exclusions={contract_reasons} tickers={len(tickers_by_symbol)} "
        f"matched={stats['ticker_matched']} scanning={len(candidates)} tracked_events={tracked_events}"
    )

    signal_candidates: list[dict[str, Any]] = []
    executor = ThreadPoolExecutor(max_workers=config.FETCH_WORKERS)
    futures = {}
    for _turnover, symbol, ticker, contract in candidates:
        futures[symbol] = executor.submit(fetch_frames, client, str(contract["_api_symbol"]))

    for _turnover, symbol, ticker, contract in candidates:
        remaining = deadline - time.time()
        if remaining <= 0:
            stats["time_budget_cut"] = 1
            print("TIME BUDGET REACHED | remaining symbols skipped this run")
            break
        try:
            try:
                c1h, c4h = futures[symbol].result(timeout=remaining)
            except FutureTimeout:
                stats["time_budget_cut"] = 1
                print("TIME BUDGET REACHED | remaining symbols skipped this run")
                break
            except Exception as fetch_exc:
                stats["fetch_errors"] += 1
                stats["errors"] += 1
                print(f"FETCH ERROR | {symbol}: {type(fetch_exc).__name__}: {str(fetch_exc)[:300]}")
                continue
            stats["analyzed"] += 1

            def precheck(direction: str, symbol: str = symbol) -> str | None:
                open_same = any(s.get("symbol") == symbol for s in live_signals(state).values())
                if symbol_sl_locked(state, symbol):
                    return "sl_locked"
                if open_same or signal_is_on_cooldown(state, symbol, direction):
                    return "cooldown_suppressed"
                return None

            candidate, reject, detail = evaluate_weighted(symbol, ticker, c1h, c4h, btc, precheck=precheck)
            if candidate is None:
                stats[reject] = stats.get(reject, 0) + 1
                if detail:
                    print(f"{str(reject).upper()} | {symbol} {detail}")
                continue
            candidate["api_symbol"] = str(contract["_api_symbol"])
            signal_candidates.append(candidate)
            stats["signals_found"] += 1
            print(f"SIGNAL CANDIDATE | {symbol} {candidate['direction']} score={candidate['score']:.1f} "
                  f"type={candidate['entry_type']} R1={candidate['plan']['r1']:.2f}")
        except Exception as exc:
            stats["errors"] += 1
            print(f"ANALYSIS ERROR | {symbol}: {type(exc).__name__}: {exc}")
    executor.shutdown(wait=False, cancel_futures=True)

    # Best scores first, one setup per symbol, at most SIGNALS_PER_SCAN_LIMIT per scan.
    ranked_options = rank_entry_options(signal_candidates)
    selected, _ = select_ranked_options(ranked_options)
    signals_to_send = selected[:max(0, config.SIGNALS_PER_SCAN_LIMIT)]

    sent = 0
    batch_id = f"B{int(started * 1000)}"
    for item in signals_to_send:
        symbol, direction = item["symbol"], item["direction"]
        try:
            message = build_weighted_message(item)
            if getattr(client, "using_fallback", False):
                message += f"\nℹ️ منبع داده: {config.FALLBACK_NAME}"
            send_with_retry(message)
            mark_signal_sent(state, symbol, direction)
            if config.TRACKING_ENABLED:
                track_id = add_tracked(
                    state, symbol, item["api_symbol"], direction, item["risk"],
                    batch_id=batch_id, entry_type=item.get("entry_type", "MARKET"),
                )
                state["active_batch_id"] = batch_id
                try:
                    m, tk, rk = item["metrics"], item["ticker"], item["risk"]
                    signal_log.add_open({
                        "id": track_id, "symbol": symbol, "group": signal_log.symbol_group(symbol),
                        "indicator_votes": item.get("indicator_votes", {}),
                        "direction": direction, "entry_type": item.get("entry_type", "MARKET"),
                        "batch_id": batch_id, "entry": rk["entry"], "sl": rk["sl"],
                        "tp1": rk.get("tp1", ""), "tp2": rk.get("tp2", ""), "tp3": rk.get("tp3", ""),
                        "risk_pct": f"{rk['risk_pct']:.3f}",
                        "votes_pct": f"{float(item['master_vote']['consensus_pct']):.1f}",
                        "quality": f"{float(item['score']):.1f}",
                        "triggers": "|".join(item.get("triggers") or []),
                        "atr_pct": f"{float(m.get('atr_pct', 0.0) or 0.0):.3f}",
                        "btc_1h_pct": "",
                        "turnover_usdt": int(tk.get("turnover_usdt") or 0),
                        "change_24h_pct": "" if tk.get("change_pct") is None else f"{float(tk['change_pct']):.2f}",
                        "spread_pct": f"{float(m.get('spread_pct', 0.0) or 0.0):.4f}",
                        "cost_ratio": f"{float(m.get('cost_ratio', 0.0) or 0.0):.3f}",
                    })
                except Exception as log_exc:
                    print(f"SIGNAL LOG ERROR | {symbol}: {type(log_exc).__name__}: {log_exc}")
            print(f"SIGNAL SENT | {symbol} {direction} type={item.get('entry_type', 'MARKET')} "
                  f"entry={item['risk']['entry']:.8g} score={item['score']:.1f} batch={batch_id}")
            save_state(state)
            sent += 1
            time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
        except Exception as exc:
            stats["errors"] += 1
            print(f"TELEGRAM ERROR | {symbol}: {type(exc).__name__}: {exc}")

    save_state(state)
    maybe_send_heartbeat(state, stats, sent)
    print(
        "SCAN COMPLETE | "
        f"active_USDT={stats['contracts_active_usdt']} matched={stats['ticker_matched']} "
        f"candidates={stats['candidates']} analyzed={stats['analyzed']} "
        f"signals_found={stats['signals_found']} sent={sent} tracked_events={tracked_events} "
        f"score_rejected={stats['score_rejected']} trend_rejected={stats['trend_rejected']} "
        f"structure_rejected={stats['structure_rejected']} room_rejected={stats['risk_or_room_rejected']} "
        f"btc_rejected={stats['btc_rejected']} cost_rejected={stats['cost_rejected']} "
        f"sl_locked={stats['sl_locked']} cooldown={stats['cooldown_suppressed']} "
        f"time_cut={stats['time_budget_cut']} errors={stats['errors']} "
        f"elapsed={time.time() - started:.0f}s"
    )
    return stats["analyzed"], sent, stats["errors"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-api", action="store_true", help="test public KCEX market-data endpoints")
    parser.add_argument("--force-scan", action="store_true", help="scan for new signals now, ignoring the interval")
    parser.add_argument("--track-only", action="store_true", help="check existing signals only")
    args = parser.parse_args()
    client = KcexClient()
    try:
        if args.test_api:
            test_api(client)
            return 0
        if args.track_only:
            run_tracking_only(client)
            return 0
        state = load_state()
        last_scan = float(state.get("last_scan_at", 0.0) or 0.0)
        if not args.force_scan and last_scan > 0 and time.time() - last_scan < config.SCAN_INTERVAL_SECONDS:
            print(f"DISCOVERY SKIPPED | next scan in {max(0, config.SCAN_INTERVAL_SECONDS - (time.time() - last_scan)):.0f}s; tracking runs now")
            run_tracking_only(client)
        else:
            run_scan(client)
        return 0
    except KcexAPIError as exc:
        # Temporary exchange/network failure, not a code bug: exit 0 so the
        # 5-minute workflow stays green and the next run simply retries.
        print(f"BOT WARNING (temporary API failure, will retry next run): {exc}", file=sys.stderr)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"BOT ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
