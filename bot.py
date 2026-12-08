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
from external_flow import BinanceFuturesMarketData, build_kcex_flow_snapshot
from pipeline import evaluate_symbol
from vote_engine import build_equal_votes, summarize_votes, explain_votes
from signal_selection import rank_entry_options, select_ranked_options
from telegram_sender import TelegramRateLimitError, send_message
from tracker import add_tracked, check_tracked, live_signals
from news_intelligence import get_market_intelligence, score_symbol_intelligence
from market_intelligence import build_market_context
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


TRIGGER_LABELS = {
    "break_15m": "شکست رنج ۱۵m",
    "volume_confirm_15m": "تأیید حجم ۱۵m",
    "rsi_cross_50_15m": "عبور RSI از ۵۰ در ۱۵m",
    "squeeze_release_15m": "خروج از فشردگی (Squeeze) ۱۵m",
}


def build_signal_message(
    symbol: str,
    ticker: dict[str, Any],
    consensus: dict[str, Any],
    votes: dict[str, str | None],
    metrics: dict[str, float],
    risk: dict[str, float],
    oi_change: float | None,
    priority: str,
    professional: dict[str, Any] | None = None,
    decision: dict[str, Any] | None = None,
    master_vote: dict[str, Any] | None = None,
    stage: str = "ENTRY",
    entry_zone: dict[str, float] | None = None,
    triggers: list[str] | None = None,
    symbol_intel: dict[str, Any] | None = None,
    market_context: dict[str, Any] | None = None,
    trend: dict[str, bool] | None = None,
    quality_score: float | None = None,
    entry_type: str = "MARKET",
) -> str:
    """Telegram signal card for a market alert or a pending pullback limit."""
    professional = professional or {}
    decision = decision or {}
    master_vote = master_vote or {}
    direction = str(decision.get("direction") or consensus.get("direction", NEUTRAL))
    symbol_intel = symbol_intel or {}
    market_context = market_context or {}
    trend = trend or {}
    is_long = direction == LONG
    direction_emoji = "🟢" if is_long else "🔴"
    agree_pct = float(consensus.get("long_pct" if is_long else "short_pct", 0.0) or 0.0)
    oppose_pct = float(consensus.get("short_pct" if is_long else "long_pct", 0.0) or 0.0)
    neutral_pct = float(consensus.get("neutral_pct", 0.0) or 0.0)
    entry = float(risk["entry"])
    change = ticker.get("change_pct")
    atr_pct = metrics.get("atr_pct", float("nan"))
    leverage = recommended_leverage(
        change, atr_pct if isinstance(atr_pct, (int, float)) and math.isfinite(float(atr_pct)) else 99.0
    )
    sl_pct = directional_return_pct(direction, entry, float(risk["sl"]))
    change_text = signed_pct(float(change)) if isinstance(change, (int, float)) else "ناموجود"
    evidence = [str(x) for x in professional.get("evidence", []) if x]
    if not evidence:
        evidence = [
            f"روند قیمت ۴H: {'صعودی' if is_long else 'نزولی'}",
            f"تأیید روند قیمت ۱H: {'صعودی' if is_long else 'نزولی'}",
            f"حجم کندل تأیید ۱۵m: {float(metrics.get('volume_ratio', 0.0) or 0.0):.2f} برابر میانگین",
        ]
    reasons = "\n".join(f"• {item}" for item in evidence[:3])
    trigger_text = "، ".join(TRIGGER_LABELS.get(t, t) for t in (triggers or [])) or "—"

    allocation = config.TP_ALLOCATION
    target_lines = [
        f"TP1 │ <code>{fmt_price(float(risk['tp1']))}</code> · خروج {allocation[0] * 100:.0f}% · {config.TP_R_MULTIPLIERS[0]:g}R",
        f"TP2 │ <code>{fmt_price(float(risk['tp2']))}</code> · خروج {allocation[1] * 100:.0f}% · {config.TP_R_MULTIPLIERS[1]:g}R",
        f"TP3 │ <code>{fmt_price(float(risk['tp3']))}</code> · خروج {allocation[2] * 100:.0f}% · {config.TP_R_MULTIPLIERS[2]:g}R",
    ]
    entry_type = str(entry_type or "MARKET").upper()
    entry_label = "نقطه ورود لیمیت پیشنهادی (سفارش ثبت نمی‌شود)" if entry_type == "LIMIT" else "ورود پیشنهادی / قیمت فعلی"
    entry_status = (
        f"⏳ اعتبار نقطه ورود لیمیت: {config.PENDING_LIMIT_MAX_HOURS:g} ساعت؛ فقط در صورت لمس قیمت فعال می‌شود"
        if entry_type == "LIMIT" else "⚡ ورود هم‌جهت با روند تأییدشده"
    )
    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━",
        f"{direction_emoji} <b>KCEX FUTURES | {direction}</b>",
        f"💠 <b>{symbol}</b>  ·  {priority}",
        "🕐 روند اصلی: ۴H  |  تأیید روند: ۱H  |  نقطه ورود: ۱۵m",
        f"🔔 تریگر: {trigger_text}",
        entry_status,
        "",
        f"🧠 امتیاز انتخاب: <b>{float(quality_score):.1f}/100</b>" if quality_score is not None else "",
        f"🗳️ آرای معتبر: موافق <b>{agree_pct:.1f}%</b> │ مخالف <b>{oppose_pct:.1f}%</b> │ خنثی <b>{neutral_pct:.1f}%</b>",
        "",
        "<b>🎯 سطوح معامله</b>",
        f"{entry_label} │ <code>{fmt_price(entry)}</code>",
        f"حد ضرر │ <code>{fmt_price(float(risk['sl']))}</code> <b>({signed_pct(sl_pct)})</b>",
        *target_lines,
        "💡 پس از TP1، حد ضرر باقیمانده به نقطه ورود منتقل می‌شود.",
        "",
        f"📊 حجم کندل ۱۵m: <b>{float(metrics.get('volume_ratio', 0.0) or 0.0):.2f}× میانگین ۲۰ کندل</b>",
        f"💧 گردش ۲۴ساعته: <b>{fmt_money(float(ticker.get('turnover_usdt') or 0.0))} USDT</b> (حداقل 20M)",
        f"📊 تغییر ۲۴ساعته: <b>{change_text}</b>",
        f"📈 تغییر Open Interest: <b>{oi_change:+.2f}%</b>" if oi_change is not None else "📈 تغییر Open Interest: ناموجود",
        f"💸 Funding KCEX: <b>{float(ticker['funding_rate']) * 100:+.4f}%</b>" if isinstance(ticker.get("funding_rate"), (int, float)) else "💸 Funding KCEX: ناموجود",
        f"⚙️ اهرم پیشنهادی: <b>{leverage}×</b>",
        "",
        "<b>🔎 تأییدهای استراتژی</b>",
        reasons,
        "",
        f"🌍 وضعیت کلی بازار: {html.escape(str(market_context.get('label', 'نامشخص')))}",
        f"📈 پهنای بازار: {'نامشخص' if market_context.get('breadth_pct') is None else f"{float(market_context.get('breadth_pct')):.0f}% ارزهای نقدشونده مثبت"}",
        f"₿ روند ۴H بیت‌کوین: {html.escape(str(market_context.get('btc_4h', 'نامشخص')))}  |  اتریوم: {html.escape(str(market_context.get('eth_4h', 'نامشخص')))}",
        f"📰 خبر/اجتماع: {html.escape(str(symbol_intel.get('label', 'بدون داده')))} · تیتر مرتبط: {int(symbol_intel.get('headline_count', 0) or 0)}",
        "ℹ️ هشدار تحلیلی؛ این ربات سفارش واقعی ثبت نمی‌کند.",
        "━━━━━━━━━━━━━━━━━━━━━━",
    ]
    fng = symbol_intel.get("fear_greed") if isinstance(symbol_intel, dict) else None
    if isinstance(fng, dict) and fng.get("value") is not None:
        lines.insert(-1, f"😨 شاخص ترس و طمع (Alternative.me): <b>{int(fng['value'])}/100</b> · {html.escape(str(fng.get('classification', 'نامشخص')))}")
    headlines = symbol_intel.get("headlines", []) if isinstance(symbol_intel, dict) else []
    if headlines:
        headline = headlines[0]
        title = html.escape(str(headline.get("title", ""))[:160])
        source = html.escape(str(headline.get("source", ""))[:40])
        lines.insert(-1, f"🗞 آخرین تیتر: {title} ({source})")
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
    liquid_movers: list[tuple[str, float, float]] = []
    for symbol in matched:
        ticker = ticker_map[symbol]
        turnover, change = ticker.get("turnover_usdt"), ticker.get("change_pct")
        if turnover is not None and turnover >= config.MIN_24H_TURNOVER_USDT and change is not None:
            if change >= config.LONG_EXTREME_CHANGE_PCT or change <= config.SHORT_EXTREME_CHANGE_PCT:
                liquid_movers.append((symbol, change, turnover))

    print(f"API base (last successful endpoint): {client.last_base} | fallback_used={client.using_fallback}")
    print(f"Raw contracts: {len(contracts_raw)} | active USDT contracts: {len(contracts)}")
    print(f"Contract exclusions: {contract_reasons}")
    print(f"Raw tickers: {len(tickers_raw)} | normalized tickers: {len(ticker_map)} | symbol matches: {len(matched)}")
    print(f"Liquid extreme movers (turnover >= {config.MIN_24H_TURNOVER_USDT:,.0f} USDT): {len(liquid_movers)}")
    for symbol, change, turnover in sorted(liquid_movers, key=lambda x: abs(x[1]), reverse=True)[:30]:
        print(f"MOVER {symbol}: 24h={change:+.2f}% turnover={turnover:,.0f} USDT")

    btc_contract = contracts.get("BTCUSDT")
    if not btc_contract:
        raise KcexAPIError("BTCUSDT was not found among active KCEX USDT markets")
    candles = client.get_klines(str(btc_contract["_api_symbol"]), "Min60", 100)
    print(f"BTC 1h completed candles: {len(candles)}")
    print(f"Latest closed BTC candle: {candles[-1]}")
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


def select_candidates(candidates: list[tuple], state: dict[str, Any]) -> list[tuple]:
    """Always scan the most liquid/extreme names; rotate through the rest each run."""
    cap = max(1, config.MAX_CANDIDATES_PER_SCAN)
    if len(candidates) <= cap:
        return candidates
    head_n = min(max(0, config.ALWAYS_SCAN_TOP_N), cap)
    head, tail = candidates[:head_n], candidates[head_n:]
    take = cap - head_n
    if take <= 0 or not tail:
        return head
    try:
        cursor = int(state.get("scan_cursor", 0) or 0) % len(tail)
    except (TypeError, ValueError):
        cursor = 0
    rotated = (tail[cursor:] + tail[:cursor])[:take]
    state["scan_cursor"] = (cursor + take) % len(tail)
    return head + rotated


def fetch_bundle(client: KcexClient, external_client: Any, symbol: str, api_symbol: str,
                 native_flow_symbols: set[str], external_flow_symbols: set[str]) -> dict[str, Any]:
    """Network part of one symbol's analysis (runs in a worker thread)."""
    delay = config.REQUEST_DELAY_SECONDS
    bundle: dict[str, Any] = {}
    bundle["c5"] = client.get_klines(api_symbol, "Min5", config.KLINE_LIMIT)
    time.sleep(delay)
    bundle["c15"] = client.get_klines(api_symbol, "Min15", config.KLINE_LIMIT)
    time.sleep(delay)
    bundle["c1h"] = client.get_klines(api_symbol, "Min60", config.KLINE_LIMIT)
    bundle["depth"] = bundle["trades"] = None
    if symbol in native_flow_symbols:
        try:
            bundle["depth"] = client.get_orderbook(api_symbol, 50)
            time.sleep(delay)
            bundle["trades"] = client.get_recent_trades(api_symbol)
        except Exception as flow_exc:
            print(f"KCEX FLOW UNAVAILABLE | {symbol}: {type(flow_exc).__name__}")
    bundle["external"] = {}
    if external_client is not None and symbol in external_flow_symbols:
        try:
            bundle["external"] = external_client.get_snapshot(symbol)
        except Exception as flow_exc:
            print(f"EXTERNAL FLOW UNAVAILABLE | {symbol}: {type(flow_exc).__name__}")
    return bundle


def merge_flow(ticker: dict[str, Any], state: dict[str, Any], symbol: str,
               depth: Any, trades: Any, external_flow: dict[str, Any]) -> tuple[dict[str, Any], float | None, dict[str, Any]]:
    native_flow = build_kcex_flow_snapshot(ticker, depth, trades)
    oi_change = get_oi_change(state, symbol, ticker.get("open_interest"))
    if oi_change is not None:
        native_flow["oi_change_pct"] = oi_change
        if "KCEX_NATIVE" not in native_flow.setdefault("sources", []):
            native_flow["sources"].append("KCEX_NATIVE")
    flow_data = dict(native_flow)
    if external_flow.get("cvd_ratio") is not None:
        flow_data["cvd_ratio"] = external_flow["cvd_ratio"]
    elif external_flow.get("taker_cvd_ratio") is not None:
        flow_data["cvd_ratio"] = external_flow["taker_cvd_ratio"]
        flow_data["taker_buy_sell_ratio"] = external_flow.get("taker_buy_sell_ratio")
    if external_flow.get("trade_count") is not None:
        flow_data["trade_count"] = external_flow["trade_count"]
    if native_flow.get("native_cvd_ratio") is not None:
        flow_data["last_trade_time"] = native_flow.get("native_last_trade_time")
    elif external_flow.get("cvd_ratio") is not None:
        flow_data["last_trade_time"] = external_flow.get("last_trade_time")
    if external_flow.get("depth_imbalance") is not None:
        flow_data["depth_imbalance"] = external_flow["depth_imbalance"]
    if native_flow.get("funding_rate") is None and external_flow.get("funding_rate") is not None:
        flow_data["funding_rate"] = external_flow["funding_rate"]
    if native_flow.get("oi_change_pct") is None and external_flow.get("oi_change_pct") is not None:
        flow_data["oi_change_pct"] = external_flow["oi_change_pct"]
    if native_flow.get("native_trade_count") is not None:
        flow_data["native_trade_count"] = native_flow["native_trade_count"]
    if external_flow.get("long_short_ratio") is not None:
        flow_data["long_short_ratio"] = external_flow["long_short_ratio"]
    sources = list(native_flow.get("sources", []))
    if external_flow.get("available"):
        sources.append("BINANCE_UM")
    flow_data["sources"] = list(dict.fromkeys(sources))
    flow_data["external_reference"] = external_flow if external_flow else None
    return flow_data, oi_change, native_flow


def btc_trend_filter(client: KcexClient, contracts: dict[str, dict[str, Any]]) -> tuple[bool, bool, float | None]:
    """Return (block_long, block_short, btc_1h_change_pct)."""
    if not config.BTC_FILTER_ENABLED:
        return False, False, None
    contract = contracts.get("BTCUSDT")
    if not contract:
        return False, False, None
    try:
        candles = client.get_klines(str(contract["_api_symbol"]), "Min15", 40)
        change = (float(candles[-1]["close"]) / float(candles[-5]["close"]) - 1.0) * 100.0
    except Exception as exc:
        print(f"BTC FILTER UNAVAILABLE | {type(exc).__name__}")
        return False, False, None
    return change <= -config.BTC_FILTER_MOVE_PCT, change >= config.BTC_FILTER_MOVE_PCT, change


def fetch_btc_hourly(client: KcexClient, contracts: dict[str, dict[str, Any]]) -> list[dict[str, float]] | None:
    """BTC 1h candles for the altcoin trend gate (None if unavailable)."""
    contract = contracts.get("BTCUSDT")
    if not contract:
        return None
    try:
        return client.get_klines(str(contract["_api_symbol"]), "Min60", config.KLINE_LIMIT)
    except Exception as exc:
        print(f"BTC HOURLY UNAVAILABLE | {type(exc).__name__}")
        return None


def fetch_hourly_symbol(client: KcexClient, contracts: dict[str, dict[str, Any]], symbol: str) -> list[dict[str, float]] | None:
    contract = contracts.get(symbol)
    if not contract:
        return None
    try:
        return client.get_klines(str(contract["_api_symbol"]), "Min60", config.KLINE_LIMIT)
    except Exception as exc:
        print(f"{symbol} HOURLY UNAVAILABLE | {type(exc).__name__}")
        return None


def run_tracking_only(client: KcexClient) -> int:
    """Run the TP/SL monitor without scanning for new setups."""
    state = load_state()
    tracked_events = 0
    if not config.TRACKING_ENABLED or (not live_signals(state) and not state.get("active_batch_id")):
        print("TRACKER | no open or pending signals")
        return 0
    tickers_by_symbol: dict[str, dict[str, Any]] = {}
    try:
        for raw in client.get_tickers():
            normalized = normalize_ticker(raw)
            if normalized:
                tickers_by_symbol[normalized["symbol"]] = normalized
        tracked_events = check_tracked(state, client, tickers_by_symbol, send_with_retry)
    except Exception as exc:
        print(f"TRACKING ERROR | {type(exc).__name__}: {exc}")
    save_state(state)
    print(f"TRACKER COMPLETE | live={len(live_signals(state))} events={tracked_events}")
    return tracked_events


REJECT_LABELS_FA = {
    "composite_rejected": "اجماع اندیکاتورها کافی نبود",
    "consensus_rejected": "جهت مشخص نشد",
    "trend_rejected": "فیلتر روند",
    "trend_alignment_rejected": "روند ۴H و ۱H هم‌جهت نبود",
    "entry_confirmation_rejected": "تأیید قیمت/حجم ۱۵ دقیقه کافی نبود",
    "late_entry_rejected": "ورود بیش از حد دیرهنگام بود",
    "risk_or_room_rejected": "حد ضرر یا فضای کافی تا TP3 وجود نداشت",
    "structure_rejected": "ساختار بازار تأیید نکرد",
    "quality_rejected": "فیلتر کیفیت ورود",
    "quality_score_rejected": "امتیاز کیفیت پایین بود",
    "early_rejected": "تریگر ورود زودهنگام نبود",
    "cost_rejected": "اسپرد/هزینه زیاد",
    "volatility_rejected": "نوسان نامناسب",
    "btc_rejected": "فیلتر بیت‌کوین",
    "cooldown": "کول‌داون",
    "cooldown_suppressed": "سیگنال تکراری/کول‌داون فعال است",
    "sl_locked": "قفل بعد از SL",
    "corr_capped": "سقف هم‌جهت",
    "below_turnover": "حجم معاملات کم",
    "critical_news_risk": "ریسک خبری شدید",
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

    # 1) Follow up on open signals first: announce TP / SL hits.
    tracked_events = 0
    if config.TRACKING_ENABLED:
        try:
            tracked_events = check_tracked(state, client, tickers_by_symbol, send_with_retry)
            save_state(state)
        except Exception as exc:
            print(f"TRACKING ERROR | {type(exc).__name__}: {exc}")

    active_batch_id = state.get("active_batch_id")
    if active_batch_id and any(
        str(sig.get("batch_id") or "") == str(active_batch_id)
        for sig in live_signals(state).values()
    ):
        print(f"BATCH ACTIVE | {len([s for s in live_signals(state).values() if str(s.get('batch_id') or '') == str(active_batch_id)])} signal(s) still pending/open; discovery paused")
        save_state(state)
        return 0, 0, 0
    # Also respect any live records from a pre-batch version of the bot.
    if live_signals(state):
        print(f"LEGACY TRACKING ACTIVE | {len(live_signals(state))} signal(s) still open; discovery paused")
        save_state(state)
        return 0, 0, 0

    if trading_paused(state):
        print("SIGNALS PAUSED | loss-streak circuit breaker active; tracking only")
        save_state(state)
        return 0, 0, 0

    stats = {
        "contracts_active_usdt": len(contracts), "ticker_matched": 0,
        "ticker_missing": 0, "turnover_missing": 0, "below_turnover": 0,
        "change_missing": 0, "candidates": 0, "analyzed": 0,
        "consensus_rejected": 0, "coverage_rejected": 0,
        "volatility_rejected": 0, "risk_rejected": 0, "early_rejected": 0,
        "quality_rejected": 0, "indicator_rejected": 0, "btc_rejected": 0,
        "cost_rejected": 0, "corr_capped": 0, "sl_locked": 0, "trend_rejected": 0,
        "professional_rejected": 0, "composite_rejected": 0, "structure_rejected": 0,
        "cooldown_suppressed": 0, "signals_found": 0, "errors": 0,
        "native_flow_symbols": 0, "external_flow_symbols": 0, "time_budget_cut": 0,
        "quality_score_rejected": 0, "critical_news_risk": 0, "fetch_errors": 0,
        "trend_alignment_rejected": 0, "entry_confirmation_rejected": 0,
        "late_entry_rejected": 0, "spike_rejected": 0,
        "risk_or_room_rejected": 0, "invalid_price": 0,
    }

    candidates: list[tuple[int, float, float, str, dict[str, Any], dict[str, Any]]] = []
    vote_audits: list[dict[str, Any]] = []
    for symbol, contract in contracts.items():
        if config.BTC_ONLY_MODE and symbol != config.BTC_SYMBOL:
            continue
        ticker = tickers_by_symbol.get(symbol)
        if ticker is None:
            stats["ticker_missing"] += 1
            continue
        stats["ticker_matched"] += 1
        turnover, change = ticker.get("turnover_usdt"), ticker.get("change_pct")
        if turnover is None:
            stats["turnover_missing"] += 1
            continue
        if turnover < config.MIN_24H_TURNOVER_USDT and not config.BTC_ONLY_MODE:
            stats["below_turnover"] += 1
            continue
        if change is None:
            stats["change_missing"] += 1
            continue
        extreme = change >= config.LONG_EXTREME_CHANGE_PCT or change <= config.SHORT_EXTREME_CHANGE_PCT
        priority = 1 if extreme else 0
        candidates.append((priority, turnover, abs(change), symbol, ticker, contract))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    stats["candidates"] = len(candidates)
    candidates = select_candidates(candidates, state)
    native_flow_symbols = {x[3] for x in candidates[:max(0, config.NATIVE_FLOW_MAX_SYMBOLS_PER_SCAN)]}
    external_flow_symbols = {x[3] for x in candidates[:max(0, config.EXTERNAL_FLOW_MAX_SYMBOLS_PER_SCAN)]} if config.EXTERNAL_FLOW_ENABLED else set()
    external_client = BinanceFuturesMarketData() if external_flow_symbols else None
    # No Bitcoin/global-market filter or BTC-derived ranking context.
    block_long = block_short = False
    btc_change = None
    btc_hourly = None
    market_context = {}
    if config.NEWS_INTELLIGENCE_ENABLED:
        intelligence = get_market_intelligence(state)
    else:
        intelligence = {"items": [], "fear_greed": None, "headline_count": 0}
    print(f"NEWS INTELLIGENCE | headlines={intelligence.get('headline_count', 0)} feeds={intelligence.get('feed_count', 0)} errors={len(intelligence.get('source_errors', []))}")
    print(f"MARKET REGIME | {market_context.get('regime')} breadth={market_context.get('breadth_pct')}")

    print(
        f"MARKET INVENTORY | raw_contracts={len(contracts_raw)} active_USDT={len(contracts)} "
        f"exclusions={contract_reasons} tickers={len(tickers_by_symbol)} "
        f"matched={stats['ticker_matched']} scanning={len(candidates)}/{stats['candidates']} "
        f"btc_1h={'n/a' if btc_change is None else f'{btc_change:+.2f}%'} tracked_events={tracked_events}"
    )

    signal_candidates: list[dict[str, Any]] = []
    executor = ThreadPoolExecutor(max_workers=config.FETCH_WORKERS)
    futures = {}
    for _priority, _turnover, _abs_change, symbol, ticker, contract in candidates:
        futures[symbol] = executor.submit(
            fetch_bundle, client, external_client, symbol, str(contract["_api_symbol"]),
            native_flow_symbols, external_flow_symbols,
        )

    for _priority, _turnover, _abs_change, symbol, ticker, contract in candidates:
        remaining = deadline - time.time()
        if remaining <= 0:
            stats["time_budget_cut"] = 1
            print("TIME BUDGET REACHED | remaining symbols skipped this run")
            break
        try:
            api_symbol = str(contract["_api_symbol"])
            try:
                bundle = futures[symbol].result(timeout=remaining)
            except FutureTimeout:
                stats["time_budget_cut"] = 1
                print("TIME BUDGET REACHED | remaining symbols skipped this run")
                break
            except Exception as fetch_exc:
                stats["fetch_errors"] += 1
                stats["errors"] += 1
                print(f"FETCH ERROR | {symbol}: {type(fetch_exc).__name__}: {str(fetch_exc)[:300]}")
                continue
            candles_5m, candles_15m, candles_1h = bundle["c5"], bundle["c15"], bundle["c1h"]
            stats["analyzed"] += 1

            flow_data, oi_change, native_flow = merge_flow(
                ticker, state, symbol, bundle["depth"], bundle["trades"], bundle["external"] or {}
            )
            if native_flow.get("available"):
                stats["native_flow_symbols"] += 1
            if (bundle["external"] or {}).get("available"):
                stats["external_flow_symbols"] += 1

            def precheck(direction: str) -> str | None:
                # No duplicates: SL lock, cooldown, or an identical trade still open.
                open_same = any(s.get("symbol") == symbol for s in live_signals(state).values())
                if symbol_sl_locked(state, symbol):
                    return "sl_locked"
                if open_same or signal_is_on_cooldown(state, symbol, direction):
                    return "cooldown_suppressed"
                return None

            symbol_intel = score_symbol_intelligence(symbol, intelligence)
            candidate, reject, detail = evaluate_symbol(
                symbol, ticker, candles_5m, candles_15m, candles_1h, flow_data, oi_change,
                block_long=False, block_short=False, precheck=precheck,
                btc_c1h=None, market_context={},
                symbol_intel=symbol_intel,
            )
            if candidate is None:
                stats[reject] = stats.get(reject, 0) + 1
                audit_votes = build_equal_votes(candles_5m, candles_15m, candles_1h, ticker, flow_data, oi_change)
                audit_summary = summarize_votes(audit_votes, threshold=float(config.MIN_CONSENSUS_PCT))
                vote_audits.append({
                    "symbol": symbol, "votes": audit_votes, "summary": audit_summary,
                    "reject": str(reject or "unknown"), "detail": str(detail or ""),
                    "candidate": False,
                })
                if detail:
                    print(f"{str(reject).upper()} | {symbol} {detail}")
                continue
            candidate["api_symbol"] = api_symbol
            vote_audits.append({
                "symbol": symbol, "votes": candidate.get("votes", {}),
                "summary": candidate.get("consensus", {}), "reject": None,
                "detail": "", "candidate": True,
            })
            signal_candidates.append(candidate)
            stats["signals_found"] += 1
            print(
                f"SIGNAL CANDIDATE | {symbol} {candidate['direction']} "
                f"quality={candidate['quality_score']:.1f}/100 "
                f"triggers={candidate['triggers']} quality={candidate['quality_score']:.1f}/100"
            )
        except Exception as exc:
            stats["errors"] += 1
            print(f"ANALYSIS ERROR | {symbol}: {type(exc).__name__}: {exc}")
    executor.shutdown(wait=False, cancel_futures=True)

    ranked_options = rank_entry_options(signal_candidates)
    # Up to three ideas per batch, at most one pending limit; choose the best
    # ranked option for each symbol and never emit duplicate entry styles.
    open_by_direction = {LONG: 0, SHORT: 0}
    for open_sig in live_signals(state).values():
        if open_sig.get("direction") in open_by_direction:
            open_by_direction[open_sig["direction"]] += 1
    signals_to_send, direction_capped = select_ranked_options(
        ranked_options,
        max_signals=config.MAX_SIGNALS_PER_SCAN,
        max_limits=config.MAX_LIMIT_SIGNALS_PER_SCAN,
        max_same_direction=config.MAX_OPEN_SAME_DIRECTION,
        open_by_direction=open_by_direction,
    )
    stats["corr_capped"] += direction_capped
    limit_count = sum(1 for x in signals_to_send if x.get("entry_type") == "LIMIT")
    if len(ranked_options) > len(signals_to_send):
        print(
            f"TOP-N | selected={len(signals_to_send)} max_total={config.MAX_SIGNALS_PER_SCAN} "
            f"limit_selected={limit_count} held_back={len(ranked_options) - len(signals_to_send)}"
        )

    sent = 0
    batch_id = f"B{int(started * 1000)}"
    for item in signals_to_send:
        symbol, direction = item["symbol"], item["direction"]
        message = build_signal_message(
            symbol, item["ticker"], item["consensus"], item["votes"],
            item["metrics"], item["risk"], item["oi_change"], item["priority"],
            professional=item["professional"], decision=item["decision"],
            master_vote=item["master_vote"], triggers=item.get("triggers"),
            symbol_intel=item.get("symbol_intel"),
            market_context=item.get("market_context"), trend=item.get("trend"),
            quality_score=float(item.get("quality_score", 0.0)),
            entry_type=item.get("entry_type", "MARKET"),
        )
        try:
            # Signals are grouped into a batch. A pending LIMIT is monitored
            # until fill/cancel; active trades are tracked through TP1/TP2/TP3,
            # SL or the two-hour market-price time exit.
            if getattr(client, "using_fallback", False):
                message += f"\n\nℹ️ منبع داده: {config.FALLBACK_NAME} (دسترسی به KCEX ممکن نبود؛ قیمت‌ها نزدیک ولی نه دقیقاً KCEX است)"
            send_with_retry(message)
            mark_signal_sent(state, symbol, direction)
            if config.TRACKING_ENABLED:
                track_id = add_tracked(
                    state, symbol, item["api_symbol"], direction, item["risk"],
                    batch_id=batch_id, entry_type=item.get("entry_type", "MARKET"),
                )
                state["active_batch_id"] = batch_id
                try:
                    m = item["metrics"]
                    tk = item["ticker"]
                    rk = item["risk"]
                    signal_log.add_open({
                        "id": track_id, "symbol": symbol, "group": signal_log.symbol_group(symbol),
                        "direction": direction, "entry_type": item.get("entry_type", "MARKET"),
                        "batch_id": batch_id, "entry": rk["entry"], "sl": rk["sl"],
                        "tp1": rk["tp1"], "tp2": rk["tp2"], "tp3": rk["tp3"],
                        "risk_pct": f"{rk['risk_pct']:.3f}",
                        "votes_pct": "",
                        "quality": f"{float(item.get('quality_score', 0.0)):.1f}",
                        "triggers": "|".join(item.get("triggers") or []),
                        "atr_pct": f"{float(m.get('atr_pct', 0.0) or 0.0):.3f}",
                        "btc_1h_pct": "" if btc_change is None else f"{btc_change:.2f}",
                        "turnover_usdt": int(tk.get("turnover_usdt") or 0),
                        "change_24h_pct": "" if tk.get("change_pct") is None else f"{float(tk['change_pct']):.2f}",
                        "spread_pct": f"{float(m.get('spread_pct', 0.0) or 0.0):.4f}",
                        "cost_ratio": f"{float(m.get('cost_ratio', 0.0) or 0.0):.3f}",
                    })
                except Exception as log_exc:
                    print(f"SIGNAL LOG ERROR | {symbol}: {type(log_exc).__name__}: {log_exc}")
            print(f"SIGNAL SENT | {symbol} {direction} type={item.get('entry_type', 'MARKET')} entry={item['risk']['entry']:.8g} batch={batch_id}")
            save_state(state)
            sent += 1
            time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
        except Exception as exc:
            stats["errors"] += 1
            print(f"TELEGRAM ERROR | {symbol}: {type(exc).__name__}: {exc}")

    # Send the same complete audit layout for every analyzed symbol, including
    # symbols rejected before entry and symbols with no directional consensus.
    for audit in vote_audits[:80]:
        symbol = audit["symbol"]
        summary = audit["summary"] or {}
        votes = audit["votes"] or {}
        long_pct = float(summary.get("long_pct", 0.0) or 0.0)
        short_pct = float(summary.get("short_pct", 0.0) or 0.0)
        long_count = int(summary.get("long_votes", 0) or 0)
        short_count = int(summary.get("short_votes", 0) or 0)
        neutral_count = int(summary.get("neutral_votes", 0) or 0)
        missing_count = int(summary.get("unavailable_votes", 0) or 0)
        directional_count = int(summary.get("directional_votes", summary.get("valid_votes", 0)) or 0)
        if audit["reject"]:
            reject_key = audit["reject"]
            reject_label = REJECT_LABELS_FA.get(reject_key, reject_key)
            detail = f" — {audit['detail']}" if audit["detail"] else ""
            outcome = f"❌ سیگنالی موجود نیست؛ دلیل: {reject_label}{detail}"
        elif summary.get("passed"):
            outcome = f"✅ اجماع {summary.get('direction')} تأیید شد؛ سایر فیلترهای ورود نیز عبور کردند"
        else:
            outcome = "❌ سیگنالی موجود نیست؛ اجماع جهت‌دار به حداقل ۶۰٪ نرسید"
        header = (
            f"🔍 {symbol}\n"
            f"🟢 رأی مثبت: {long_count}\n"
            f"🔴 رأی منفی: {short_count}\n"
            f"⚪ رأی خنثی: {neutral_count}\n"
            f"⚫ بدون داده: {missing_count}\n\n"
            f"📊 اجماع مثبت: {long_pct:.1f}% | اجماع منفی: {short_pct:.1f}%\n"
            f"مخرج اجماع: {directional_count} رأی معتبر از ۱۰۰ ابزار\n"
            f"حدنصاب: {config.MIN_CONSENSUS_PCT:.0f}%؛ خنثی و بدون داده در مخرج نیستند\n\n"
            f"نتیجه: {outcome}\n\n"
            "🧾 دلیل رأی تک‌تک ابزارها:"
        )
        try:
            send_with_retry(header)
            audit_lines = explain_votes(votes)
            for offset in range(0, len(audit_lines), 18):
                send_with_retry("\n".join(audit_lines[offset:offset + 18]))
                time.sleep(config.TELEGRAM_SEND_DELAY_SECONDS)
        except Exception as report_exc:
            print(f"VOTE AUDIT ERROR | {symbol}: {type(report_exc).__name__}: {report_exc}")
            continue

    save_state(state)
    maybe_send_heartbeat(state, stats, sent)
    print(
        "SCAN COMPLETE | "
        f"active_USDT={stats['contracts_active_usdt']} matched={stats['ticker_matched']} "
        f"candidates={stats['candidates']} analyzed={stats['analyzed']} "
        f"signals_found={stats['signals_found']} sent={sent} tracked_events={tracked_events} "
        f"native_flow={stats['native_flow_symbols']} external_flow={stats['external_flow_symbols']} "
        f"structure_rejected={stats['structure_rejected']} composite_rejected={stats['composite_rejected']} "
        f"quality_rejected={stats['quality_rejected']} early_rejected={stats['early_rejected']} "
        f"btc_rejected={stats['btc_rejected']} cost_rejected={stats['cost_rejected']} trend_rejected={stats['trend_rejected']} sl_locked={stats['sl_locked']} corr_capped={stats['corr_capped']} consensus_rejected={stats['consensus_rejected']} "
        f"volatility_rejected={stats['volatility_rejected']} cooldown={stats['cooldown_suppressed']} "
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
