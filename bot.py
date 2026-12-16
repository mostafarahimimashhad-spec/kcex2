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
from signal_selection import rank_entry_options, select_ranked_options
from telegram_sender import TelegramRateLimitError, send_message
from tracker import (add_tracked, check_tracked, live_signals, target_allocations, target_prices,
                     daily_flat_time_reached)
from news_intelligence import get_market_intelligence, score_symbol_intelligence
import signal_log
import evaluation_log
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
    reasons = {"inactive": 0, "not_usdt_contract": 0, "missing_symbol": 0, "non_crypto_instrument": 0}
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
        # MEXC's contract metadata labels TradFi/stock-style products separately.
        # Do not mix those symbols into a crypto-perpetual scan; keep unknown labels.
        type_label = contract.get("typeLabel", contract.get("type_label"))
        if type_label not in (None, "") and str(type_label).strip() in {"1", "2"}:
            reasons["non_crypto_instrument"] += 1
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


def fetch_btc_trend(client: KcexClient, contracts_raw: list[dict[str, Any]]) -> dict[str, Any]:
    """Fetch BTC separately (it is excluded from signal candidates) and classify 1h/4h trend."""
    from pipeline import _completed_1h, classify_multi_tf_trend

    btc_api_symbol = next((
        contract_symbol(row) for row in contracts_raw
        if normalize_symbol(contract_symbol(row)) == "BTCUSDT"
    ), "BTCUSDT")
    try:
        candles = client.get_klines(btc_api_symbol, "Min60", config.KLINE_LIMIT)
        candles = _completed_1h(candles, time.time())
        trend = classify_multi_tf_trend(candles)
        trend["api_symbol"] = btc_api_symbol
        print(f"BTC TREND | 1h={trend.get('1h')} 4h={trend.get('4h')} combined={trend.get('direction')}")
        return trend
    except Exception as exc:
        print(f"BTC TREND UNAVAILABLE | {type(exc).__name__}: {str(exc)[:180]}")
        return {"direction": NEUTRAL, "1h": NEUTRAL, "4h": NEUTRAL,
                "1h_change_pct": 0.0, "4h_change_pct": 0.0, "api_symbol": btc_api_symbol}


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



def _level_entry_for_output(item: dict[str, Any], output_direction: str) -> dict[str, Any] | None:
    """Entry for the delivered side on the nearest peak/resistance (SHORT) or trough/support (LONG).

    Uses the 1h/4h structure levels already computed by the analysis; analysis,
    scoring and selection are not changed. Returns None when no usable level exists
    (the caller then keeps the plain mirrored entry).
    """
    if not config.LEVEL_ENTRY_ENABLED:
        return None
    metrics = item.get("metrics") or {}
    risk = item.get("risk") or {}
    try:
        price = float((item.get("ticker") or {}).get("last_price"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    levels: list[float] = []
    for raw in (metrics.get("recent_support"), metrics.get("recent_resistance"),
                risk.get("structure_level"), risk.get("opposing_level")):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            levels.append(value)
    try:
        atr_value = float(metrics.get("atr"))
    except (TypeError, ValueError):
        atr_value = 0.0
    if not math.isfinite(atr_value) or atr_value <= 0:
        atr_value = price * 0.002
    buffer = config.LEVEL_ENTRY_BUFFER_ATR * atr_value

    if output_direction == SHORT:
        above = [x for x in levels if x > price]
        if not above:
            return None
        level, kind = min(above), "RESISTANCE"
        distance_atr = (level - price) / atr_value
        entry = level - buffer
        at_level = entry <= price
    else:
        below = [x for x in levels if x < price]
        if not below:
            return None
        level, kind = max(below), "SUPPORT"
        distance_atr = (price - level) / atr_value
        entry = level + buffer
        at_level = entry >= price
    if config.LEVEL_ENTRY_MAX_ATR > 0 and distance_atr > config.LEVEL_ENTRY_MAX_ATR:
        return None
    if at_level:  # price is already sitting on the level
        return {"entry": price, "entry_type": "MARKET", "level": level, "kind": kind}
    return {"entry": entry, "entry_type": "LIMIT", "level": level, "kind": kind}


def reverse_final_signal_output(item: dict[str, Any]) -> str:
    """Reverse only the side delivered to Telegram; keep analysis/selection untouched.

    Risk and target distances are mirrored around the delivered entry so the
    stop and take-profit levels remain on the correct side of the new direction.
    For a LIMIT setup, the entry is mirrored around the current market price so
    the opposite-side limit remains a pullback-style alert.

    Returns the original analytical direction for unchanged cooldown handling.
    """
    original_direction = str(item.get("direction", "")).upper()
    if original_direction not in (LONG, SHORT):
        raise ValueError(f"cannot reverse unsupported direction: {original_direction!r}")
    output_direction = SHORT if original_direction == LONG else LONG

    risk = dict(item.get("risk") or {})
    try:
        old_entry = float(risk["entry"])
        old_stop = float(risk["sl"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("signal requires valid entry and stop before reversal") from exc
    if not all(math.isfinite(x) and x > 0 for x in (old_entry, old_stop)):
        raise ValueError("signal entry/stop must be finite positive prices")

    new_entry = old_entry
    entry_type = str(item.get("entry_type", "MARKET") or "MARKET").upper()
    if entry_type == "LIMIT":
        ticker = item.get("ticker") or {}
        try:
            market_price = float(ticker.get("last_price"))
        except (TypeError, ValueError):
            market_price = 0.0
        # Reflect the pullback entry across spot: LONG limit below market
        # becomes SHORT limit above market, and vice versa.
        if math.isfinite(market_price) and market_price > 0:
            mirrored_entry = 2.0 * market_price - old_entry
            if math.isfinite(mirrored_entry) and mirrored_entry > 0:
                new_entry = mirrored_entry

    new_entry_type = entry_type
    level_entry = _level_entry_for_output(item, output_direction)
    if level_entry is not None:
        new_entry = float(level_entry["entry"])
        new_entry_type = str(level_entry["entry_type"])
        risk["entry_level"] = float(level_entry["level"])
        risk["entry_level_kind"] = str(level_entry["kind"])

    stop_distance = abs(old_entry - old_stop)
    if stop_distance <= 0:
        raise ValueError("signal stop distance must be positive")
    risk["entry"] = new_entry
    risk["sl"] = new_entry + stop_distance if output_direction == SHORT else new_entry - stop_distance
    risk["risk_pct"] = stop_distance / new_entry * 100.0

    target_count = 0
    for index in (1, 2, 3):
        key = f"tp{index}"
        raw_target = risk.get(key)
        if raw_target in (None, ""):
            break
        try:
            old_target = float(raw_target)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {key} before reversal") from exc
        if not math.isfinite(old_target) or old_target <= 0:
            raise ValueError(f"invalid {key} before reversal")
        distance = abs(old_target - old_entry)
        if distance <= 0:
            raise ValueError(f"{key} distance must be positive")
        risk[key] = new_entry - distance if output_direction == SHORT else new_entry + distance
        if risk[key] <= 0:
            raise ValueError(f"reversed {key} is not a valid positive price")
        target_count += 1
    if target_count == 0:
        raise ValueError("signal requires TP1 before reversal")
    # TP1, TP2 and TP3 are always delivered; fill any missing one from the R ladder.
    for index in range(target_count + 1, 4):
        multiple = float(config.TP_R_MULTIPLIERS[index - 1])
        filled = (new_entry - stop_distance * multiple if output_direction == SHORT
                  else new_entry + stop_distance * multiple)
        if filled > 0:
            risk[f"tp{index}"] = filled

    # Structure metadata belongs to the opposite side after mirroring.
    if "structure_level" in risk or "opposing_level" in risk:
        old_structure = risk.get("structure_level")
        old_opposing = risk.get("opposing_level")
        risk["structure_level"] = old_opposing
        risk["opposing_level"] = old_structure

    item["analysis_direction"] = original_direction
    item["direction"] = output_direction
    item["entry_type"] = new_entry_type
    item["risk"] = risk

    consensus = dict(item.get("consensus") or {})
    consensus["analysis_direction"] = original_direction
    consensus["direction"] = output_direction
    item["consensus"] = consensus

    master_vote = dict(item.get("master_vote") or {})
    master_vote["analysis_direction"] = original_direction
    master_vote["direction"] = output_direction
    item["master_vote"] = master_vote

    support = dict(item.get("support") or {})
    if "agree_pct" in support or "oppose_pct" in support:
        support["agree_pct"], support["oppose_pct"] = (
            support.get("oppose_pct", 0.0), support.get("agree_pct", 0.0)
        )
    item["support"] = support
    return original_direction

def build_signal_message(
    symbol: str,
    ticker: dict[str, Any],
    consensus: dict[str, Any],
    metrics: dict[str, float],
    risk: dict[str, float],
    support: dict[str, Any] | None = None,
    entry_type: str = "MARKET",
    signal_reasons: list[str] | None = None,
    strategy_type: str = "CONTINUATION",
) -> str:
    """Telegram signal card with the four requested weighted vote groups."""
    direction = str(consensus.get("direction", NEUTRAL))
    analysis_direction = str(consensus.get("analysis_direction") or direction)
    is_reversed_output = analysis_direction != direction
    is_long = direction == LONG
    emoji = "🟢" if is_long else "🔴"
    entry = float(risk["entry"])
    sl_pct = directional_return_pct(direction, entry, float(risk["sl"]))
    atr_pct = metrics.get("atr_pct", float("nan"))
    leverage = recommended_leverage(
        ticker.get("change_pct"),
        atr_pct if isinstance(atr_pct, (int, float)) and math.isfinite(float(atr_pct)) else 99.0,
    )
    is_limit = str(entry_type).upper() == "LIMIT"
    level_kind = str(risk.get("entry_level_kind") or "")
    level_name = {"RESISTANCE": "مقاومت/سقف", "SUPPORT": "حمایت/کف"}.get(level_kind, "")
    if is_limit and level_name:
        entry_line = f"⏳ ورود لیمیت روی {level_name}: <code>{fmt_price(entry)}</code>"
    elif is_limit:
        entry_line = f"⏳ ورود پیشنهادی روی پولبک: <code>{fmt_price(entry)}</code>"
    elif level_name:
        entry_line = f"⚡ ورود روی {level_name}: <code>{fmt_price(entry)}</code>"
    else:
        entry_line = f"⚡ ورود: <code>{fmt_price(entry)}</code>"
    support = support or {}
    if int(support.get("active", 0) or 0) >= config.MIN_SUPPORT_ACTIVE:
        support_line = (f"✅ تأییدیه‌ها: <b>{float(support['agree_pct']):.0f}%</b> موافق"
                        f" · {float(support['oppose_pct']):.0f}% مخالف")
    else:
        support_line = "✅ تأییدیه‌ها: داده کافی نبود"
    targets = target_prices({**risk, "entry": entry}, direction)
    if not targets:
        raise ValueError("TP1 is required to build a signal message")
    components = consensus.get("components") or {}
    total = float(consensus.get("master_score", consensus.get("weighted_score", 0.0)) or 0.0)
    indicator_points = float(components.get("indicators_points", 0.0) or 0.0)
    sr_points = float(components.get("support_resistance_points", 0.0) or 0.0)
    btc_points = float(components.get("btc_points", 0.0) or 0.0)
    trend_points = float(components.get("trend_points", 0.0) or 0.0)
    indicator_pct = float(components.get("indicators_pct", 0.0) or 0.0)
    lines = [
        f"{emoji} <b>{direction} · {symbol}</b>",
        *([f"🔁 خروجی معکوس رأی تحلیل اصلی: {analysis_direction} → {direction}"] if is_reversed_output else []),
        f"🧭 نوع ستاپ: {'بازگشت روند' if strategy_type == 'REVERSAL' else 'ادامه روند'}",
        (f"⚖️ امتیاز اجماع تحلیل اصلی: <b>{total:.0f}/100</b> · امتیاز وزنی اندیکاتورها {indicator_points:.0f}/20 ({indicator_pct:.0f}%) "
         f"· حمایت/مقاومت {sr_points:.0f}/40 · BTC {btc_points:.0f}/10 · روند {trend_points:.0f}/30"),
        support_line,
        "🔎 دلایل سیگنال (تحلیل اصلی): " + ("؛ ".join((signal_reasons or [])[:4]) if signal_reasons else "هم‌جهتی ۱H و ۴H"),
        "",
        entry_line,
        f"⛔ حد ضرر ساختاری: <code>{fmt_price(float(risk['sl']))}</code> ({signed_pct(sl_pct)})",
    ]
    alloc = target_allocations(len(targets))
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


def select_candidates(candidates: list[tuple], state: dict[str, Any]) -> list[tuple]:
    """Keep the liquid scan universe intact; the 10-signal cap is applied after scoring."""
    return candidates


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
        # Some read-only adapters (and test doubles) expose candles/tickers but
        # not native order-book/trade endpoints. Treat that feed as optional;
        # never fail an otherwise valid scan because an optional method is absent.
        get_orderbook = getattr(client, "get_orderbook", None)
        get_recent_trades = getattr(client, "get_recent_trades", None)
        if callable(get_orderbook) and callable(get_recent_trades):
            try:
                bundle["depth"] = get_orderbook(api_symbol, 50)
                time.sleep(delay)
                bundle["trades"] = get_recent_trades(api_symbol)
            except Exception as flow_exc:
                print(f"KCEX FLOW UNAVAILABLE | {symbol}: {type(flow_exc).__name__}: {str(flow_exc)[:180]}")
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
    has_pending_notices = any(
        isinstance(sig, dict) and sig.get("pending_notifications")
        for sig in (state.get("tracked_signals", {}) or {}).values()
    )
    if not config.TRACKING_ENABLED or (not live_signals(state) and not state.get("active_batch_id") and not has_pending_notices):
        print("TRACKER | no open or pending signals")
        return 0
    tickers_by_symbol: dict[str, dict[str, Any]] = {}
    try:
        ticker_rows = client.get_tickers()
        for raw in ticker_rows:
            normalized = normalize_ticker(raw)
            if normalized:
                tickers_by_symbol[normalized["symbol"]] = normalized
    except Exception as exc:
        # Kline data is sufficient to detect TP/SL; a ticker outage must not
        # disable tracking for otherwise available symbols.
        print(f"TRACK TICKER UNAVAILABLE | {type(exc).__name__}: {exc}")
    try:
        tracked_events = check_tracked(state, client, tickers_by_symbol, send_with_retry)
    except Exception as exc:
        print(f"TRACKING ERROR | {type(exc).__name__}: {exc}")
    save_state(state)
    print(f"TRACKER COMPLETE | live={len(live_signals(state))} events={tracked_events}")
    return tracked_events


REJECT_LABELS_FA = {
    "composite_rejected": "اجماع اندیکاتورها کافی نبود",
    "consensus_rejected": "اجماع روند به ۶۰٪ نرسید",
    "trend_rejected": "فیلتر روند",
    "trend_alignment_rejected": "روند ۴H و ۱H هم‌جهت نبود",
    "entry_confirmation_rejected": "تأیید قیمت/حجم ۱۵ دقیقه کافی نبود",
    "late_entry_rejected": "ورود بیش از حد دیرهنگام بود",
    "risk_or_room_rejected": "حد ضرر یا فضای کافی تا TP1 وجود نداشت",
    "structure_rejected": "ساختار بازار تأیید نکرد",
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
    tracked_events = 0

    # Track existing signals before any discovery endpoint is called. A broken
    # contracts/ticker endpoint must never skip TP/SL checks.
    ticker_raw: list[dict[str, Any]] = []
    tickers_by_symbol: dict[str, dict[str, Any]] = {}
    ticker_error: Exception | None = None
    try:
        ticker_raw = client.get_tickers()
        for raw in ticker_raw:
            normalized = normalize_ticker(raw)
            if not normalized:
                continue
            old = tickers_by_symbol.get(normalized["symbol"])
            if old is None or (normalized.get("timestamp") or 0) >= (old.get("timestamp") or 0):
                tickers_by_symbol[normalized["symbol"]] = normalized
    except Exception as exc:
        ticker_error = exc
        print(f"SCAN TICKER ERROR | {type(exc).__name__}: {exc}")

    if config.TRACKING_ENABLED:
        try:
            tracked_events = check_tracked(state, client, tickers_by_symbol, send_with_retry)
        except Exception as exc:
            print(f"TRACKING ERROR | {type(exc).__name__}: {exc}")
        finally:
            save_state(state)

    if ticker_error is not None:
        print("SCAN SKIPPED | fresh ticker snapshot unavailable; tracking completed first")
        return 0, tracked_events, 1

    try:
        contracts_raw = client.get_contracts()
    except Exception:
        # State and tracker events have already been saved above.
        save_state(state)
        raise
    contracts, contract_reasons = eligible_contracts(contracts_raw)

    # BTC is not a signal symbol; fetch it once as the requested 10% market filter.
    btc_trend = fetch_btc_trend(client, contracts_raw) if config.BTC_FILTER_ENABLED else {
        "direction": NEUTRAL, "1h": NEUTRAL, "4h": NEUTRAL,
        "1h_change_pct": 0.0, "4h_change_pct": 0.0,
    }

    # Existing signals are handled above. Do not open fresh trades at/after
    # the configured local end-of-day cutoff.
    if daily_flat_time_reached(started):
        print("END OF DAY | new signal generation paused until next local day")
        save_state(state)
        return 0, tracked_events, 0

    # Open signals remain tracked, but they no longer pause discovery. The
    # precheck below prevents opening a duplicate position on the same symbol.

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
        if change is None:
            stats["change_missing"] += 1
            continue
        # No 24h-move gate or extreme-mover preference: regular trends remain eligible.
        # Liquidity ranks the scan order; technical indicators decide signal direction.
        candidates.append((0, turnover, abs(change), symbol, ticker, contract))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    stats["candidates"] = len(candidates)
    candidates = select_candidates(candidates, state)
    native_flow_symbols = {x[3] for x in candidates[:max(0, config.NATIVE_FLOW_MAX_SYMBOLS_PER_SCAN)]}
    external_flow_symbols = {x[3] for x in candidates[:max(0, config.EXTERNAL_FLOW_MAX_SYMBOLS_PER_SCAN)]} if config.EXTERNAL_FLOW_ENABLED else set()
    external_client = BinanceFuturesMarketData() if external_flow_symbols else None
    # Market context for the supporting components: median 24h change and
    # breadth of the liquid universe. Bitcoin is excluded from it.
    changes = [
        float(t["change_pct"]) for sym, t in tickers_by_symbol.items()
        if sym in contracts and t.get("change_pct") is not None
        and float(t.get("turnover_usdt") or 0.0) >= config.MIN_24H_TURNOVER_USDT
    ]
    changes.sort()
    market_context = {}
    if len(changes) >= 5:
        market_context = {
            "median_change": changes[len(changes) // 2],
            "breadth_pct": sum(1 for x in changes if x > 0) / len(changes) * 100.0,
        }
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
        f"tracked_events={tracked_events}"
    )

    signal_candidates: list[dict[str, Any]] = []
    evaluation_records: list[dict[str, Any]] = []
    def capture_evaluation(row: dict[str, Any]) -> None:
        # Keep every pipeline-approved signal with its complete indicator ballot.
        # Rejection counts remain available in the scan diagnostics.
        if row.get("accepted"):
            evaluation_records.append(row)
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
                precheck=precheck, market_context=market_context,
                symbol_intel=symbol_intel, evaluation_callback=capture_evaluation,
                btc_trend=btc_trend,
            )
            if candidate is None:
                stats[reject] = stats.get(reject, 0) + 1
                if detail:
                    print(f"{str(reject).upper()} | {symbol} {detail}")
                continue
            candidate["api_symbol"] = api_symbol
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
    signals_to_send, _ = select_ranked_options(ranked_options)
    # At most ten Telegram alerts per scan; keep the highest master scores.
    signals_to_send = signals_to_send[:config.MAX_SIGNALS_PER_SCAN]

    # The complete analysis, gates, ranking and scan cap above are unchanged.
    # Only the final delivered direction is inverted here.
    for item in signals_to_send:
        reverse_final_signal_output(item)

    selected_evaluation_ids = {str(item.get("evaluation_id") or "") for item in signals_to_send}
    for row in evaluation_records:
        row["selected"] = str(row.get("evaluation_id") or "") in selected_evaluation_ids
    # Persist every evaluated ballot and mark only the top ten approved signals
    # as selected, so the evaluation log matches actual Telegram delivery.
    evaluation_log.append_rows(evaluation_records)

    sent = 0
    batch_id = f"B{int(started * 1000)}"
    for item in signals_to_send:
        if daily_flat_time_reached(time.time()):
            print("END OF DAY | stopping signal delivery at local cutoff")
            break
        symbol, direction = item["symbol"], item["direction"]
        track_id = None
        telegram_delivered = False
        message = build_signal_message(
            symbol, item["ticker"], item["consensus"], item["metrics"], item["risk"],
            support=item.get("support"), entry_type=item.get("entry_type", "MARKET"),
            signal_reasons=item.get("signal_reasons"),
            strategy_type=item.get("strategy_type", "CONTINUATION"),
        )
        try:
            # Each scan has its own batch id. Existing positions continue to be
            # monitored while fresh, different symbols remain eligible.
            if getattr(client, "using_fallback", False):
                message += f"\nℹ️ منبع داده: {config.FALLBACK_NAME}"
            track_id = None
            if config.TRACKING_ENABLED:
                # Create the state record before delivery so the alert cannot
                # be sent without a corresponding TP/SL tracker record.
                track_id = add_tracked(
                    state, symbol, item["api_symbol"], direction, item["risk"],
                    batch_id=batch_id, entry_type=item.get("entry_type", "MARKET"),
                )
                tracked_record = state.get("tracked_signals", {}).get(track_id, {})
                message += f"\n🆔 <b>شماره سیگنال امروز: #{int(tracked_record.get('signal_no', 0)):03d}</b>"
                state["active_batch_id"] = batch_id
            send_with_retry(message)
            telegram_delivered = True
            mark_signal_sent(state, symbol, str(item.get("analysis_direction") or direction))
            if config.TRACKING_ENABLED and track_id:
                try:
                    m = item["metrics"]
                    tk = item["ticker"]
                    rk = item["risk"]
                    signal_log.add_open({
                        "id": track_id,
                        "daily_no": state.get("tracked_signals", {}).get(track_id, {}).get("signal_no", ""),
                        "trade_date": state.get("tracked_signals", {}).get(track_id, {}).get("trade_date", ""),
                        "symbol": symbol, "group": signal_log.symbol_group(symbol),
                        "evaluation_id": item.get("evaluation_id", ""),
                        "indicator_votes": item.get("indicator_votes", {}),
                        "direction": direction, "entry_type": item.get("entry_type", "MARKET"),
                        "batch_id": batch_id, "entry": rk["entry"], "sl": rk["sl"],
                        "tp1": rk.get("tp1", ""), "tp2": rk.get("tp2", ""), "tp3": rk.get("tp3", ""),
                        "risk_pct": f"{rk['risk_pct']:.3f}",
                        "votes_pct": f"{float((item.get('master_vote') or {}).get('consensus_pct', 0.0)):.1f}",
                        "quality": f"{float(item.get('quality_score', 0.0)):.1f}",
                        "triggers": "|".join(item.get("triggers") or []),
                        "atr_pct": f"{float(m.get('atr_pct', 0.0) or 0.0):.3f}",
                        "btc_1h_pct": f"{float(m.get('btc_1h_pct', 0.0) or 0.0):.3f}",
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
            if config.TRACKING_ENABLED and track_id and not telegram_delivered:
                state.get("tracked_signals", {}).pop(track_id, None)
            print(f"TELEGRAM ERROR | {symbol}: {type(exc).__name__}: {exc}")

    save_state(state)
    maybe_send_heartbeat(state, stats, sent)
    _reasons = {k: v for k, v in stats.items()
                if isinstance(v, int) and v > 0 and (str(k).endswith("_rejected") or k in ("sl_locked", "cooldown_suppressed", "corr_capped"))}
    print("REJECTIONS | " + (" ".join(f"{k}={v}" for k, v in sorted(_reasons.items(), key=lambda kv: -kv[1])) or "none"))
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
    parser.add_argument("--test-api", action="store_true", help="test configured public futures market-data endpoints")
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
