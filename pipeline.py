"""Weighted 1h/4h signal pipeline (indicator + S/R + BTC + trend)."""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import config
import indicators as ind
from analysis_engine import LONG, NEUTRAL, SHORT, atr, make_risk_levels
from council import build_support_votes, build_trend_votes, summarize_support, summarize_trend
from entry_planner import make_pullback_limit_entry, trade_cost_ratio
from professional_engine import resample_4h, _structure as _market_structure

Result = tuple[dict[str, Any] | None, str | None, str]


def _early_gate_reason(fast_now: float, htf_against: float) -> str | None:
    """Legacy helper retained for callers/tests; fast-TF gates are not active."""
    if fast_now < config.EARLY_FAST_MIN_PCT:
        return "early_rejected"
    if htf_against > config.EARLY_HTF_MAX_OPPOSE_PCT:
        return "htf_opposed_rejected"
    return None


def _quality_gate_reason(quality_score: float) -> str | None:
    """Legacy helper retained for compatibility; the active gate is master score."""
    return "quality_score_rejected" if quality_score < config.MIN_QUALITY_SCORE else None


def _completed_1h(candles: list[dict[str, float]], now: float) -> list[dict[str, float]]:
    """Drop only a currently forming 1h bar; historical test/replay bars remain intact."""
    rows = list(candles or [])
    if rows:
        try:
            last_time = float(rows[-1]["time"])
            if 0 <= now - last_time < 3600:
                return rows[:-1]
        except (KeyError, TypeError, ValueError):
            pass
    return rows


def _pivot_levels(candles: list[dict[str, float]], field: str, lookback: int) -> list[float]:
    sample = list(candles[-lookback:])
    values: list[float] = []
    for row in sample:
        try:
            value = float(row[field])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            values.append(value)
    if len(values) < 5:
        return []
    pivots: list[float] = []
    for index in range(2, len(values) - 2):
        window = values[index - 2:index + 3]
        current = values[index]
        if field == "low":
            if current <= min(window[:2]) and current < min(window[3:]):
                pivots.append(current)
        else:
            if current >= max(window[:2]) and current > max(window[3:]):
                pivots.append(current)
    return pivots


def _structure_levels(
    candles_1h: list[dict[str, float]], candles_4h: list[dict[str, float]],
    price: float, atr_value: float,
) -> tuple[float, float, int, int]:
    """Nearest meaningful support/resistance from confirmed 1h and 4h swings."""
    if price <= 0:
        return 0.0, float("inf"), 0, 0
    tol = max(atr_value * 0.30, price * 0.0015)
    supports: list[float] = []
    resistances: list[float] = []
    for rows, size in ((candles_1h, 120), (candles_4h, 70)):
        sample = rows[-size:]
        supports.extend(x for x in _pivot_levels(sample, "low", size) if x < price)
        supports.extend(x for x in _pivot_levels(sample, "high", size) if x < price)
        resistances.extend(x for x in _pivot_levels(sample, "high", size) if x > price)
        resistances.extend(x for x in _pivot_levels(sample, "low", size) if x > price)
        if sample:
            lows = [float(c["low"]) for c in sample if float(c.get("low", 0) or 0) > 0]
            highs = [float(c["high"]) for c in sample if float(c.get("high", 0) or 0) > 0]
            if lows:
                level = min(lows)
                if level < price:
                    supports.append(level)
            if highs:
                level = max(highs)
                if level > price:
                    resistances.append(level)

    support = max(supports) if supports else 0.0
    resistance = min(resistances) if resistances else float("inf")
    recent_1h = candles_1h[-120:]
    recent_4h = candles_4h[-40:]

    def touches(level: float, field: str) -> int:
        if not math.isfinite(level) or level <= 0:
            return 0
        count = 0
        for row in recent_1h:
            try:
                if abs(float(row[field]) - level) <= tol:
                    count += 1
            except (KeyError, TypeError, ValueError):
                continue
        # A 4h reaction is more informative than a single 1h touch.
        for row in recent_4h:
            try:
                if abs(float(row[field]) - level) <= tol * 1.25:
                    count += 2
            except (KeyError, TypeError, ValueError):
                continue
        return count

    support_touches = max(touches(support, "low"), touches(support, "high"))
    resistance_touches = max(touches(resistance, "high"), touches(resistance, "low"))
    return support, resistance, support_touches, resistance_touches


def _sr_quality(
    direction: str, candles_1h: list[dict[str, float]], price: float,
    atr_value: float, support: float, resistance: float,
    support_touches: int, resistance_touches: int,
) -> tuple[float, dict[str, float]]:
    """Score location, level reactions, rejection candle and available TP1 room."""
    is_long = direction == LONG
    level = support if is_long else resistance
    opposing = resistance if is_long else support
    touches = support_touches if is_long else resistance_touches
    distance = ((price - level) if is_long else (level - price)) / atr_value if (
        atr_value > 0 and math.isfinite(level) and level > 0
    ) else 99.0
    room = ((opposing - price) if is_long else (price - opposing)) / atr_value if (
        atr_value > 0 and math.isfinite(opposing) and opposing > 0
    ) else 99.0
    location_pct = max(0.0, min(100.0, (1.0 - distance / 2.2) * 100.0))
    touch_pct = max(0.0, min(100.0, touches * 18.0))
    room_pct = max(0.0, min(100.0, room / 3.0 * 100.0))

    reaction_pct = 25.0
    if candles_1h:
        last = candles_1h[-1]
        try:
            open_price = float(last["open"])
            high = float(last["high"])
            low = float(last["low"])
            close = float(last["close"])
            body = max(abs(close - open_price), price * 0.0001)
            if is_long:
                wick = min(open_price, close) - low
                if close > open_price and wick >= body * 0.75:
                    reaction_pct = 100.0
                elif close > open_price or wick >= body:
                    reaction_pct = 70.0
                elif close >= low + (high - low) * 0.60:
                    reaction_pct = 50.0
            else:
                wick = high - max(open_price, close)
                if close < open_price and wick >= body * 0.75:
                    reaction_pct = 100.0
                elif close < open_price or wick >= body:
                    reaction_pct = 70.0
                elif close <= high - (high - low) * 0.60:
                    reaction_pct = 50.0
        except (KeyError, TypeError, ValueError):
            pass

    score = 0.35 * location_pct + 0.20 * touch_pct + 0.25 * reaction_pct + 0.20 * room_pct
    details = {
        "location_pct": location_pct, "touch_pct": touch_pct,
        "reaction_pct": reaction_pct, "room_pct": room_pct,
        "support_distance_atr": distance if is_long else 0.0,
        "resistance_room_atr": room if is_long else 0.0,
        "resistance_distance_atr": distance if not is_long else 0.0,
        "support_room_atr": room if not is_long else 0.0,
        "level_touches": float(touches),
    }
    return max(0.0, min(100.0, score)), details


def classify_multi_tf_trend(candles_1h: list[dict[str, float]]) -> dict[str, Any]:
    """Classify the 1h and resampled 4h trend with EMA20/EMA50 structure."""
    candles_4h = resample_4h(candles_1h)

    def classify(rows: list[dict[str, float]]) -> str:
        if len(rows) < 52:
            return NEUTRAL
        closes = ind.closes(rows)
        fast = ind.ema_list(closes, 20)
        slow = ind.ema_list(closes, 50)
        if not fast or not slow or fast[-1] is None or slow[-1] is None:
            return NEUTRAL
        price, e20, e50 = closes[-1], float(fast[-1]), float(slow[-1])
        if price > e20 > e50:
            return LONG
        if price < e20 < e50:
            return SHORT
        return NEUTRAL

    d1 = classify(candles_1h)
    d4 = classify(candles_4h)
    direction = d1 if d1 in (LONG, SHORT) and d1 == d4 else NEUTRAL
    change_1h = ((float(candles_1h[-1]["close"]) / float(candles_1h[-49]["close"])) - 1.0) * 100.0 if len(candles_1h) >= 49 else 0.0
    change_4h = ((float(candles_4h[-1]["close"]) / float(candles_4h[-21]["close"])) - 1.0) * 100.0 if len(candles_4h) >= 21 else 0.0
    return {
        "direction": direction, "1h": d1, "4h": d4,
        "1h_change_pct": change_1h, "4h_change_pct": change_4h,
        "candles_4h": candles_4h,
    }


def _indicator_agreement(
    votes: dict[str, Any], direction: str, timeframes: tuple[str, ...] = ("1h", "4h"),
) -> tuple[float, int, float]:
    """Weighted indicator agreement; 4h context is heavier for continuation."""
    aligned_weight = total_weight = 0.0
    count = 0
    prefixes = tuple(f"{tf}:" for tf in timeframes)
    for key, vote in votes.items():
        if not isinstance(key, str) or not key.startswith(prefixes) or vote not in (LONG, SHORT, NEUTRAL):
            continue
        tf = key.split(":", 1)[0]
        weight = 1.35 if tf == "4h" else 1.0
        total_weight += weight
        count += 1
        if vote == direction:
            aligned_weight += weight
    if total_weight <= 0:
        return 0.0, count, 0.0
    return aligned_weight / total_weight * 100.0, count, total_weight


def _timeframe_agreement(votes: dict[str, Any], timeframe: str, direction: str) -> tuple[float, int]:
    """Directional vote share for one timeframe, neutral votes stay in denominator."""
    values = [v for k, v in votes.items() if isinstance(k, str)
              and k.startswith(f"{timeframe}:") and v in (LONG, SHORT, NEUTRAL)]
    return (values.count(direction) / len(values) * 100.0, len(values)) if values else (0.0, 0)


def _completed_bars(candles: list[dict[str, float]], interval_seconds: int, now: float) -> list[dict[str, float]]:
    rows = list(candles or [])
    if rows:
        try:
            if 0 <= now - float(rows[-1]["time"]) < interval_seconds:
                return rows[:-1]
        except (KeyError, TypeError, ValueError):
            pass
    return rows


def _select_setup(trend: dict[str, Any], structure_1h: dict[str, Any], structure_15m: dict[str, Any]) -> tuple[str, str, float] | None:
    """Select continuation or a structure-confirmed reversal; never guess direction."""
    d1, d4 = str(trend.get("1h") or NEUTRAL), str(trend.get("4h") or NEUTRAL)
    bos1 = str(structure_1h.get("bos") or "NONE")
    bos15 = str(structure_15m.get("bos") or "NONE")
    if d1 in (LONG, SHORT) and d1 == d4:
        return d1, "CONTINUATION", 100.0
    if d1 in (LONG, SHORT) and d4 == NEUTRAL:
        return d1, "CONTINUATION", 80.0
    if d1 in (LONG, SHORT) and d4 in (LONG, SHORT) and d1 != d4:
        expected = f"CHOCH_{d1}"
        if bos1 == expected:
            return d1, "REVERSAL", 78.0
        return None
    if d1 == NEUTRAL and d4 in (LONG, SHORT):
        shifted = LONG if bos1 in ("BOS_LONG", "CHOCH_LONG") else SHORT if bos1 in ("BOS_SHORT", "CHOCH_SHORT") else NEUTRAL
        if shifted in (LONG, SHORT) and shifted != d4:
            expected15 = f"BOS_{shifted}"
            if bos15 == expected15 or bos15 == f"CHOCH_{shifted}":
                return shifted, "REVERSAL", 72.0
    return None


def evaluate_symbol(
    symbol: str,
    ticker: dict[str, Any],
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    candles_1h: list[dict[str, float]],
    flow_data: dict[str, Any],
    oi_change: float | None,
    precheck: Callable[[str], str | None] | None = None,
    market_context: dict[str, Any] | None = None,
    symbol_intel: dict[str, Any] | None = None,
    now: float | None = None,
    evaluation_callback: Callable[[dict[str, Any]], None] | None = None,
    btc_trend: dict[str, Any] | None = None,
    **_ignored: Any,
) -> Result:
    """Return a candidate using the requested fixed 20/40/10/30 weighted model."""
    from datetime import datetime, timezone

    evaluation_time = float(now if now is not None else time.time())
    evaluation_id = f"{symbol}:{int(evaluation_time * 1000)}"
    votes: dict[str, Any] = {}
    values: dict[str, Any] = {}

    def finish(candidate: dict[str, Any] | None, rejection: str | None, detail: str,
               direction_value: str = "") -> Result:
        try:
            price = ticker.get("last_price")
            price_value = float(price) if price is not None else None
        except (TypeError, ValueError):
            price_value = None
        try:
            turnover = float(ticker.get("turnover_usdt"))
        except (TypeError, ValueError):
            turnover = None
        row = {
            "evaluation_id": evaluation_id,
            "evaluation_time_utc": datetime.fromtimestamp(evaluation_time, tz=timezone.utc).isoformat(timespec="seconds"),
            "symbol": symbol, "turnover_usdt": turnover, "price": price_value,
            "accepted": bool(candidate), "selected": False,
            "direction": direction_value or (candidate or {}).get("direction", ""),
            "rejection_reason": rejection or "", "detail": detail or "",
            "weighted_long_pct": values.get("indicator_long_pct", ""),
            "weighted_short_pct": values.get("indicator_short_pct", ""),
            "trend_pct": values.get("master_score", ""),
            "quality_score": values.get("master_score", ""),
            "trade_status": "", "trade_result": "", "gross_r": "", "net_r": "",
            "indicator_votes": dict(votes),
            "weighted_components": dict(values.get("components", {})),
        }
        if evaluation_callback is not None:
            try:
                evaluation_callback(row)
            except Exception as exc:
                print(f"EVALUATION LOG CALLBACK ERROR | {symbol}: {type(exc).__name__}: {exc}")
        if candidate is not None:
            candidate["evaluation_id"] = evaluation_id
        return candidate, rejection, detail

    if config.is_excluded_symbol(symbol):
        return finish(None, "excluded_symbol", "")
    try:
        turnover_value = float(ticker.get("turnover_usdt"))
    except (TypeError, ValueError):
        return finish(None, "turnover_missing", "")
    if turnover_value < config.MIN_24H_TURNOVER_USDT:
        return finish(None, "below_turnover", "")

    try:
        live_price = float(ticker.get("last_price"))
    except (TypeError, ValueError):
        live_price = 0.0
    if not math.isfinite(live_price) or live_price <= 0:
        return finish(None, "invalid_price", "")

    c1h = _completed_1h(candles_1h, evaluation_time)
    c4h = resample_4h(c1h)
    if len(c1h) < 60 or len(c4h) < 20:
        return finish(None, "data_rejected", f"1h={len(c1h)} 4h={len(c4h)}")

    c15 = _completed_bars(candles_15m, 900, evaluation_time)
    c5 = _completed_bars(candles_5m, 300, evaluation_time)
    if len(c15) < 40:
        return finish(None, "data_rejected", f"15m={len(c15)}")

    trend = classify_multi_tf_trend(c1h)
    structure_1h = _market_structure(c1h[-160:])
    structure_15m = _market_structure(c15[-160:])
    setup = _select_setup(trend, structure_1h, structure_15m)
    values["trend"] = trend
    if setup is None:
        return finish(None, "trend_alignment_rejected",
                      f"1h={trend.get('1h')} 4h={trend.get('4h')} 1h_structure={structure_1h.get('bos')}")
    direction, strategy_type, trend_pct = setup

    votes = build_trend_votes(c5, c15, c1h, ticker, flow_data, oi_change)
    indicator_tfs = ("1h",) if strategy_type == "REVERSAL" else ("1h", "4h")
    indicator_pct, indicator_count, indicator_weight = _indicator_agreement(votes, direction, indicator_tfs)
    if indicator_count < config.MIN_HTF_INDICATOR_VOTES:
        return finish(None, "data_rejected", f"{strategy_type} indicator votes={indicator_count}", direction)
    confirm_15m_pct, confirm_15m_count = _timeframe_agreement(votes, "15m", direction)
    last_15m = c15[-1]
    candle_confirms = (float(last_15m["close"]) > float(last_15m["open"]) if direction == LONG
                       else float(last_15m["close"]) < float(last_15m["open"]))
    min_15m_confirmation = (config.REVERSAL_MIN_15M_CONFIRMATION if strategy_type == "REVERSAL"
                            else config.MARKET_ENTRY_MIN_15M_CONFIRMATION)
    market_confirmed = confirm_15m_count > 0 and candle_confirms and confirm_15m_pct >= min_15m_confirmation
    if strategy_type == "REVERSAL" and not market_confirmed:
        return finish(None, "entry_confirmation_rejected",
                      f"reversal 15m confirmation={confirm_15m_pct:.1f}% candle={candle_confirms}", direction)

    atr_1h = atr(c1h)
    if atr_1h is None or not math.isfinite(atr_1h) or atr_1h <= 0:
        return finish(None, "volatility_rejected", "1h ATR unavailable", direction)
    atr_pct = atr_1h / live_price * 100.0
    closes_1h = ind.closes(c1h)
    rsi_1h = ind.rsi_list(closes_1h)[-1]  # info only, no filter

    support, resistance, support_touches, resistance_touches = _structure_levels(
        c1h, c4h, live_price, atr_1h
    )
    sr_pct, sr_detail = _sr_quality(
        direction, c1h, live_price, atr_1h, support, resistance,
        support_touches, resistance_touches,
    )

    btc = btc_trend or {"direction": NEUTRAL, "1h": NEUTRAL, "4h": NEUTRAL}
    btc_direction = str(btc.get("direction") or NEUTRAL)
    btc_pct = 100.0 if btc_direction == direction else (0.0 if btc_direction in (LONG, SHORT) else 50.0)

    components = {
        "indicators_pct": indicator_pct,
        "indicators_points": config.INDICATOR_VOTE_WEIGHT * indicator_pct / 100.0,
        "support_resistance_pct": sr_pct,
        "support_resistance_points": config.SR_VOTE_WEIGHT * sr_pct / 100.0,
        "btc_pct": btc_pct,
        "btc_points": config.BTC_VOTE_WEIGHT * btc_pct / 100.0,
        "trend_pct": trend_pct,
        "trend_points": config.TREND_VOTE_WEIGHT * trend_pct / 100.0,
    }
    master_score = sum(float(components[key]) for key in (
        "indicators_points", "support_resistance_points", "btc_points", "trend_points"
    ))
    components["total"] = master_score
    opposite_direction = SHORT if direction == LONG else LONG
    opposite_indicator_pct, _, _ = _indicator_agreement(votes, opposite_direction, indicator_tfs)
    indicator_long_pct = indicator_pct if direction == LONG else opposite_indicator_pct
    indicator_short_pct = indicator_pct if direction == SHORT else opposite_indicator_pct
    values.update({
        "indicator_long_pct": indicator_long_pct,
        "indicator_short_pct": indicator_short_pct,
        "master_score": master_score,
        "components": components,
    })
    if strategy_type == "REVERSAL":
        level_distance = (sr_detail.get("support_distance_atr", 99.0) if direction == LONG
                          else sr_detail.get("resistance_distance_atr", 99.0))
        if (sr_pct < max(65.0, config.MIN_SR_QUALITY)
                or level_distance > config.REVERSAL_MAX_LEVEL_DISTANCE_ATR
                or sr_detail.get("reaction_pct", 0.0) < 70.0):
            return finish(None, "structure_rejected",
                          f"reversal level distance={level_distance:.2f} ATR reaction={sr_detail.get('reaction_pct', 0.0):.0f}%", direction)
    if master_score < config.MIN_MASTER_SCORE:
        return finish(None, "weighted_score_rejected",
                      f"score={master_score:.1f}<{config.MIN_MASTER_SCORE:.1f}; S/R={sr_pct:.1f}", direction)

    if precheck is not None:
        reason = precheck(direction)
        if reason:
            return finish(None, reason, "", direction)

    market_risk = make_risk_levels(direction, live_price, atr_1h, support, resistance)
    options: list[dict[str, Any]] = []
    # Never chase an unconfirmed 15m candle, even when the slower vote is strong.
    if market_risk:  # 15m confirmation no longer required for CONTINUATION market entries
        options.append({"entry_type": "MARKET", "risk": market_risk,
                        "quality_adjustment": 0.0, "distance_atr": 0.0})

    # A resting alert-only pullback uses 15m levels/ATR for its entry distance,
    # while the stop continues to use the 1h ATR and higher-timeframe structure.
    atr_15m = atr(c15)
    if atr_15m:
        support_15m, resistance_15m, _, _ = _structure_levels(c15, [], live_price, atr_15m)
        limit_plan = make_pullback_limit_entry(
            direction, c15, atr_15m, support_15m, resistance_15m, live_price,
            risk_atr=atr_1h, risk_support=support, risk_resistance=resistance,
        )
    else:
        limit_plan = None
    if limit_plan:
        limit_risk = dict(limit_plan["risk"])
        gap = float(limit_plan.get("distance_atr", 0.0))
        options.append({"entry_type": "LIMIT", "risk": limit_risk,
                        "quality_adjustment": max(0.0, 2.5 - abs(gap - 0.55) * 2.0),
                        "distance_atr": gap})

    if not options:
        return finish(None, "risk_or_room_rejected", "no valid entry / insufficient room for TP1", direction)

    if symbol_intel and direction == LONG and symbol_intel.get("critical_bearish") and float(
        symbol_intel.get("official_share", 0.0) or 0.0
    ) > 0:
        return finish(None, "critical_news_risk", "official security/solvency headline", direction)

    ctx = {
        "c5": c5, "c15": c15, "c1h": c1h,
        "ticker": ticker, "flow": flow_data or {}, "oi_change": oi_change,
        "intel": symbol_intel or {}, "market": market_context or {},
        "price": live_price, "atr15": atr(c15) or atr_1h,
        "support": support, "resistance": resistance,
        "min_turnover": config.MIN_24H_TURNOVER_USDT, "now": evaluation_time,
    }
    # Contrarian output mode: keep the complete original analysis and its gates,
    # but reverse the direction only at the final signal-construction stage.
    original_direction = direction
    signal_direction = (SHORT if direction == LONG else LONG) if config.INVERT_FINAL_SIGNAL else direction

    if config.INVERT_FINAL_SIGNAL:
        reversed_options: list[dict[str, Any]] = []
        reversed_market_risk = make_risk_levels(
            signal_direction, live_price, atr_1h, support, resistance
        )
        if reversed_market_risk:
            reversed_options.append({
                "entry_type": "MARKET", "risk": reversed_market_risk,
                "quality_adjustment": 0.0, "distance_atr": 0.0,
            })

        reversed_atr_15m = atr(c15)
        if reversed_atr_15m:
            reversed_support_15m, reversed_resistance_15m, _, _ = _structure_levels(
                c15, [], live_price, reversed_atr_15m
            )
            reversed_limit = make_pullback_limit_entry(
                signal_direction, c15, reversed_atr_15m,
                reversed_support_15m, reversed_resistance_15m, live_price,
                risk_atr=atr_1h, risk_support=support, risk_resistance=resistance,
            )
            if reversed_limit:
                gap = float(reversed_limit.get("distance_atr", 0.0))
                reversed_options.append({
                    "entry_type": "LIMIT", "risk": dict(reversed_limit["risk"]),
                    "quality_adjustment": max(0.0, 2.5 - abs(gap - 0.55) * 2.0),
                    "distance_atr": gap,
                })

        if not reversed_options:
            return finish(None, "inverted_risk_or_room_rejected",
                          "no valid risk/target geometry for the opposite direction",
                          signal_direction)
        options = reversed_options
        direction = signal_direction

    support_votes = build_support_votes(ctx, signal_direction)
    support_sum = summarize_support(support_votes)

    for option in options:
        option["quality_score"] = max(0.0, min(100.0, master_score + float(option["quality_adjustment"])))
        _, cost_ratio = trade_cost_ratio(ticker, option["risk"], option["entry_type"])
        option["risk"]["cost_ratio"] = cost_ratio
    default_option = next((x for x in options if x["entry_type"] == "MARKET"), options[0])

    # Keep a legacy broad ballot for diagnostics/older integrations; it does not
    # alter the requested 1h/4h 20-40-10-30 decision.
    legacy = summarize_trend(votes, threshold=config.MIN_CONSENSUS_PCT,
                             min_voters=config.MIN_TREND_VOTERS)
    legacy_long = float(legacy.get("long_pct", 0.0))
    legacy_short = float(legacy.get("short_pct", 0.0))
    consensus = {
        "direction": signal_direction,
        "long_pct": indicator_short_pct if config.INVERT_FINAL_SIGNAL else indicator_long_pct,
        "short_pct": indicator_long_pct if config.INVERT_FINAL_SIGNAL else indicator_short_pct,
        "neutral_pct": max(0.0, 100.0 - indicator_pct),
        "valid_votes": int(legacy.get("valid", 0)),
        "total_slots": int(legacy.get("total_slots", 0)),
        "passed": True, "threshold_pct": config.MIN_MASTER_SCORE,
        "weighted_score": master_score, "master_score": master_score,
        "components": components,
    }
    metrics = {
        "atr": atr_1h, "atr_pct": atr_pct, "entry_reference": live_price,
        "market_confirmation_pct": confirm_15m_pct, "trend_pct": trend_pct,
        "strategy_type": strategy_type,
        "recent_support": support, "recent_resistance": resistance,
        "rsi_1h": float(rsi_1h) if rsi_1h is not None else float("nan"),
        "btc_1h_pct": float(btc.get("1h_change_pct", 0.0) or 0.0),
        "btc_4h_pct": float(btc.get("4h_change_pct", 0.0) or 0.0),
        **sr_detail,
    }
    reasons = [
        ("جهت سیگنال در مرحله نهایی معکوس شد" if config.INVERT_FINAL_SIGNAL
         else "جهت سیگنال مطابق تحلیل اصلی است"),
        (f"جهت تحلیل اصلی: {original_direction} · استراتژی {strategy_type}"),
        f"ساختار حمایت/مقاومت: {sr_pct:.0f}/100",
        f"رأی اندیکاتورها: {indicator_pct:.0f}% · تایید ۱۵m: {confirm_15m_pct:.0f}%",
        ("روند BTC هم‌جهت" if btc_direction == direction else
         "روند BTC مخالف" if btc_direction in (LONG, SHORT) else "روند BTC خنثی"),
    ]
    candidate = {
        "symbol": symbol, "direction": signal_direction,
        "original_direction": original_direction,
        "signal_mode": "CONTRARIAN" if config.INVERT_FINAL_SIGNAL else "STANDARD",
        "strategy_type": strategy_type, "ticker": ticker,
        "consensus": consensus, "support": support_sum, "metrics": metrics,
        "risk": default_option["risk"], "entry_type": default_option["entry_type"],
        "entry_options": options, "oi_change": oi_change,
        "quality_score": master_score,
        "master_vote": {"direction": signal_direction, "analysis_direction": original_direction, "passed": True,
                        "consensus_pct": master_score, "components": components},
        "triggers": [f"weighted_1h_4h_{strategy_type.lower()}"], "signal_reasons": reasons,
        "weighted_score": round(master_score, 1),
        "indicator_votes": dict(votes), "symbol_intel": symbol_intel or {},
        "market_context": market_context or {}, "btc_trend": btc,
        "trend": trend,
    }
    return finish(candidate, None, "", direction)
