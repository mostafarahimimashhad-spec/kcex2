"""Trend-first signal pipeline: 4h regime, 1h agreement, 15m trigger/volume."""
from __future__ import annotations

import math
from typing import Any, Callable

import config
from analysis_engine import LONG, NEUTRAL, SHORT, atr, make_risk_levels
from vote_engine import build_equal_votes, summarize_votes
from entry_planner import make_pullback_limit_entry, trade_cost_ratio
from trend_filters import aligned_trend

NON_CRYPTO_NO_BTC_FILTER = {
    "BTCUSDT", "XAUUSDT", "XAUTUSDT", "PAXGUSDT", "XAGUSDT",
    "COPPERUSDT", "NATGASUSDT",
}

Result = tuple[dict[str, Any] | None, str | None, str]


def _nearest_fallback_levels(candles: list[dict[str, float]], price: float) -> tuple[float, float]:
    sample = candles[-80:]
    supports = [float(c["low"]) for c in sample if 0 < float(c["low"]) < price]
    resistances = [float(c["high"]) for c in sample if float(c["high"]) > price]
    return (max(supports) if supports else 0.0,
            min(resistances) if resistances else float("inf"))


def _confirm_15m(direction: str, candles: list[dict[str, float]]) -> tuple[bool, float, list[str]]:
    """Require a directional 15m close through a recent range with strong volume."""
    if len(candles) < 30:
        return False, 0.0, []
    last = candles[-1]
    previous_window = candles[-4:-1]
    if len(previous_window) != 3:
        return False, 0.0, []
    prior_high = max(float(c["high"]) for c in previous_window)
    prior_low = min(float(c["low"]) for c in previous_window)
    previous_volumes = [max(0.0, float(c.get("volume", 0.0))) for c in candles[-21:-1]]
    average_volume = sum(previous_volumes) / len(previous_volumes) if previous_volumes else 0.0
    current_volume = max(0.0, float(last.get("volume", 0.0)))
    volume_ratio = current_volume / average_volume if average_volume > 0 else 0.0
    candle_range = max(0.0, float(last["high"]) - float(last["low"]))
    close_location = (float(last["close"]) - float(last["low"])) / candle_range if candle_range > 0 else 0.5

    if direction == LONG:
        price_confirmed = (
            float(last["close"]) > float(last["open"])
            and float(last["close"]) > prior_high
            and close_location >= 0.65
        )
    else:
        price_confirmed = (
            float(last["close"]) < float(last["open"])
            and float(last["close"]) < prior_low
            and close_location <= 0.35
        )
    volume_confirmed = volume_ratio >= config.MIN_15M_VOLUME_RATIO
    triggers = []
    if price_confirmed:
        triggers.append("break_15m")
    if volume_confirmed:
        triggers.append("volume_confirm_15m")
    return price_confirmed and volume_confirmed, volume_ratio, triggers


def _quality_score(direction: str, trend: dict[str, Any], volume_ratio: float,
                   turnover: float, risk: dict[str, float], btc_penalty: float,
                   flow_data: dict[str, Any] | None = None,
                   market_context: dict[str, Any] | None = None) -> float:
    """Rank only aligned trend, confirmed volume, liquidity and target room."""
    trend4 = max(0.0, min(100.0, float(trend.get("4h_strength", 0.0))))
    trend1 = max(0.0, min(100.0, float(trend.get("1h_strength", 0.0))))
    volume_score = max(0.0, min(100.0, volume_ratio / 1.60 * 100.0))
    if turnover > 0 and config.MIN_24H_TURNOVER_USDT > 0:
        liquidity_score = max(0.0, min(100.0,
            50.0 + 15.0 * math.log10(max(1.0, turnover / config.MIN_24H_TURNOVER_USDT))))
    else:
        liquidity_score = 0.0
    room_r = float(risk.get("tp3_room_r", risk.get("tp1_room_r", 0.0)) or 0.0)
    room_score = max(0.0, min(100.0, room_r / max(1.0, config.TP_R_MULTIPLIERS[2]) * 100.0))
    score = (
        30.0
        + trend4 * 0.22
        + trend1 * 0.18
        + volume_score * 0.25
        + liquidity_score * 0.15
        + room_score * 0.20
    )

    # BTC is contextual only: opposing conditions lower rank but never veto an
    # otherwise valid, independently confirmed symbol trend.
    score -= max(0.0, btc_penalty)
    flow = flow_data or {}
    cvd = flow.get("cvd_ratio")
    try:
        if cvd is not None:
            cvd_value = float(cvd)
            aligned = cvd_value >= 0.55 if direction == LONG else cvd_value <= 0.45
            if aligned:
                score += 2.0
            elif abs(cvd_value - 0.5) >= 0.20:
                score -= 2.0
    except (TypeError, ValueError):
        pass

    context = market_context or {}
    regime = str(context.get("regime", "")).upper()
    if (direction == LONG and regime == "RISK_ON") or (direction == SHORT and regime == "RISK_OFF"):
        score += 1.5
    return max(0.0, min(100.0, score))


def evaluate_symbol(
    symbol: str,
    ticker: dict[str, Any],
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    candles_1h: list[dict[str, float]],
    flow_data: dict[str, Any],
    oi_change: float | None,
    block_long: bool = False,
    block_short: bool = False,
    precheck: Callable[[str], str | None] | None = None,
    btc_c1h: list[dict[str, float]] | None = None,
    apply_trend_gates: bool = True,
    market_context: dict[str, Any] | None = None,
    symbol_intel: dict[str, Any] | None = None,
) -> Result:
    """Return a qualified candidate or a single rejection reason.

    Indicator ballots and SMC/market-structure reversal votes do not determine
    direction. 4h sets the direction, 1h must agree, and 15m price+volume
    confirmation times the entry. 5m data is retained for API compatibility.
    """
    del apply_trend_gates
    turnover = ticker.get("turnover_usdt")
    try:
        turnover_value = float(turnover)
    except (TypeError, ValueError):
        return None, "turnover_missing", ""
    if turnover_value < config.MIN_24H_TURNOVER_USDT:
        return None, "below_turnover", ""

    trend = aligned_trend(candles_1h)
    direction = str(trend.get("direction", NEUTRAL))
    if direction not in (LONG, SHORT):
        return None, "trend_alignment_rejected", f"4h={trend.get('4h')} 1h={trend.get('1h')}"

    if precheck is not None:
        reason = precheck(direction)
        if reason:
            return None, reason, ""

    confirmed, volume_ratio, triggers = _confirm_15m(direction, candles_15m)
    if not confirmed:
        return None, "entry_confirmation_rejected", f"15m_volume_ratio={volume_ratio:.2f}"

    # Equal-weight consensus: every available one of the 100 slots gets one
    # vote; unavailable feeds are excluded, computable neutral signals count.
    votes = build_equal_votes(candles_5m, candles_15m, candles_1h, ticker, flow_data, oi_change)
    consensus = summarize_votes(votes, threshold=float(getattr(config, "MIN_CONSENSUS_PCT", 70.0)))
    if not consensus["passed"] or consensus["direction"] != direction:
        return None, "consensus_rejected", (
            f"long={consensus['long_pct']:.1f}% short={consensus['short_pct']:.1f}% "
            f"neutral={consensus['neutral_pct']:.1f}% valid={consensus['valid_votes']}"
        )

    live_price = ticker.get("last_price")
    try:
        live_price = float(live_price)
    except (TypeError, ValueError):
        live_price = float(candles_15m[-1]["close"]) if candles_15m else 0.0
    if live_price <= 0 or not math.isfinite(live_price):
        return None, "invalid_price", ""

    atr_15m = atr(candles_15m)
    if atr_15m is None or not math.isfinite(atr_15m) or atr_15m <= 0:
        return None, "volatility_rejected", "15m ATR unavailable"
    atr_pct = atr_15m / live_price * 100.0
    if atr_pct <= 0 or atr_pct > config.MAX_ATR_PCT:
        return None, "volatility_rejected", ""

    # Nearest simple candle levels are used only for stop placement / target
    # room. No indicator vote, SMC pattern, or market-structure detector picks
    # the trade direction.
    support, resistance = _nearest_fallback_levels(candles_15m[:-1], live_price)

    last_close = float(candles_15m[-1]["close"])
    extension_atr = abs(live_price - last_close) / atr_15m
    if extension_atr > 0.60:
        return None, "late_entry_rejected", f"live_extension={extension_atr:.2f} ATR"
    last_range = float(candles_15m[-1]["high"]) - float(candles_15m[-1]["low"])
    if last_range > 2.5 * atr_15m:
        return None, "spike_rejected", "15m candle range exceeds 2.5 ATR"

    options: list[dict[str, Any]] = []
    market_risk = make_risk_levels(direction, live_price, atr_15m, support, resistance)
    if market_risk:
        _, cost_ratio = trade_cost_ratio(ticker, market_risk)
        if cost_ratio <= config.MAX_COST_RISK_RATIO:
            options.append({
                "entry_type": "MARKET", "risk": market_risk,
                "quality_adjustment": 0.0, "distance_atr": 0.0,
            })

    limit_plan = make_pullback_limit_entry(
        direction, candles_15m, atr_15m, support, resistance, live_price
    )
    if limit_plan:
        limit_risk = dict(limit_plan["risk"])
        _, limit_cost_ratio = trade_cost_ratio(ticker, limit_risk)
        if limit_cost_ratio <= config.MAX_COST_RISK_RATIO:
            # A modest preference for a nearby retest, never enough to outweigh
            # materially weaker trend/volume/liquidity quality.
            gap = float(limit_plan.get("distance_atr", 0.0))
            options.append({
                "entry_type": "LIMIT", "risk": limit_risk,
                "quality_adjustment": max(0.0, 2.5 - abs(gap - 0.55) * 2.0),
                "distance_atr": gap,
            })

    if not options:
        return None, "risk_or_room_rejected", "no valid entry with room for TP3"

    btc_penalty = 0.0
    if symbol not in NON_CRYPTO_NO_BTC_FILTER and btc_c1h:
        btc_trend = aligned_trend(btc_c1h)
        if btc_trend.get("direction") in (LONG, SHORT) and btc_trend["direction"] != direction:
            btc_penalty += config.BTC_FILTER_SOFT_PENALTY
    if (direction == LONG and block_long) or (direction == SHORT and block_short):
        btc_penalty += config.BTC_FILTER_SOFT_PENALTY * 0.5

    base_risk = market_risk or options[0]["risk"]
    quality_score = _quality_score(
        direction, trend, volume_ratio, turnover_value, base_risk,
        btc_penalty, flow_data, market_context,
    )
    if symbol_intel and direction == LONG and symbol_intel.get("critical_bearish") and float(
        symbol_intel.get("official_share", 0.0) or 0.0
    ) > 0:
        return None, "critical_news_risk", "official security/solvency headline"
    if quality_score < config.MIN_QUALITY_SCORE:
        return None, "quality_score_rejected", f"quality={quality_score:.1f} < {config.MIN_QUALITY_SCORE:.1f}"

    for option in options:
        option["quality_score"] = max(0.0, min(100.0, quality_score + float(option["quality_adjustment"])))
        _, cost_ratio = trade_cost_ratio(ticker, option["risk"])
        option["risk"]["cost_ratio"] = cost_ratio

    # Keep a market-first compatibility risk for the historic backtest API.
    default_option = next((x for x in options if x["entry_type"] == "MARKET"), options[0])
    professional = {
        "direction": direction,
        "bias": 0.75 if direction == LONG else -0.75,
        "confidence": quality_score,
        "coverage_pct": 100.0,
        "groups": {}, "features": {},
        "evidence": [
            f"روند قیمت ۴H: {'صعودی' if trend['4h'] == LONG else 'نزولی'}",
            f"تأیید روند قیمت ۱H: {'صعودی' if trend['1h'] == LONG else 'نزولی'}",
            f"تأیید شکست و حجم ۱۵m: {volume_ratio:.2f} برابر میانگین",
        ],
    }
    decision = {"direction": direction, "confidence": quality_score, "disagreement": False}
    master_vote = {"direction": direction, "passed": True, "consensus_pct": consensus["long_pct"] if direction == LONG else consensus["short_pct"],
                   "coverage_pct": consensus["coverage_pct"]}
    metrics = {
        "atr": atr_15m, "atr_pct": atr_pct, "entry_reference": live_price,
        "recent_support": support, "recent_resistance": resistance,
        "volume_ratio": volume_ratio, "extension_atr": extension_atr,
        "trend_4h_match": 1.0, "trend_1h_match": 1.0,
        "btc_penalty": btc_penalty,
    }
    return {
        "symbol": symbol, "direction": direction, "ticker": ticker,
        "consensus": consensus, "votes": votes, "metrics": metrics,
        "risk": default_option["risk"], "entry_type": default_option["entry_type"],
        "entry_options": options,
        "oi_change": None, "priority": "روند هم‌جهت ۴H/۱H · تأیید حجم ۱۵m",
        "professional": professional, "decision": decision,
        "quality_score": quality_score, "master_vote": master_vote,
        "triggers": triggers, "symbol_intel": symbol_intel or {},
        "market_context": market_context or {}, "trend": {
            "4h": trend["4h"] == direction, "1h": trend["1h"] == direction,
            "btc": btc_penalty == 0.0,
        },
    }, None, ""
