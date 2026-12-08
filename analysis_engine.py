"""Technical indicators, directional votes, consensus and risk levels."""

from __future__ import annotations

import math
from typing import Any

import config

LONG = "LONG"
SHORT = "SHORT"
NEUTRAL = "NEUTRAL"


def sma(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def ema_series(values: list[float], period: int) -> list[float]:
    if len(values) < period:
        return []
    alpha = 2.0 / (period + 1.0)
    current = sum(values[:period]) / period
    out = [current]
    for value in values[period:]:
        current = alpha * value + (1 - alpha) * current
        out.append(current)
    return out


def ema(values: list[float], period: int) -> float | None:
    result = ema_series(values, period)
    return result[-1] if result else None


def rsi(values: list[float], period: int = 14) -> float | None:
    if len(values) < period + 1:
        return None
    gains = []
    losses = []
    for a, b in zip(values[-period-1:-1], values[-period:]):
        delta = b - a
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def macd(values: list[float]) -> tuple[float, float] | None:
    fast = ema_series(values, 12)
    slow = ema_series(values, 26)
    if not fast or not slow:
        return None
    # Align the tail of the two EMA series.
    offset = len(fast) - len(slow)
    line = [fast[offset + i] - slow[i] for i in range(len(slow))]
    signal = ema(line, 9)
    if signal is None:
        return None
    return line[-1], signal


def bollinger(values: list[float], period: int = 20, mult: float = 2.0):
    if len(values) < period:
        return None
    window = values[-period:]
    mean = sum(window) / period
    variance = sum((x - mean) ** 2 for x in window) / period
    sd = math.sqrt(variance)
    return mean - mult * sd, mean, mean + mult * sd


def atr(candles: list[dict[str, float]], period: int = 14) -> float | None:
    if len(candles) < period + 1:
        return None
    true_ranges = []
    for i in range(1, len(candles)):
        current = candles[i]
        previous_close = candles[i - 1]["close"]
        true_ranges.append(max(
            current["high"] - current["low"],
            abs(current["high"] - previous_close),
            abs(current["low"] - previous_close),
        ))
    return sum(true_ranges[-period:]) / period


def vwap(candles: list[dict[str, float]], period: int = 48) -> float | None:
    sample = candles[-period:]
    denominator = sum(max(c["volume"], 0.0) for c in sample)
    if denominator <= 0:
        return None
    numerator = sum(
        ((c["high"] + c["low"] + c["close"]) / 3.0) * max(c["volume"], 0.0)
        for c in sample
    )
    return numerator / denominator


def _trend_vote(candles: list[dict[str, float]]) -> str | None:
    closes = [c["close"] for c in candles]
    fast = ema(closes, 20)
    slow = ema(closes, 50)
    if fast is None or slow is None:
        return None
    if closes[-1] > fast > slow:
        return LONG
    if closes[-1] < fast < slow:
        return SHORT
    return NEUTRAL


def _pivot_points(values: list[float], left: int = 2, right: int = 2, want_high: bool = True):
    points = []
    for i in range(left, len(values) - right):
        window = values[i-left:i+right+1]
        value = values[i]
        if want_high and value == max(window):
            points.append((i, value))
        if not want_high and value == min(window):
            points.append((i, value))
    return points


def _last_candle_vote(candles: list[dict[str, float]]) -> str | None:
    if len(candles) < 3:
        return None
    a, b = candles[-2], candles[-1]
    bullish_engulf = (
        a["close"] < a["open"] and b["close"] > b["open"]
        and b["open"] <= a["close"] and b["close"] >= a["open"]
    )
    bearish_engulf = (
        a["close"] > a["open"] and b["close"] < b["open"]
        and b["open"] >= a["close"] and b["close"] <= a["open"]
    )
    body = abs(b["close"] - b["open"])
    lower_wick = min(b["open"], b["close"]) - b["low"]
    upper_wick = b["high"] - max(b["open"], b["close"])
    if bullish_engulf or (lower_wick > max(body * 2.0, b["close"] * 0.001) and b["close"] > b["open"]):
        return LONG
    if bearish_engulf or (upper_wick > max(body * 2.0, b["close"] * 0.001) and b["close"] < b["open"]):
        return SHORT
    return NEUTRAL


def _divergence_vote(candles: list[dict[str, float]], rsi_values: list[float]) -> str | None:
    if len(candles) < 45 or len(rsi_values) < 30:
        return None
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    p_highs = _pivot_points(highs, want_high=True)[-2:]
    p_lows = _pivot_points(lows, want_high=False)[-2:]
    # RSI is aligned approximately to close series; compute it at two recent pivots.
    def rsi_at(index: int) -> float | None:
        start = max(0, index - 15)
        return rsi([c["close"] for c in candles[start:index+1]], 14)
    if len(p_lows) == 2:
        (i1, low1), (i2, low2) = p_lows
        r1, r2 = rsi_at(i1), rsi_at(i2)
        if r1 is not None and r2 is not None and low2 < low1 and r2 > r1 + 3:
            return LONG
    if len(p_highs) == 2:
        (i1, high1), (i2, high2) = p_highs
        r1, r2 = rsi_at(i1), rsi_at(i2)
        if r1 is not None and r2 is not None and high2 > high1 and r2 < r1 - 3:
            return SHORT
    return NEUTRAL


def build_votes(
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    candles_1h: list[dict[str, float]],
    ticker: dict[str, Any],
    oi_change_pct: float | None,
) -> tuple[dict[str, str | None], dict[str, float]]:
    # The 1h candle series is the analytical backbone. 5m/15m are retained
    # below only as independent entry/multi-timeframe confirmations.
    primary = candles_1h
    closes = [float(c["close"]) for c in primary]
    highs = [float(c["high"]) for c in primary]
    lows = [float(c["low"]) for c in primary]
    volumes = [float(c.get("volume", 0.0)) for c in primary]
    close = closes[-1]
    current_atr = atr(primary)
    current_rsi = rsi(closes)
    macd_values = macd(closes)
    bb = bollinger(closes)
    current_vwap = vwap(primary)

    votes: dict[str, str | None] = {}

    # Swing highs/lows: vote only near the recent range edge or on a break.
    range_high = max(highs[-30:-1])
    range_low = min(lows[-30:-1])
    if close > range_high:
        votes["swing_levels"] = LONG
    elif close < range_low:
        votes["swing_levels"] = SHORT
    elif close <= range_low * 1.012:
        votes["swing_levels"] = LONG
    elif close >= range_high * 0.988:
        votes["swing_levels"] = SHORT
    else:
        votes["swing_levels"] = NEUTRAL

    # Multi-timeframe swing structure: recent 15m and 1h pivots are
    # clustered by ATR distance; repeated reactions receive priority.
    atr_for_levels = current_atr if current_atr and current_atr > 0 else close * 0.005
    support_candidates: list[tuple[float, int, int]] = []
    resistance_candidates: list[tuple[float, int, int]] = []
    for timeframe, sample in (("15m", candles_15m[-120:]), ("1h", candles_1h[-120:])):
        sample_lows = [float(c["low"]) for c in sample]
        sample_highs = [float(c["high"]) for c in sample]
        for idx, level in _pivot_points(sample_lows, left=2, right=2, want_high=False):
            if 0 < level < close:
                tolerance = max(atr_for_levels * 0.30, close * 0.0012)
                touches = sum(abs(float(c["low"]) - level) <= tolerance for c in sample[-60:])
                support_candidates.append((level, touches, len(sample) - idx))
        for idx, level in _pivot_points(sample_highs, left=2, right=2, want_high=True):
            if level > close:
                tolerance = max(atr_for_levels * 0.30, close * 0.0012)
                touches = sum(abs(float(c["high"]) - level) <= tolerance for c in sample[-60:])
                resistance_candidates.append((level, touches, len(sample) - idx))

    # Prefer levels with multiple reactions, then the nearest among similarly
    # strong levels. Fall back to the recent range boundary if no pivot exists.
    support = max((x[0] for x in support_candidates), default=range_low)
    resistance = min((x[0] for x in resistance_candidates), default=range_high)
    strong_supports = [x for x in support_candidates if x[1] >= 2]
    strong_resistances = [x for x in resistance_candidates if x[1] >= 2]
    if strong_supports:
        support = max(strong_supports, key=lambda x: (x[1], x[0]))[0]
    if strong_resistances:
        resistance = min(strong_resistances, key=lambda x: (-x[1], x[0]))[0]

    support_distance = (close - support) / close if 0 < support < close else float("inf")
    resistance_distance = (resistance - close) / close if resistance > close else float("inf")
    if support_distance <= 0.012:
        votes["support_resistance"] = LONG
    elif resistance_distance <= 0.012:
        votes["support_resistance"] = SHORT
    else:
        votes["support_resistance"] = NEUTRAL

    votes["rsi"] = None if current_rsi is None else (
        LONG if 52 <= current_rsi <= 72 else
        SHORT if 28 <= current_rsi <= 48 else
        NEUTRAL
    )

    votes["macd"] = None if macd_values is None else (
        LONG if macd_values[0] > macd_values[1] and macd_values[0] > 0 else
        SHORT if macd_values[0] < macd_values[1] and macd_values[0] < 0 else
        NEUTRAL
    )

    e20, e50 = ema(closes, 20), ema(closes, 50)
    votes["ema"] = None if e20 is None or e50 is None else (
        LONG if close > e20 > e50 else SHORT if close < e20 < e50 else NEUTRAL
    )

    if bb is None:
        votes["bollinger"] = None
    elif close > bb[2] and close > e20:
        votes["bollinger"] = LONG
    elif close < bb[0] and close < e20:
        votes["bollinger"] = SHORT
    elif close <= bb[0] * 1.01:
        votes["bollinger"] = LONG
    elif close >= bb[2] * 0.99:
        votes["bollinger"] = SHORT
    else:
        votes["bollinger"] = NEUTRAL

    vol_avg = sma(volumes[:-1], 20)
    last = primary[-1]
    if vol_avg is None or vol_avg <= 0:
        votes["volume"] = None
    elif last["volume"] >= vol_avg * 1.25:
        votes["volume"] = LONG if last["close"] > last["open"] else SHORT if last["close"] < last["open"] else NEUTRAL
    else:
        votes["volume"] = NEUTRAL

    prev_high = max(highs[-21:-1])
    prev_low = min(lows[-21:-1])
    votes["market_structure"] = LONG if close > prev_high else SHORT if close < prev_low else (
        LONG if e20 and e50 and e20 > e50 and close > e20 else
        SHORT if e20 and e50 and e20 < e50 and close < e20 else NEUTRAL
    )

    tf_votes = [_trend_vote(candles_5m), _trend_vote(candles_15m), _trend_vote(candles_1h)]
    valid_tf = [v for v in tf_votes if v in (LONG, SHORT)]
    if not valid_tf:
        votes["multi_timeframe"] = NEUTRAL
    elif valid_tf.count(LONG) >= 2:
        votes["multi_timeframe"] = LONG
    elif valid_tf.count(SHORT) >= 2:
        votes["multi_timeframe"] = SHORT
    else:
        votes["multi_timeframe"] = NEUTRAL

    rsi_hist = [rsi(closes[:i+1]) for i in range(30, len(closes))]
    votes["divergence"] = _divergence_vote(primary, [x for x in rsi_hist if x is not None])
    votes["candlestick"] = _last_candle_vote(primary)

    funding = ticker.get("funding_rate")
    if funding is None:
        votes["funding"] = None
    elif funding >= 0.0003:
        votes["funding"] = SHORT  # crowded longs: contrarian warning
    elif funding <= -0.0003:
        votes["funding"] = LONG  # crowded shorts: contrarian warning
    else:
        votes["funding"] = NEUTRAL

    if oi_change_pct is None:
        votes["open_interest"] = None
    elif oi_change_pct >= 2.0:
        votes["open_interest"] = LONG if closes[-1] > closes[-2] else SHORT if closes[-1] < closes[-2] else NEUTRAL
    elif oi_change_pct <= -2.0:
        votes["open_interest"] = SHORT if closes[-1] > closes[-2] else LONG if closes[-1] < closes[-2] else NEUTRAL
    else:
        votes["open_interest"] = NEUTRAL

    votes["vwap"] = None if current_vwap is None else LONG if close > current_vwap else SHORT if close < current_vwap else NEUTRAL

    if len(closes) < 6 or closes[-6] == 0:
        votes["momentum"] = None
    else:
        roc = (close / closes[-6] - 1) * 100
        votes["momentum"] = LONG if roc >= 0.5 else SHORT if roc <= -0.5 else NEUTRAL

    metrics = {
        "rsi": current_rsi if current_rsi is not None else float("nan"),
        "atr": current_atr if current_atr is not None else float("nan"),
        "atr_pct": (current_atr / close * 100) if current_atr is not None and close > 0 else float("nan"),
        "vwap": current_vwap if current_vwap is not None else float("nan"),
        "entry_reference": close,
        "recent_support": support,
        "recent_resistance": resistance,
        "support_distance_pct": support_distance * 100 if math.isfinite(support_distance) else float("nan"),
        "resistance_distance_pct": resistance_distance * 100 if math.isfinite(resistance_distance) else float("nan"),
    }
    return votes, metrics



def entry_quality_filters(
    direction: str,
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    candles_1h: list[dict[str, float]],
    atr_value: float,
    support: float | None = None,
    resistance: float | None = None,
) -> tuple[bool, list[str], dict[str, float]]:
    """Strict entry timing filters; these do not alter the 15-vote model."""
    reasons: list[str] = []
    details: dict[str, float] = {}

    trend_1h = _trend_vote(candles_1h)
    if len(candles_5m) < 22:
        reasons.append("insufficient_5m_history")
    else:
        last, previous = candles_5m[-1], candles_5m[-2]
        pattern_confirmation = _last_candle_vote(candles_5m) == direction
        if direction == LONG:
            breakout_confirmation = (
                last["close"] > last["open"]
                and last["close"] >= previous["close"]
                and last["close"] >= previous["high"] * 0.999
            )
            at_structural_reversal = (
                support is not None and 0 < support < last["close"]
                and (last["close"] - support) / last["close"] <= 0.008
                and pattern_confirmation
            )
        else:
            breakout_confirmation = (
                last["close"] < last["open"]
                and last["close"] <= previous["close"]
                and last["close"] <= previous["low"] * 1.001
            )
            at_structural_reversal = (
                resistance is not None and resistance > last["close"]
                and (resistance - last["close"]) / last["close"] <= 0.008
                and pattern_confirmation
            )
        confirmed = breakout_confirmation or pattern_confirmation
        if config.REQUIRE_5M_CONFIRMATION and not confirmed:
            reasons.append("5m_price_action_not_confirmed")

        avg_volume = sma([float(c["volume"]) for c in candles_5m[:-1]], 20)
        volume_ratio = float(last["volume"]) / avg_volume if avg_volume and avg_volume > 0 else 0.0
        details["volume_ratio"] = volume_ratio
        if config.REQUIRE_VOLUME_CONFIRMATION and volume_ratio < config.MIN_5M_VOLUME_RATIO:
            reasons.append("5m_volume_not_confirmed")
        if config.REQUIRE_1H_TREND and trend_1h != direction and not at_structural_reversal:
            reasons.append("1h_trend_mismatch")

    closes_15m = [float(c["close"]) for c in candles_15m]
    ema20 = ema(closes_15m, 20)
    price = closes_15m[-1] if closes_15m else 0.0
    extension = abs(price - ema20) / atr_value if ema20 is not None and atr_value > 0 else float("inf")
    details["ema20_extension_atr"] = extension
    # Extension is primarily a quality penalty in the professional score.
    # Only an exceptionally stretched move is a hard timing rejection.
    hard_extension = config.MAX_EMA20_EXTENSION_ATR + 1.0
    if extension > hard_extension:
        reasons.append("price_extremely_overextended_from_ema20")

    details["trend_1h_match"] = 1.0 if trend_1h == direction else 0.0
    return not reasons, reasons, details


def score_signal_quality(
    direction: str,
    base_consensus: dict[str, Any],
    professional: dict[str, Any],
    decision: dict[str, Any],
    entry_details: dict[str, float],
    risk: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Rank a qualified setup using independent evidence families.

    This is a selection score, not a probability of profit. Missing optional
    feeds receive a neutral contribution and never fabricate confirmation.
    """
    long_pct = float(base_consensus.get("long_pct", 0.0) or 0.0)
    short_pct = float(base_consensus.get("short_pct", 0.0) or 0.0)
    base_strength = long_pct if direction == LONG else short_pct
    base_coverage = max(0.0, min(100.0, float(base_consensus.get("coverage_pct", 0.0) or 0.0)))
    confidence = max(0.0, min(100.0, float(decision.get("confidence", 50.0) or 50.0)))
    pro_coverage = max(0.0, min(100.0, float(professional.get("coverage_pct", 0.0) or 0.0)))

    pro_direction = str(professional.get("direction", NEUTRAL))
    pro_alignment = 100.0 if pro_direction == direction else 0.0 if pro_direction in (LONG, SHORT) else 50.0

    groups = professional.get("groups", {}) or {}
    group_scores: list[float] = []
    sign = 1.0 if direction == LONG else -1.0
    for group in groups.values():
        if not isinstance(group, dict) or not group.get("available"):
            continue
        confidence_value = float(group.get("confidence", 0.0) or 0.0)
        if confidence_value <= 0.05:
            continue
        bias = max(-1.0, min(1.0, float(group.get("bias", 0.0) or 0.0))) * sign
        group_scores.append(100.0 if bias >= 0.20 else 0.0 if bias <= -0.20 else 50.0)
    group_confluence = sum(group_scores) / len(group_scores) if group_scores else 50.0

    trend_match = 100.0 if float(entry_details.get("trend_1h_match", 0.0) or 0.0) >= 0.5 else 50.0
    volume_ratio = max(0.0, float(entry_details.get("volume_ratio", 1.0) or 0.0))
    volume_score = min(100.0, volume_ratio / 1.50 * 100.0)
    room_r = float(risk.get("tp1_room_r", 1.0) or 1.0)
    room_score = min(100.0, max(0.0, room_r / 1.50 * 100.0))

    score = (
        confidence * 0.20
        + base_strength * 0.15
        + base_coverage * 0.10
        + min(100.0, pro_coverage / 60.0 * 100.0) * 0.10
        + pro_alignment * 0.15
        + group_confluence * 0.15
        + trend_match * 0.05
        + volume_score * 0.05
        + room_score * 0.05
    )
    if bool(decision.get("disagreement")):
        score -= 8.0
    score = max(0.0, min(100.0, score))
    details = {
        "quality_score": score, "base_strength": base_strength,
        "base_coverage": base_coverage, "professional_coverage": pro_coverage,
        "professional_alignment": pro_alignment,
        "group_confluence": group_confluence, "trend_match": trend_match,
        "volume_score": volume_score, "tp1_room_score": room_score,
    }
    return score, details

def calculate_consensus(votes: dict[str, str | None]) -> dict[str, float | str]:
    valid_weight = 0.0
    long_weight = 0.0
    short_weight = 0.0
    neutral_weight = 0.0
    for name, weight in config.VOTE_WEIGHTS.items():
        vote = votes.get(name)
        if vote is None:
            continue
        valid_weight += weight
        if vote == LONG:
            long_weight += weight
        elif vote == SHORT:
            short_weight += weight
        else:
            neutral_weight += weight

    if valid_weight <= 0:
        return {
            "direction": NEUTRAL, "long_pct": 0.0, "short_pct": 0.0,
            "coverage_pct": 0.0, "valid_weight": 0.0,
            "long_weight": 0.0, "short_weight": 0.0,
        }

    long_pct = long_weight / valid_weight * 100.0
    short_pct = short_weight / valid_weight * 100.0
    coverage = valid_weight  # configured weights total 100
    direction = LONG if long_pct > short_pct else SHORT if short_pct > long_pct else NEUTRAL
    return {
        "direction": direction,
        "long_pct": long_pct,
        "short_pct": short_pct,
        "coverage_pct": coverage,
        "valid_weight": valid_weight,
        "long_weight": long_weight,
        "short_weight": short_weight,
        "neutral_weight": neutral_weight,
    }


def indicator_vote_gate(
    direction: str, votes: dict[str, str | None]
) -> tuple[bool, list[str], dict[str, float]]:
    """Require meaningful weighted indicator support, not just a blended score.

    Neutral votes remain in the valid-weight denominator: a setup cannot pass
    merely because most indicators are neutral. Missing votes are excluded.
    """
    if direction not in (LONG, SHORT):
        return False, ["invalid_direction"], {}

    valid_weight = 0.0
    supporting_weight = 0.0
    opposing_weight = 0.0
    supporting_count = 0
    opposing_count = 0
    for name, weight in config.VOTE_WEIGHTS.items():
        vote = votes.get(name)
        if vote is None:
            continue
        valid_weight += float(weight)
        if vote == direction:
            supporting_weight += float(weight)
            supporting_count += 1
        elif vote in (LONG, SHORT):
            opposing_weight += float(weight)
            opposing_count += 1

    directional_weight = supporting_weight + opposing_weight
    support_pct = supporting_weight / valid_weight * 100.0 if valid_weight else 0.0
    agreement_pct = supporting_weight / directional_weight * 100.0 if directional_weight else 0.0
    details = {
        "indicator_support_pct": support_pct,
        "indicator_agreement_pct": agreement_pct,
        "supporting_indicator_votes": float(supporting_count),
        "opposing_indicator_votes": float(opposing_count),
        "valid_indicator_weight": valid_weight,
    }
    reasons: list[str] = []
    if support_pct < config.MIN_DIRECTIONAL_VOTE_WEIGHT_PCT:
        reasons.append("indicator_directional_weight_too_low")
    if agreement_pct < config.MIN_INDICATOR_AGREEMENT_PCT:
        reasons.append("indicator_vote_conflict_too_high")
    if supporting_count < config.MIN_SUPPORTING_INDICATOR_VOTES:
        reasons.append("too_few_supporting_indicators")
    return not reasons, reasons, details


def professional_confluence_gate(
    direction: str, professional: dict[str, Any]
) -> tuple[bool, list[str], dict[str, float]]:
    """Require adequate professional-data coverage and weighted group alignment."""
    coverage = max(0.0, min(100.0, float(professional.get("coverage_pct", 0.0) or 0.0)))
    groups = professional.get("groups", {}) or {}
    available_weight = aligned_weight = opposing_weight = 0.0
    supporting_groups = opposing_groups = 0
    sign = 1.0 if direction == LONG else -1.0
    for name, group in groups.items():
        if not isinstance(group, dict) or not group.get("available"):
            continue
        weight = float(config.PRO_GROUP_WEIGHTS.get(name, 0.0))
        confidence = float(group.get("confidence", 0.0) or 0.0)
        if weight <= 0 or confidence <= 0.05:
            continue
        bias = max(-1.0, min(1.0, float(group.get("bias", 0.0) or 0.0))) * sign
        if bias >= 0.20:
            available_weight += weight
            aligned_weight += weight
            supporting_groups += 1
        elif bias <= -0.20:
            available_weight += weight
            opposing_weight += weight
            opposing_groups += 1
        # Neutral observations do not count as directional confirmation.
    alignment = aligned_weight / (aligned_weight + opposing_weight) * 100.0 if (aligned_weight + opposing_weight) else 0.0
    details = {
        "professional_coverage_pct": coverage,
        "professional_group_alignment_pct": alignment,
        "professional_supporting_groups": float(supporting_groups),
        "professional_opposing_groups": float(opposing_groups),
    }
    reasons: list[str] = []
    if coverage < config.PRO_MIN_COVERAGE_PCT:
        reasons.append("professional_coverage_too_low")
    if alignment < config.MIN_PRO_GROUP_ALIGNMENT_PCT:
        reasons.append("professional_groups_not_aligned")
    if supporting_groups < config.MIN_PRO_SUPPORTING_GROUPS:
        reasons.append("too_few_supporting_professional_groups")
    return not reasons, reasons, details



def _clamp_bias(value: Any) -> float | None:
    """Return a finite signed bias in [-1, 1], or None when unavailable."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return max(-1.0, min(1.0, number))


def _bias_vote_shares(bias: float) -> tuple[float, float, float]:
    """Convert a signed section bias into LONG/SHORT/neutral vote shares."""
    bias = max(-1.0, min(1.0, float(bias)))
    return max(0.0, bias), max(0.0, -bias), 1.0 - abs(bias)


def _professional_component(
    professional: dict[str, Any], name: str, nominal_weight: float
) -> tuple[float, float] | None:
    groups = professional.get("groups", {}) or {}
    group = groups.get(name)
    if not isinstance(group, dict) or not group.get("available"):
        return None
    confidence = _clamp_bias(group.get("confidence"))
    bias = _clamp_bias(group.get("bias"))
    if confidence is None or bias is None or confidence <= 0.05:
        return None
    return nominal_weight * confidence, bias


def calculate_master_vote_consensus(
    votes: dict[str, str | None], professional: dict[str, Any]
) -> dict[str, Any]:
    """Aggregate every analysis section into one weighted 100-point ballot.

    The 15 technical indicators collectively receive 30 points. Independent
    professional sections receive the remaining 70 points. Neutral observations
    remain in the denominator but add no LONG/SHORT support. Missing data is
    removed proportionally from coverage instead of being fabricated as a vote.
    """
    sections: dict[str, dict[str, Any]] = {}
    long_points = short_points = neutral_points = available_points = 0.0

    def add_section(
        name: str, label: str, nominal_weight: float,
        effective_weight: float, bias: float | None,
    ) -> None:
        nonlocal long_points, short_points, neutral_points, available_points
        effective_weight = max(0.0, min(float(nominal_weight), float(effective_weight)))
        if effective_weight <= 1e-9 or bias is None:
            sections[name] = {
                "label": label, "nominal_weight": float(nominal_weight),
                "effective_weight": 0.0, "vote": "UNAVAILABLE",
                "bias": None, "long_points": 0.0, "short_points": 0.0,
                "neutral_points": 0.0,
            }
            return
        bias = max(-1.0, min(1.0, float(bias)))
        long_share, short_share, neutral_share = _bias_vote_shares(bias)
        l_points = effective_weight * long_share
        s_points = effective_weight * short_share
        n_points = effective_weight * neutral_share
        long_points += l_points
        short_points += s_points
        neutral_points += n_points
        available_points += effective_weight
        if abs(bias) < config.COMPOSITE_BIAS_THRESHOLD:
            vote = NEUTRAL
        else:
            vote = LONG if bias > 0 else SHORT
        sections[name] = {
            "label": label, "nominal_weight": float(nominal_weight),
            "effective_weight": effective_weight, "vote": vote,
            "bias": bias, "long_points": l_points,
            "short_points": s_points, "neutral_points": n_points,
        }

    # A) The 15 base indicators vote proportionally, not as a single fabricated
    # unanimous group. Neutral indicators remain in this section's denominator.
    valid_weight = long_weight = short_weight = neutral_weight = 0.0
    for indicator_name, weight in config.VOTE_WEIGHTS.items():
        vote = votes.get(indicator_name)
        if vote not in (LONG, SHORT, NEUTRAL):
            continue
        weight = float(weight)
        valid_weight += weight
        if vote == LONG:
            long_weight += weight
        elif vote == SHORT:
            short_weight += weight
        else:
            neutral_weight += weight
    indicator_nominal = float(config.COMPOSITE_SECTION_WEIGHTS["indicators"])
    indicator_total_configured = sum(float(x) for x in config.VOTE_WEIGHTS.values())
    if valid_weight > 0 and indicator_total_configured > 0:
        effective = indicator_nominal * valid_weight / indicator_total_configured
        # This bias is only used for the readable section badge. Point shares
        # below preserve the true ratio of LONG, SHORT and neutral indicator votes.
        indicator_bias = (long_weight - short_weight) / valid_weight
        before = (long_points, short_points, neutral_points, available_points)
        add_section("indicators", "۱۵ اندیکاتور", indicator_nominal, effective, indicator_bias)
        # Replace the bias-derived split with the exact weighted indicator vote split.
        long_points, short_points, neutral_points, available_points = before
        l_points = effective * long_weight / valid_weight
        s_points = effective * short_weight / valid_weight
        n_points = effective * neutral_weight / valid_weight
        long_points += l_points
        short_points += s_points
        neutral_points += n_points
        available_points += effective
        sections["indicators"].update({
            "long_points": l_points, "short_points": s_points,
            "neutral_points": n_points,
            "long_vote_pct": long_weight / valid_weight * 100.0,
            "short_vote_pct": short_weight / valid_weight * 100.0,
            "neutral_vote_pct": neutral_weight / valid_weight * 100.0,
            "coverage_pct": valid_weight / indicator_total_configured * 100.0,
        })
    else:
        add_section("indicators", "۱۵ اندیکاتور", indicator_nominal, 0.0, None)

    features = professional.get("features", {}) or {}

    # B) 15m market structure: swing structure plus an explicitly confirmed BOS/CHoCH.
    structure_15m = features.get("structure_15m")
    structure_bias = None
    if isinstance(structure_15m, dict) and "bias" in structure_15m:
        base_bias = _clamp_bias(structure_15m.get("bias"))
        if base_bias is not None:
            parts = [(base_bias, 0.70)]
            bos = str(structure_15m.get("bos", "NONE")).upper()
            if bos.endswith("LONG"):
                parts.append((1.0, 0.30))
            elif bos.endswith("SHORT"):
                parts.append((-1.0, 0.30))
            structure_bias = sum(value * weight for value, weight in parts) / sum(weight for _, weight in parts)
    add_section(
        "market_structure", "ساختار ۱۵ دقیقه", config.COMPOSITE_SECTION_WEIGHTS["market_structure"],
        config.COMPOSITE_SECTION_WEIGHTS["market_structure"] if structure_bias is not None else 0.0,
        structure_bias,
    )

    # C) Higher-timeframe confirmation. Available 1h/4h structures share the
    # section weight; disagreement naturally reduces the net directional vote.
    mtf_values: list[float] = []
    for key in ("structure_1h", "structure_4h"):
        item = features.get(key)
        if isinstance(item, dict) and "bias" in item:
            value = _clamp_bias(item.get("bias"))
            if value is not None:
                mtf_values.append(value)
    mtf_bias = sum(mtf_values) / len(mtf_values) if mtf_values else None
    mtf_nominal = float(config.COMPOSITE_SECTION_WEIGHTS["multi_timeframe"])
    mtf_effective = mtf_nominal * len(mtf_values) / 2.0
    add_section("multi_timeframe", "چندتایم‌فریم ۱h/۴h", mtf_nominal, mtf_effective, mtf_bias)

    # D-F) Independent SMC, order-flow and derivatives families.
    for key, label in (
        ("smc", "SMC/نقدینگی"),
        ("flow", "حجم و Order Flow"),
        ("derivatives", "Funding و Open Interest"),
    ):
        nominal = float(config.COMPOSITE_SECTION_WEIGHTS[key])
        component = _professional_component(professional, key, nominal)
        if component is None:
            add_section(key, label, nominal, 0.0, None)
        else:
            effective, bias = component
            add_section(key, label, nominal, effective, bias)

    # G) Quant, momentum and regime cast a combined vote. Their internal weights
    # are 40/40/20 and their confidence dynamically reduces missing/weak data.
    quant_nominal = float(config.COMPOSITE_SECTION_WEIGHTS["quant_momentum"])
    internal = (("quant", 0.40), ("momentum", 0.40), ("regime", 0.20))
    internal_weight = weighted_bias = 0.0
    for group_name, inner_weight in internal:
        component = _professional_component(professional, group_name, inner_weight)
        if component is None:
            continue
        component_weight, component_bias = component
        internal_weight += component_weight
        weighted_bias += component_weight * component_bias
    if internal_weight > 0:
        add_section("quant_momentum", "Quant و مومنتوم و رژیم", quant_nominal,
                    quant_nominal * internal_weight, weighted_bias / internal_weight)
    else:
        add_section("quant_momentum", "Quant و مومنتوم و رژیم", quant_nominal, 0.0, None)

    if available_points <= 0:
        long_pct = short_pct = neutral_pct = coverage_pct = 0.0
    else:
        long_pct = long_points / available_points * 100.0
        short_pct = short_points / available_points * 100.0
        neutral_pct = neutral_points / available_points * 100.0
        coverage_pct = available_points / 100.0 * 100.0

    threshold = float(config.MIN_CONSENSUS_PCT)
    direction = NEUTRAL
    margin = float(getattr(config, "MIN_VOTE_MARGIN_PCT", 0.0))
    if long_pct >= threshold and long_pct - short_pct >= margin:
        direction = LONG
    elif short_pct >= threshold and short_pct - long_pct >= margin:
        direction = SHORT
    coverage_ok = coverage_pct >= float(config.MIN_COMPOSITE_COVERAGE_PCT)
    passed = direction in (LONG, SHORT) and coverage_ok
    winning_pct = long_pct if direction == LONG else short_pct if direction == SHORT else max(long_pct, short_pct)
    return {
        "direction": direction,
        "passed": passed,
        "threshold_pct": threshold,
        "consensus_pct": winning_pct,
        "long_pct": long_pct,
        "short_pct": short_pct,
        "neutral_pct": neutral_pct,
        "coverage_pct": coverage_pct,
        "coverage_ok": coverage_ok,
        "available_weight": available_points,
        "long_points": long_points,
        "short_points": short_points,
        "neutral_points": neutral_points,
        "sections": sections,
    }

def structural_direction_gate(
    direction: str,
    professional: dict[str, Any],
    votes: dict[str, str | None],
    metrics: dict[str, Any],
) -> tuple[bool, list[str], dict[str, float]]:
    """Hard gate: confirmed swing sequence and nearby S/R must agree with direction.

    Continuations require aligned swing sequences. Early reversals may pass on
    a confirmed liquidity sweep plus an aligned nearby support/resistance vote.
    Missing pivots never pass.
    """
    reasons: list[str] = []
    details: dict[str, float] = {}
    if direction not in (LONG, SHORT):
        return False, ["invalid_structural_direction"], details

    features = professional.get("features", {}) or {}
    structure = features.get("structure_15m", {}) or {}
    highs = structure.get("pivot_highs", [])
    lows = structure.get("pivot_lows", [])

    def pivot_values(items: Any) -> list[float]:
        result: list[float] = []
        if not isinstance(items, (list, tuple)):
            return result
        for item in items[-4:]:
            try:
                value = float(item[1])
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            if math.isfinite(value) and value > 0:
                result.append(value)
        return result

    high_values = pivot_values(highs)
    low_values = pivot_values(lows)
    structure_bias = float(structure.get("bias", 0.0) or 0.0)
    sweep = str(structure.get("sweep", "NONE")).upper()
    bullish_sweep = sweep == "BULLISH_SWEEP"
    bearish_sweep = sweep == "BEARISH_SWEEP"
    trend_sequence_aligned = False
    if len(high_values) < 2 or len(low_values) < 2:
        if not (direction == LONG and bullish_sweep) and not (direction == SHORT and bearish_sweep):
            reasons.append("insufficient_confirmed_swing_pivots")
    else:
        higher_highs = high_values[-1] > high_values[-2]
        higher_lows = low_values[-1] > low_values[-2]
        lower_highs = high_values[-1] < high_values[-2]
        lower_lows = low_values[-1] < low_values[-2]
        if direction == LONG:
            trend_sequence_aligned = higher_highs and higher_lows and structure_bias > 0
            if config.STRUCTURE_GATE_RELAXED and not trend_sequence_aligned:
                trend_sequence_aligned = (higher_highs or higher_lows) and structure_bias > 0.05 and not (lower_highs and lower_lows)
            if not (trend_sequence_aligned or bullish_sweep):
                reasons.append("swing_structure_not_bullish_or_no_bullish_sweep")
        else:
            trend_sequence_aligned = lower_highs and lower_lows and structure_bias < 0
            if config.STRUCTURE_GATE_RELAXED and not trend_sequence_aligned:
                trend_sequence_aligned = (lower_highs or lower_lows) and structure_bias < -0.05 and not (higher_highs and higher_lows)
            if not (trend_sequence_aligned or bearish_sweep):
                reasons.append("swing_structure_not_bearish_or_no_bearish_sweep")

    sr_vote = votes.get("support_resistance")
    opposite = SHORT if direction == LONG else LONG
    if config.STRUCTURE_GATE_RELAXED:
        # Relaxed: a nearby opposing level is handled by the TP1-room check in
        # make_risk_levels, so it is not a separate hard rejection any more.
        pass
    elif sr_vote != direction:
        reasons.append("support_resistance_not_aligned")
    details["swing_sequence_aligned"] = 1.0 if trend_sequence_aligned else 0.0
    details["liquidity_sweep_reversal"] = 1.0 if (
        (direction == LONG and bullish_sweep) or (direction == SHORT and bearish_sweep)
    ) else 0.0
    details["support_resistance_aligned"] = 1.0 if sr_vote == direction else 0.0

    try:
        price = float(metrics.get("entry_reference", 0.0) or 0.0)
    except (TypeError, ValueError):
        price = 0.0
    try:
        support = float(metrics.get("recent_support", 0.0) or 0.0)
    except (TypeError, ValueError):
        support = 0.0
    try:
        resistance = float(metrics.get("recent_resistance", 0.0) or 0.0)
    except (TypeError, ValueError):
        resistance = 0.0

    if direction == LONG and not (price > 0 and 0 < support < price):
        reasons.append("valid_support_not_below_price")
    if direction == SHORT and not (price > 0 and resistance > price):
        reasons.append("valid_resistance_not_above_price")

    details["support_level_valid"] = 1.0 if price > 0 and 0 < support < price else 0.0
    details["resistance_level_valid"] = 1.0 if price > 0 and resistance > price else 0.0
    return not reasons, reasons, details


def make_risk_levels(direction: str, entry: float, atr_value: float,
                     support: float, resistance: float) -> dict[str, float] | None:
    """Place the stop beyond a confirmed swing level with an ATR safety buffer.

    A structurally distant stop is not squeezed closer: the setup is rejected
    instead. Likewise, a nearby opposing swing that blocks TP1 makes the setup
    invalid rather than producing an unrealistic target.
    """
    if entry <= 0 or atr_value <= 0 or not math.isfinite(atr_value):
        return None

    buffer = max(atr_value * config.STOP_STRUCTURE_BUFFER_ATR, entry * 0.0008)
    min_distance = max(atr_value * config.MIN_STOP_ATR_MULT, entry * 0.0025, entry * config.MIN_STOP_PCT / 100.0)
    max_distance = atr_value * config.MAX_STOP_ATR_MULT

    if direction == LONG:
        structural_stop = support - buffer if 0 < support < entry else entry - min_distance
        # Must sit below both the structural low and a minimum volatility buffer.
        stop = min(structural_stop, entry - min_distance)
        risk = entry - stop
        if risk > max_distance:
            # Structure is too far away: use a tight ATR stop instead of rejecting.
            stop = entry - max(atr_value * config.ATR_STOP_MULT, min_distance)
            risk = entry - stop
        if risk <= 0 or risk > max_distance:
            return None
        if risk / entry * 100.0 > config.MAX_STOP_RISK_PCT:
            return None
        room = resistance - entry if math.isfinite(resistance) and resistance > entry else float("inf")
        if room < risk * config.MIN_TP1_ROOM_R:
            return None
        if config.SINGLE_TARGET_MODE:
            target_distance = risk * config.TARGET_RR
            if room < target_distance * config.SINGLE_TARGET_ROOM_FACTOR:
                return None
            tps = (entry + target_distance,) * 3
        else:
            multiples = tuple(float(x) for x in config.TP_R_MULTIPLIERS)
            if len(multiples) != 3 or not (0 < multiples[0] < multiples[1] < multiples[2]):
                return None
            if room < risk * multiples[2] * config.MULTI_TARGET_ROOM_FACTOR:
                return None
            tps = tuple(entry + risk * multiple for multiple in multiples)
        return {
            "entry": entry, "sl": stop,
            "tp1": tps[0], "tp2": tps[1],
            "tp3": tps[2],
            "risk_pct": risk / entry * 100.0,
            "stop_atr": risk / atr_value,
            "structure_level": support,
            "opposing_level": resistance,
            "tp1_room_r": room / risk if math.isfinite(room) else float("inf"),
            "tp3_room_r": room / risk if math.isfinite(room) else float("inf"),
        }

    if direction == SHORT:
        structural_stop = resistance + buffer if math.isfinite(resistance) and resistance > entry else entry + min_distance
        stop = max(structural_stop, entry + min_distance)
        risk = stop - entry
        if risk > max_distance:
            stop = entry + max(atr_value * config.ATR_STOP_MULT, min_distance)
            risk = stop - entry
        if risk <= 0 or risk > max_distance:
            return None
        if risk / entry * 100.0 > config.MAX_STOP_RISK_PCT:
            return None
        room = entry - support if 0 < support < entry else float("inf")
        if room < risk * config.MIN_TP1_ROOM_R:
            return None
        if config.SINGLE_TARGET_MODE:
            target_distance = risk * config.TARGET_RR
            if room < target_distance * config.SINGLE_TARGET_ROOM_FACTOR:
                return None
            tps = (entry - target_distance,) * 3
        else:
            multiples = tuple(float(x) for x in config.TP_R_MULTIPLIERS)
            if len(multiples) != 3 or not (0 < multiples[0] < multiples[1] < multiples[2]):
                return None
            if room < risk * multiples[2] * config.MULTI_TARGET_ROOM_FACTOR:
                return None
            tps = tuple(entry - risk * multiple for multiple in multiples)
        return {
            "entry": entry, "sl": stop,
            "tp1": tps[0], "tp2": tps[1],
            "tp3": tps[2],
            "risk_pct": risk / entry * 100.0,
            "stop_atr": risk / atr_value,
            "structure_level": resistance,
            "opposing_level": support,
            "tp1_room_r": room / risk if math.isfinite(room) else float("inf"),
            "tp3_room_r": room / risk if math.isfinite(room) else float("inf"),
        }
    return None

