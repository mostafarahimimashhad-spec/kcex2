"""Multi-factor professional analysis built from completed OHLCV candles.

This module is deliberately dependency-free. Volume-profile values derived
from candles are estimates, not exchange-level tick-by-tick volume-at-price.
Liquidity zones are inferred from structure and visible book depth; they are
not exact liquidation prices.
"""

from __future__ import annotations

import math
import time
from typing import Any

import config

LONG = "LONG"
SHORT = "SHORT"
NEUTRAL = "NEUTRAL"


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _ema(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1.0)
    value = sum(values[:period]) / period
    for item in values[period:]:
        value = alpha * item + (1.0 - alpha) * value
    return value


def _rsi(values: list[float], period: int = 14) -> float | None:
    if len(values) < period + 1:
        return None
    window = [values[i] - values[i - 1] for i in range(len(values) - period, len(values))]
    gains = sum(max(x, 0.0) for x in window) / period
    losses = sum(max(-x, 0.0) for x in window) / period
    if losses <= 0:
        return 100.0 if gains > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


def _atr(candles: list[dict[str, float]], period: int = 14) -> float | None:
    if len(candles) < period + 1:
        return None
    ranges = []
    for i in range(1, len(candles)):
        cur, prev = candles[i], candles[i - 1]
        ranges.append(max(
            cur["high"] - cur["low"],
            abs(cur["high"] - prev["close"]),
            abs(cur["low"] - prev["close"]),
        ))
    return sum(ranges[-period:]) / period if ranges else None


def _macd_bias(values: list[float]) -> int:
    fast, slow = _ema(values, 12), _ema(values, 26)
    if fast is None or slow is None:
        return 0
    recent = values[-1]
    prior = values[-4] if len(values) >= 4 else values[0]
    spread = fast - slow
    if spread > 0 and recent >= prior:
        return 1
    if spread < 0 and recent <= prior:
        return -1
    return 0


def _pivots(values: list[float], left: int = 3, right: int = 3, high: bool = True):
    points: list[tuple[int, float]] = []
    if len(values) < left + right + 3:
        return points
    for i in range(left, len(values) - right):
        sample = values[i-left:i+right+1]
        value = values[i]
        if high and value == max(sample) and sample.count(value) == 1:
            points.append((i, float(value)))
        elif not high and value == min(sample) and sample.count(value) == 1:
            points.append((i, float(value)))
    return points


def _trend(candles: list[dict[str, float]]) -> int:
    closes = [float(c["close"]) for c in candles]
    e20, e50 = _ema(closes, 20), _ema(closes, 50)
    if e20 is None or e50 is None:
        return 0
    if closes[-1] > e20 > e50:
        return 1
    if closes[-1] < e20 < e50:
        return -1
    return 0


def _adx(candles: list[dict[str, float]], period: int = 14) -> float | None:
    if len(candles) < period * 2 + 1:
        return None
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    tr: list[float] = []
    for i in range(1, len(candles)):
        cur, prev = candles[i], candles[i - 1]
        up = cur["high"] - prev["high"]
        down = prev["low"] - cur["low"]
        plus_dm.append(up if up > down and up > 0 else 0.0)
        minus_dm.append(down if down > up and down > 0 else 0.0)
        tr.append(max(
            cur["high"] - cur["low"],
            abs(cur["high"] - prev["close"]),
            abs(cur["low"] - prev["close"]),
        ))
    dx: list[float] = []
    for end in range(period, len(tr) + 1):
        tr_sum = sum(tr[end-period:end])
        if tr_sum <= 0:
            dx.append(0.0)
            continue
        pdi = 100.0 * sum(plus_dm[end-period:end]) / tr_sum
        mdi = 100.0 * sum(minus_dm[end-period:end]) / tr_sum
        total = pdi + mdi
        dx.append(100.0 * abs(pdi - mdi) / total if total > 0 else 0.0)
    if len(dx) < period:
        return None
    return sum(dx[-period:]) / period


def resample_4h(candles_1h: list[dict[str, float]]) -> list[dict[str, float]]:
    """Aggregate completed 1h candles into UTC-aligned 4h candles."""
    buckets: dict[int, list[dict[str, float]]] = {}
    for candle in candles_1h:
        ts = int(float(candle["time"]))
        key = ts // 14_400
        buckets.setdefault(key, []).append(candle)
    result: list[dict[str, float]] = []
    for key in sorted(buckets):
        rows = sorted(buckets[key], key=lambda x: x["time"])
        # Do not use partial buckets: the bar must contain all four hours.
        if len(rows) != 4:
            continue
        times = [int(float(r["time"])) for r in rows]
        if times[-1] - times[0] != 10_800:
            continue
        result.append({
            "time": float(key * 14_400),
            "open": float(rows[0]["open"]),
            "high": max(float(r["high"]) for r in rows),
            "low": min(float(r["low"]) for r in rows),
            "close": float(rows[-1]["close"]),
            "volume": sum(max(0.0, float(r.get("volume", 0.0))) for r in rows),
        })
    return result


def _structure(candles: list[dict[str, float]]) -> dict[str, Any]:
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    closes = [float(c["close"]) for c in candles]
    p_highs = _pivots(highs)[-4:]
    p_lows = _pivots(lows, high=False)[-4:]
    bias = 0
    if len(p_highs) >= 2 and len(p_lows) >= 2:
        higher_high = p_highs[-1][1] > p_highs[-2][1]
        higher_low = p_lows[-1][1] > p_lows[-2][1]
        lower_high = p_highs[-1][1] < p_highs[-2][1]
        lower_low = p_lows[-1][1] < p_lows[-2][1]
        if higher_high and higher_low:
            bias = 1
        elif lower_high and lower_low:
            bias = -1
    last_high = p_highs[-1][1] if p_highs else None
    last_low = p_lows[-1][1] if p_lows else None
    previous_close = closes[-2] if len(closes) >= 2 else closes[-1]
    bos = "NONE"
    if last_high and closes[-1] > last_high and previous_close <= last_high:
        bos = "BOS_LONG" if bias >= 0 else "CHOCH_LONG"
        bias = 1
    elif last_low and closes[-1] < last_low and previous_close >= last_low:
        bos = "BOS_SHORT" if bias <= 0 else "CHOCH_SHORT"
        bias = -1
    sweep = "NONE"
    if last_high and highs[-1] > last_high and closes[-1] < last_high:
        sweep = "BEARISH_SWEEP"
    elif last_low and lows[-1] < last_low and closes[-1] > last_low:
        sweep = "BULLISH_SWEEP"
    return {
        "bias": bias, "bos": bos, "sweep": sweep,
        "last_swing_high": last_high, "last_swing_low": last_low,
        "pivot_highs": p_highs, "pivot_lows": p_lows,
    }


def _find_fvg(candles: list[dict[str, float]], price: float, atr_value: float) -> dict[str, Any] | None:
    start = max(2, len(candles) - 24)
    candidates = []
    for i in range(start, len(candles)):
        first, third = candles[i - 2], candles[i]
        bull_low, bull_high = float(first["high"]), float(third["low"])
        bear_low, bear_high = float(third["high"]), float(first["low"])
        if bull_high > bull_low:
            # Keep only gaps that have not been fully traded through.
            if price >= bull_low and price <= bull_high + 1.5 * atr_value:
                candidates.append({"side": LONG, "low": bull_low, "high": bull_high, "index": i})
        if bear_high > bear_low:
            if price <= bear_high and price >= bear_low - 1.5 * atr_value:
                candidates.append({"side": SHORT, "low": bear_low, "high": bear_high, "index": i})
    return max(candidates, key=lambda x: x["index"], default=None)


def _order_block(candles: list[dict[str, float]], structure: dict[str, Any]) -> dict[str, Any] | None:
    bos = structure.get("bos", "NONE")
    if bos == "NONE":
        return None
    wanted = LONG if bos.endswith("LONG") else SHORT
    end = len(candles) - 1
    for i in range(end - 1, max(-1, end - 12), -1):
        c = candles[i]
        is_opposite = c["close"] < c["open"] if wanted == LONG else c["close"] > c["open"]
        if is_opposite:
            return {"side": wanted, "low": float(c["low"]), "high": float(c["high"]), "index": i}
    return None


def _near_zone(price: float, zone: dict[str, Any] | None, atr_value: float, max_atr: float = 1.25) -> bool:
    if not zone:
        return False
    low, high = float(zone["low"]), float(zone["high"])
    distance = 0.0 if low <= price <= high else min(abs(price - low), abs(price - high))
    return distance <= atr_value * max_atr


def _fib_setup(candles: list[dict[str, float]], price: float, atr_value: float) -> dict[str, Any]:
    highs = _pivots([float(c["high"]) for c in candles])[-5:]
    lows = _pivots([float(c["low"]) for c in candles], high=False)[-5:]
    if not highs or not lows:
        return {"bias": 0, "levels": {}, "swing_low": None, "swing_high": None}
    low = lows[-1]
    high = highs[-1]
    if low[0] < high[0] and high[1] > low[1]:
        span = high[1] - low[1]
        levels = {str(r): high[1] - span * r for r in (0.382, 0.5, 0.618, 0.786)}
        levels["1.272"] = low[1] + span * 1.272
        levels["1.618"] = low[1] + span * 1.618
        zone_distance = min(abs(price - levels["0.382"]), abs(price - levels["0.5"]), abs(price - levels["0.618"]))
        bias = 1 if levels["0.618"] - 0.20 * atr_value <= price <= levels["0.382"] + 0.20 * atr_value else 0
        if price < levels["0.786"] - 0.20 * atr_value:
            bias = -1
        return {"bias": bias, "levels": levels, "swing_low": low[1], "swing_high": high[1], "zone_distance": zone_distance, "impulse": "UP"}
    if high[0] < low[0] and high[1] > low[1]:
        span = high[1] - low[1]
        levels = {str(r): low[1] + span * r for r in (0.382, 0.5, 0.618, 0.786)}
        levels["1.272"] = high[1] - span * 1.272
        levels["1.618"] = high[1] - span * 1.618
        zone_distance = min(abs(price - levels["0.382"]), abs(price - levels["0.5"]), abs(price - levels["0.618"]))
        bias = -1 if levels["0.382"] - 0.20 * atr_value <= price <= levels["0.618"] + 0.20 * atr_value else 0
        if price > levels["0.786"] + 0.20 * atr_value:
            bias = 1
        return {"bias": bias, "levels": levels, "swing_low": low[1], "swing_high": high[1], "zone_distance": zone_distance, "impulse": "DOWN"}
    return {"bias": 0, "levels": {}, "swing_low": low[1], "swing_high": high[1]}


def _volume_profile(candles: list[dict[str, float]], bins: int = 32) -> dict[str, float] | None:
    sample = candles[-min(120, len(candles)):]
    if len(sample) < 20:
        return None
    lows = [float(c["low"]) for c in sample]
    highs = [float(c["high"]) for c in sample]
    minimum, maximum = min(lows), max(highs)
    if maximum <= minimum:
        return None
    step = (maximum - minimum) / bins
    profile = [0.0] * bins
    for c in sample:
        typical = (float(c["high"]) + float(c["low"]) + float(c["close"])) / 3.0
        idx = min(bins - 1, max(0, int((typical - minimum) / step)))
        profile[idx] += max(0.0, float(c.get("volume", 0.0)))
    total = sum(profile)
    if total <= 0:
        return None
    poc_idx = max(range(bins), key=profile.__getitem__)
    included = {poc_idx}
    accumulated = profile[poc_idx]
    left, right = poc_idx - 1, poc_idx + 1
    target = total * 0.70
    while accumulated < target and (left >= 0 or right < bins):
        left_vol = profile[left] if left >= 0 else -1.0
        right_vol = profile[right] if right < bins else -1.0
        if right_vol >= left_vol:
            included.add(right)
            accumulated += profile[right]
            right += 1
        else:
            included.add(left)
            accumulated += profile[left]
            left -= 1
    val_idx, vah_idx = min(included), max(included)
    # High/low nodes are based on a smoothed local neighborhood to avoid
    # treating every individual candle bin as a separate node.
    smooth = []
    for i in range(bins):
        smooth.append(sum(profile[max(0, i-1):min(bins, i+2)]) / len(profile[max(0, i-1):min(bins, i+2)]))
    hvn_idx = max(range(bins), key=smooth.__getitem__)
    lvn_idx = min(range(bins), key=smooth.__getitem__)
    return {
        "poc": minimum + (poc_idx + 0.5) * step,
        "val": minimum + val_idx * step,
        "vah": minimum + (vah_idx + 1) * step,
        "hvn": minimum + (hvn_idx + 0.5) * step,
        "lvn": minimum + (lvn_idx + 0.5) * step,
        "quality": min(1.0, total / max(1.0, len(sample) * 1.0)),
    }


def _anchored_vwap(candles: list[dict[str, float]], structure: dict[str, Any]) -> float | None:
    pivot_options = []
    if structure.get("pivot_lows"):
        pivot_options.append((structure["pivot_lows"][-1][0], LONG))
    if structure.get("pivot_highs"):
        pivot_options.append((structure["pivot_highs"][-1][0], SHORT))
    if not pivot_options:
        return None
    anchor = max(pivot_options, key=lambda x: x[0])[0]
    sample = candles[anchor:]
    denominator = sum(max(0.0, float(c.get("volume", 0.0))) for c in sample)
    if denominator <= 0:
        return None
    numerator = sum(
        ((float(c["high"]) + float(c["low"]) + float(c["close"])) / 3.0)
        * max(0.0, float(c.get("volume", 0.0)))
        for c in sample
    )
    return numerator / denominator


def _group(signals: list[tuple[int, float, str]], expected: int) -> dict[str, Any]:
    """Combine signed observations; confidence reflects observed coverage."""
    if not signals:
        return {"bias": 0.0, "confidence": 0.0, "available": False, "notes": []}
    denom = sum(max(0.01, conf) for _, conf, _ in signals)
    bias = sum(direction * max(0.01, conf) for direction, conf, _ in signals) / denom
    evidence = sum(max(0.0, min(1.0, conf)) for _, conf, _ in signals)
    confidence = min(1.0, evidence / max(1, expected) * 1.65)
    return {
        "bias": max(-1.0, min(1.0, bias)),
        "confidence": confidence,
        "available": True,
        "notes": [note for _, _, note in signals if note],
    }


def _direction_from_threshold(value: float, threshold: float = 0.0) -> int:
    if value > threshold:
        return 1
    if value < -threshold:
        return -1
    return 0


def _flow_inputs(flow: dict[str, Any] | None) -> dict[str, Any]:
    data = flow or {}
    result: dict[str, Any] = {}
    for key in (
        "cvd_ratio", "depth_imbalance", "native_cvd_ratio",
        "native_depth_imbalance", "absorption_bias", "spread_pct",
        "oi_change_pct", "funding_rate", "long_short_ratio",
        "last_trade_time", "source_timestamp", "age_seconds",
    ):
        result[key] = _finite(data.get(key))
    result["source"] = str(data.get("source", ""))
    result["sources"] = list(data.get("sources", [])) if isinstance(data.get("sources"), list) else []
    return result


def analyze_professional(
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    candles_1h: list[dict[str, float]],
    ticker: dict[str, Any],
    flow_data: dict[str, Any] | None = None,
    oi_change_pct: float | None = None,
) -> dict[str, Any]:
    """Return multi-family professional evidence and normalized directional bias."""
    if len(candles_5m) < 55 or len(candles_15m) < 55 or len(candles_1h) < 55:
        return {"direction": NEUTRAL, "bias": 0.0, "confidence": 50.0, "coverage_pct": 0.0, "groups": {}, "features": {}, "evidence": []}

    # Directional/professional analysis is anchored to 1h. The 15m series is
    # retained as a secondary execution-structure observation, never the main bias.
    c15 = candles_15m[-180:]
    c1h = candles_1h[-180:]
    c4h = resample_4h(c1h)
    price = float(c1h[-1]["close"])
    atr_value = _atr(c1h)
    if price <= 0 or atr_value is None or atr_value <= 0:
        return {"direction": NEUTRAL, "bias": 0.0, "confidence": 50.0, "coverage_pct": 0.0, "groups": {}, "features": {}, "evidence": []}

    s15 = _structure(c15)
    s1h = _structure(c1h)
    s4h = _structure(c4h) if len(c4h) >= 40 else {"bias": _trend(c4h) if c4h else 0, "bos": "NONE", "sweep": "NONE"}
    fvg = _find_fvg(c1h, price, atr_value)
    order_block = _order_block(c1h, s1h)
    fib = _fib_setup(c1h, price, atr_value)
    profile = _volume_profile(c1h)
    anchored_vwap = _anchored_vwap(c1h, s1h)
    current_vwap = _volume_weighted_average(c1h[-48:])
    rsi_value = _rsi([float(c["close"]) for c in c1h])
    adx_value = _adx(c1h)
    atr_pct = atr_value / price * 100.0
    e20, e50 = _ema([float(c["close"]) for c in c1h], 20), _ema([float(c["close"]) for c in c1h], 50)
    momentum_bias = _macd_bias([float(c["close"]) for c in c1h])
    roc = (price / float(c1h[-6]["close"]) - 1.0) * 100.0 if len(c1h) > 6 and float(c1h[-6]["close"]) > 0 else 0.0
    flow = _flow_inputs(flow_data)

    # Explicit liquidity pools are inferred from confirmed swing points.
    # They are not represented as exact liquidation-price heatmaps.
    pivot_highs = s1h.get("pivot_highs", [])[-8:]
    pivot_lows = s1h.get("pivot_lows", [])[-8:]
    liquidity_above = sorted({float(value) for _, value in pivot_highs if float(value) > price})[:4]
    liquidity_below = sorted(
        {float(value) for _, value in pivot_lows if float(value) < price}, reverse=True
    )[:4]
    eq_tolerance = max(atr_value * 0.18, price * 0.001)
    buy_side_pool = None
    sell_side_pool = None
    if len(pivot_highs) >= 2 and abs(pivot_highs[-1][1] - pivot_highs[-2][1]) <= eq_tolerance:
        buy_side_pool = max(pivot_highs[-1][1], pivot_highs[-2][1])
    if len(pivot_lows) >= 2 and abs(pivot_lows[-1][1] - pivot_lows[-2][1]) <= eq_tolerance:
        sell_side_pool = min(pivot_lows[-1][1], pivot_lows[-2][1])

    # A cautious absorption estimate is only made when the trade tape has a
    # recent timestamp and price response is visible on the same short window.
    # Otherwise absorption stays unavailable rather than being guessed.
    tape_cvd = flow.get("native_cvd_ratio")
    trade_time = flow.get("native_last_trade_time")
    if tape_cvd is None:
        tape_cvd = flow.get("cvd_ratio")
        trade_time = flow.get("last_trade_time")
    if trade_time is not None and time.time() - trade_time <= 600 and tape_cvd is not None:
        reference_close = float(candles_5m[-4]["close"]) if len(candles_5m) >= 4 else float(candles_5m[-2]["close"])
        short_move_pct = (float(candles_5m[-1]["close"]) / reference_close - 1.0) * 100.0 if reference_close > 0 else 0.0
        near_support = s1h.get("last_swing_low") is not None and price - float(s1h["last_swing_low"]) <= atr_value * 1.1
        near_resistance = s1h.get("last_swing_high") is not None and float(s1h["last_swing_high"]) - price <= atr_value * 1.1
        if tape_cvd <= -0.12 and short_move_pct >= -0.05 and near_support:
            flow["absorption_bias"] = 1.0
        elif tape_cvd >= 0.12 and short_move_pct <= 0.05 and near_resistance:
            flow["absorption_bias"] = -1.0

    # 1) Market regime: a regime filter influences confidence but does not
    # automatically veto a setup merely because the market is ranging.
    regime_signals: list[tuple[int, float, str]] = []
    trend_bias = 1 if e20 and e50 and price > e20 > e50 else -1 if e20 and e50 and price < e20 < e50 else 0
    if trend_bias:
        regime_signals.append((trend_bias, 0.85, "رژیم رونددار صعودی" if trend_bias > 0 else "رژیم رونددار نزولی"))
    if adx_value is not None:
        regime_note = "قدرت روند بالا" if adx_value >= 25 else "بازار کم‌روند/رنج" if adx_value < 18 else "قدرت روند متوسط"
        regime_signals.append((trend_bias if adx_value >= 20 else 0, 0.75, f"ADX {adx_value:.1f} · {regime_note}"))

    # 2) Structure: multiple timeframes are independent observations.
    structure_signals: list[tuple[int, float, str]] = []
    for name, value, confidence in (("۱۵ دقیقه", s15["bias"], 0.45), ("۱ ساعت", s1h["bias"], 1.0), ("۴ ساعت", s4h["bias"], 0.85)):
        if value:
            structure_signals.append((int(value), confidence, f"ساختار {name} {'صعودی' if value > 0 else 'نزولی'}"))
    if s1h.get("bos") != "NONE":
        b = 1 if str(s1h["bos"]).endswith("LONG") else -1
        structure_signals.append((b, 1.0, "CHoCH/BOS یک‌ساعته صعودی" if b > 0 else "CHoCH/BOS یک‌ساعته نزولی"))

    # 3) SMC: sweeps carry more weight than a single gap/OB observation.
    smc_signals: list[tuple[int, float, str]] = []
    if s1h.get("sweep") != "NONE":
        b = 1 if s1h["sweep"] == "BULLISH_SWEEP" else -1
        smc_signals.append((b, 1.0, "شکار نقدینگی یک‌ساعته کف و برگشت صعودی" if b > 0 else "شکار نقدینگی یک‌ساعته سقف و برگشت نزولی"))
    if s15.get("sweep") != "NONE":
        b = 1 if s15["sweep"] == "BULLISH_SWEEP" else -1
        smc_signals.append((b, 0.45, "تأیید کوتاه‌مدت شکار نقدینگی کف" if b > 0 else "تأیید کوتاه‌مدت شکار نقدینگی سقف"))
    if _near_zone(price, fvg, atr_value):
        b = 1 if fvg["side"] == LONG else -1
        smc_signals.append((b, 0.75, "FVG صعودی نزدیک قیمت" if b > 0 else "FVG نزولی نزدیک قیمت"))
    if _near_zone(price, order_block, atr_value):
        b = 1 if order_block["side"] == LONG else -1
        smc_signals.append((b, 0.80, "Order Block صعودی" if b > 0 else "Order Block نزولی"))
    # Equal highs/lows are liquidity pools, not guaranteed liquidation levels.
    if buy_side_pool is not None:
        smc_signals.append((-1 if price < buy_side_pool else 0, 0.65, "تجمع نقدینگی بالای سقف‌های برابر"))
    if sell_side_pool is not None:
        smc_signals.append((1 if price > sell_side_pool else 0, 0.65, "تجمع نقدینگی زیر کف‌های برابر"))

    # Extreme-mover analysis is conditional: a 100% pump is not an automatic
    # short, and a 50% dump is not an automatic long. A reversal requires a
    # structure/liquidity event plus independent price/flow confirmation.
    change_pct = _finite(ticker.get("change_pct"))
    extreme_context: dict[str, Any] = {
        "is_extreme": False, "move": None,
        "reversal_confirmed": False, "direction": NEUTRAL,
    }
    cvd_value = flow.get("native_cvd_ratio")
    if cvd_value is None:
        cvd_value = flow.get("cvd_ratio")
    book_value = flow.get("native_depth_imbalance")
    if book_value is None:
        book_value = flow.get("depth_imbalance")
    last_swing_high = s1h.get("last_swing_high")
    last_swing_low = s1h.get("last_swing_low")
    near_resistance = (
        last_swing_high is not None
        and 0 <= float(last_swing_high) - price <= atr_value * 1.15
    )
    near_support = (
        last_swing_low is not None
        and 0 <= price - float(last_swing_low) <= atr_value * 1.15
    )
    if change_pct is not None and change_pct >= config.LONG_EXTREME_CHANGE_PCT:
        extreme_context.update({"is_extreme": True, "move": "PUMP"})
        bearish_structure = s1h.get("sweep") == "BEARISH_SWEEP" or str(s1h.get("bos", "")).endswith("SHORT")
        bearish_pressure = (
            momentum_bias < 0 or (cvd_value is not None and cvd_value < -0.08)
            or (book_value is not None and book_value < -0.12) or (e20 is not None and price < e20)
        )
        bullish_continuation = (
            trend_bias > 0 and momentum_bias > 0
            and (cvd_value is None or cvd_value >= 0)
        )
        if bearish_structure and bearish_pressure:
            smc_signals.append((-1, 1.0, "رشد بسیار شدید؛ شکست/شکار نقدینگی سقف با ضعف مستقل خریداران"))
            extreme_context.update({"reversal_confirmed": True, "direction": SHORT})
        elif bullish_continuation:
            smc_signals.append((1, 0.45, "رشد بسیار شدید اما ساختار و مومنتوم هنوز صعودی؛ فروش خلاف‌روند تأیید نشده"))
            extreme_context["direction"] = LONG
        else:
            smc_signals.append((0, 0.35, "رشد بسیار شدید؛ بدون تأیید برگشت، ورود خلاف‌روند امتیاز نمی‌گیرد"))
    elif change_pct is not None and change_pct <= config.SHORT_EXTREME_CHANGE_PCT:
        extreme_context.update({"is_extreme": True, "move": "DUMP"})
        bullish_structure = (
            s1h.get("sweep") == "BULLISH_SWEEP"
            or str(s1h.get("bos", "")).endswith("LONG")
            or (near_support and flow.get("absorption_bias") == 1)
        )
        bullish_pressure = (
            momentum_bias > 0 or (cvd_value is not None and cvd_value > 0.08)
            or (book_value is not None and book_value > 0.12)
        )
        bearish_continuation = trend_bias < 0 and momentum_bias < 0 and (cvd_value is None or cvd_value <= 0)
        if bullish_structure and bullish_pressure:
            smc_signals.append((1, 1.0, "ریزش بسیار شدید؛ شکار نقدینگی کف/تغییر ساختار با فشار خرید"))
            extreme_context.update({"reversal_confirmed": True, "direction": LONG})
        elif bearish_continuation:
            smc_signals.append((-1, 0.45, "ریزش بسیار شدید اما ساختار و مومنتوم هنوز نزولی؛ خرید خلاف‌روند تأیید نشده"))
            extreme_context["direction"] = SHORT
        else:
            smc_signals.append((0, 0.35, "ریزش بسیار شدید؛ بدون تأیید برگشت، ورود خلاف‌روند امتیاز نمی‌گیرد"))

    # 4) Quant: Fibonacci, candle-volume profile, VWAP and anchored VWAP.
    quant_signals: list[tuple[int, float, str]] = []
    if fib.get("levels"):
        if fib["bias"]:
            quant_signals.append((int(fib["bias"]), 0.9, f"اصلاح فیبوناچی در موج {fib.get('impulse', '')}"))
        else:
            quant_signals.append((0, 0.45, "فیبوناچی فعال؛ قیمت بیرون ناحیه اصلاح مطلوب"))
    if profile:
        proximity = max(atr_value * 0.55, price * 0.002)
        if abs(price - profile["val"]) <= proximity and price >= float(c1h[-1]["open"]):
            quant_signals.append((1, 0.8, "قیمت نزدیک VAL و واکنش مثبت"))
        elif abs(price - profile["vah"]) <= proximity and price <= float(c1h[-1]["open"]):
            quant_signals.append((-1, 0.8, "قیمت نزدیک VAH و واکنش منفی"))
        elif price > profile["poc"] and trend_bias > 0:
            quant_signals.append((1, 0.65, "قیمت بالای POC"))
        elif price < profile["poc"] and trend_bias < 0:
            quant_signals.append((-1, 0.65, "قیمت زیر POC"))
        else:
            quant_signals.append((0, 0.4, "Volume Profile خنثی"))
    if current_vwap is not None:
        gap = (price - current_vwap) / price
        if abs(gap) >= 0.0005:
            quant_signals.append((1 if gap > 0 else -1, 0.7, "قیمت بالای VWAP" if gap > 0 else "قیمت زیر VWAP"))
        else:
            quant_signals.append((0, 0.45, "قیمت نزدیک VWAP"))
    if anchored_vwap is not None:
        quant_signals.append((1 if price > anchored_vwap else -1 if price < anchored_vwap else 0, 0.7, "بالای Anchored VWAP" if price > anchored_vwap else "زیر Anchored VWAP"))

    # 5) Momentum: momentum is directionally useful, but overextension reduces
    # reliability rather than automatically blocking every late setup.
    momentum_signals: list[tuple[int, float, str]] = []
    if rsi_value is not None:
        rsi_bias = 1 if 52 <= rsi_value <= 72 else -1 if 28 <= rsi_value <= 48 else 0
        momentum_signals.append((rsi_bias, 0.65, f"RSI {rsi_value:.1f}"))
    if momentum_bias:
        momentum_signals.append((momentum_bias, 0.8, "MACD و شتاب هم‌جهت"))
    if abs(roc) >= 0.25:
        momentum_signals.append((1 if roc > 0 else -1, 0.7, f"شتاب ۶ کندل {roc:+.2f}%"))

    # 6) Order flow. Priority: KCEX-native tape/depth; Binance is separately
    # tagged external cross-exchange confirmation. Candle volume is only a
    # low-confidence proxy, never displayed as true CVD.
    flow_signals: list[tuple[int, float, str]] = []
    cvd = flow.get("cvd_ratio")
    native_cvd = flow.get("native_cvd_ratio")
    depth = flow.get("depth_imbalance")
    native_depth = flow.get("native_depth_imbalance")
    absorption = flow.get("absorption_bias")
    if cvd is not None:
        trade_count = flow.get("trade_count") or 0.0
        sample_confidence = min(1.0, max(0.0, trade_count) / 50.0)
        flow_signals.append((_direction_from_threshold(cvd, 0.06), 0.9 * sample_confidence, f"CVD مرجع خارجی {cvd:+.2f}"))
    if native_cvd is not None:
        trade_count = flow.get("native_trade_count") or 0.0
        sample_confidence = min(1.0, max(0.0, trade_count) / 50.0)
        flow_signals.append((_direction_from_threshold(native_cvd, 0.06), 1.0 * sample_confidence, f"جریان معاملات KCEX {native_cvd:+.2f}"))
    if depth is not None:
        flow_signals.append((_direction_from_threshold(depth, 0.08), 0.65, f"عدم‌تعادل دفتر سفارش خارجی {depth:+.2f}"))
    if native_depth is not None:
        flow_signals.append((_direction_from_threshold(native_depth, 0.08), 0.9, f"عدم‌تعادل دفتر سفارش KCEX {native_depth:+.2f}"))
    if absorption is not None and absorption != 0:
        flow_signals.append((int(absorption), 0.8, "نشانه جذب سفارش/واگرایی جریان"))
    if not flow_signals:
        last = c1h[-1]
        candle_delta = (1 if last["close"] > last["open"] else -1 if last["close"] < last["open"] else 0)
        avg_vol = sum(float(c.get("volume", 0.0)) for c in c1h[-21:-1]) / max(1, len(c1h[-21:-1]))
        vol_conf = min(0.30, 0.15 * float(last.get("volume", 0.0)) / avg_vol) if avg_vol > 0 else 0.0
        if candle_delta and vol_conf > 0:
            flow_signals.append((candle_delta, vol_conf, "پروکسی حجم کندل؛ CVD واقعی در دسترس نیست"))

    # 7) Derivatives: use KCEX values when available and Binance as an
    # independent external reference; extreme positioning is contrarian only
    # when structure/momentum show exhaustion.
    derivative_signals: list[tuple[int, float, str]] = []
    funding = flow.get("funding_rate")
    if funding is None:
        funding = _finite(ticker.get("funding_rate"))
    if funding is not None:
        if funding >= 0.0005 and (momentum_bias <= 0 or price < float(c1h[-2]["close"])):
            derivative_signals.append((-1, 0.7, f"Funding بالا {funding * 100:+.4f}% · ازدحام لانگ"))
        elif funding <= -0.0005 and (momentum_bias >= 0 or price > float(c1h[-2]["close"])):
            derivative_signals.append((1, 0.7, f"Funding منفی {funding * 100:+.4f}% · ازدحام شورت"))
        else:
            derivative_signals.append((0, 0.4, f"Funding {funding * 100:+.4f}%"))
    oi_delta = flow.get("oi_change_pct")
    if oi_delta is None:
        oi_delta = _finite(oi_change_pct)
    if oi_delta is not None and abs(oi_delta) >= 0.5:
        price_direction = 1 if price > float(c1h[-2]["close"]) else -1 if price < float(c1h[-2]["close"]) else 0
        if oi_delta > 0:
            derivative_signals.append((price_direction, 0.8, f"افزایش Open Interest {oi_delta:+.2f}% · بررسی همراه قیمت"))
        else:
            # Falling OI usually reflects position reduction; without account-
            # side data it is not safe to invert the price direction.
            derivative_signals.append((0, 0.5, f"کاهش Open Interest {oi_delta:+.2f}% · خروج/کاهش موقعیت‌ها"))
    long_short = flow.get("long_short_ratio")
    if long_short is not None and long_short > 0:
        if long_short >= 1.6 and (s1h["bias"] < 0 or momentum_bias < 0):
            derivative_signals.append((-1, 0.7, f"نسبت لانگ/شورت {long_short:.2f} · ازدحام لانگ"))
        elif long_short <= 0.625 and (s1h["bias"] > 0 or momentum_bias > 0):
            derivative_signals.append((1, 0.7, f"نسبت لانگ/شورت {long_short:.2f} · ازدحام شورت"))
        else:
            derivative_signals.append((0, 0.4, f"نسبت لانگ/شورت {long_short:.2f}"))

    groups = {
        "regime": _group(regime_signals, 2),
        "structure": _group(structure_signals, 4),
        "smc": _group(smc_signals, 4),
        "quant": _group(quant_signals, 4),
        "flow": _group(flow_signals, 5),
        "derivatives": _group(derivative_signals, 3),
        "momentum": _group(momentum_signals, 3),
    }
    total_weight = sum(config.PRO_GROUP_WEIGHTS.values())
    active_weight = 0.0
    weighted_bias = 0.0
    weighted_coverage = 0.0
    evidence: list[str] = []
    for name, weight in config.PRO_GROUP_WEIGHTS.items():
        group = groups[name]
        if not group["available"] or group["confidence"] <= 0:
            continue
        contribution = weight * float(group["confidence"])
        active_weight += contribution
        weighted_bias += contribution * float(group["bias"])
        weighted_coverage += contribution
        evidence.extend(group["notes"])
    bias = weighted_bias / active_weight if active_weight > 0 else 0.0
    coverage_pct = active_weight / total_weight * 100.0 if total_weight > 0 else 0.0
    confidence = 50.0 + abs(bias) * 50.0
    direction = LONG if bias > 0.04 else SHORT if bias < -0.04 else NEUTRAL
    funding_now = flow.get("funding_rate")
    if funding_now is None:
        funding_now = _finite(ticker.get("funding_rate"))
    long_short_now = flow.get("long_short_ratio")
    squeeze_context = {
        "long_squeeze_risk": bool(
            (long_short_now is not None and long_short_now >= 1.6)
            or (funding_now is not None and funding_now >= 0.0008)
        ),
        "short_squeeze_risk": bool(
            (long_short_now is not None and 0 < long_short_now <= 0.625)
            or (funding_now is not None and funding_now <= -0.0008)
        ),
    }

    return {
        "direction": direction,
        "bias": max(-1.0, min(1.0, bias)),
        "confidence": confidence,
        "coverage_pct": min(100.0, coverage_pct),
        "groups": groups,
        "features": {
            "price": price, "atr": atr_value, "atr_pct": atr_pct,
            "rsi": rsi_value, "adx": adx_value,
            "regime": "TREND" if adx_value is not None and adx_value >= 23 else "RANGE_OR_TRANSITION",
            "structure_15m": s15, "structure_1h": s1h, "structure_4h": s4h,
            "fvg": fvg, "order_block": order_block,
            "fib": fib, "volume_profile": profile,
            "anchored_vwap": anchored_vwap, "vwap": current_vwap,
            "flow": flow, "roc_6": roc,
            "liquidity_map": {
                "buy_side_pool": buy_side_pool,
                "sell_side_pool": sell_side_pool,
                "liquidity_above": liquidity_above,
                "liquidity_below": liquidity_below,
            },
            "squeeze_context": squeeze_context,
            "extreme_context": extreme_context,
            "recent_support": s1h.get("last_swing_low"),
            "recent_resistance": s1h.get("last_swing_high"),
        },
        "evidence": list(dict.fromkeys(evidence))[:12],
    }


def _volume_weighted_average(candles: list[dict[str, float]]) -> float | None:
    denominator = sum(max(0.0, float(c.get("volume", 0.0))) for c in candles)
    if denominator <= 0:
        return None
    return sum(
        ((float(c["high"]) + float(c["low"]) + float(c["close"])) / 3.0)
        * max(0.0, float(c.get("volume", 0.0)))
        for c in candles
    ) / denominator


def blend_decision(base_consensus: dict[str, Any], professional: dict[str, Any]) -> dict[str, Any]:
    """Blend the legacy consensus and the professional engine dynamically.

    Missing external feeds do not count as negative votes; their weight is
    removed from the denominator. The returned confidence is a technical
    ranking, not a calibrated probability of profit.
    """
    base_bias = (
        float(base_consensus.get("long_pct", 0.0))
        - float(base_consensus.get("short_pct", 0.0))
    ) / 100.0
    base_coverage = max(0.0, min(1.0, float(base_consensus.get("coverage_pct", 0.0)) / 100.0))
    pro_bias = max(-1.0, min(1.0, float(professional.get("bias", 0.0))))
    pro_coverage = max(0.0, min(1.0, float(professional.get("coverage_pct", 0.0)) / 100.0))

    base_weight = max(0.0, config.BASE_ENGINE_WEIGHT) * base_coverage
    pro_weight = max(0.0, config.PROFESSIONAL_ENGINE_WEIGHT) * pro_coverage
    denominator = base_weight + pro_weight
    if denominator <= 0:
        return {"direction": NEUTRAL, "confidence": 50.0, "bias": 0.0, "base_coverage_pct": base_coverage * 100.0, "professional_coverage_pct": pro_coverage * 100.0}

    bias = (base_bias * base_weight + pro_bias * pro_weight) / denominator
    direction = LONG if bias > 0.035 else SHORT if bias < -0.035 else NEUTRAL
    confidence = 50.0 + abs(bias) * 50.0
    disagreement = base_bias * pro_bias < -0.12 and base_coverage > 0.5 and pro_coverage > 0.35
    if disagreement:
        confidence = max(50.0, confidence - 2.5)
    return {
        "direction": direction,
        "bias": bias,
        "confidence": min(99.0, confidence),
        "base_coverage_pct": base_coverage * 100.0,
        "professional_coverage_pct": pro_coverage * 100.0,
        "disagreement": disagreement,
    }
