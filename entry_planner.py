"""Two-stage pullback entries: publish a price zone, then confirm on 5m."""
from __future__ import annotations

import math
import time
from typing import Any

import config
from analysis_engine import LONG, SHORT, atr, ema, make_risk_levels


def make_pullback_plan(
    direction: str,
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    atr_value: float,
    support: float,
    resistance: float,
) -> dict[str, Any] | None:
    """Build a nearby EMA/structure pullback zone; never chase the live price."""
    if direction not in (LONG, SHORT) or len(candles_15m) < 30 or len(candles_5m) < 22:
        return None
    if not math.isfinite(atr_value) or atr_value <= 0:
        return None
    closes = [float(c["close"]) for c in candles_15m]
    current = closes[-1]
    ema20 = ema(closes, 20)
    if current <= 0 or ema20 is None:
        return None

    if direction == LONG:
        anchors = [x for x in (support, ema20) if isinstance(x, (int, float)) and 0 < float(x) < current]
        if not anchors:
            return None
        # Nearest meaningful pullback reference below current price.
        entry = max(float(x) for x in anchors)
    else:
        anchors = [x for x in (resistance, ema20) if isinstance(x, (int, float)) and float(x) > current]
        if not anchors:
            return None
        entry = min(float(x) for x in anchors)

    distance_atr = abs(current - entry) / atr_value
    # Too far means the move is already extended. If price is already in-zone,
    # publish the setup and wait for a fresh 5m confirmation rather than chasing.
    if distance_atr > config.MAX_PULLBACK_DISTANCE_ATR:
        return None

    half_width = max(atr_value * config.PULLBACK_ZONE_HALF_WIDTH_ATR, entry * 0.0007)
    zone_low, zone_high = entry - half_width, entry + half_width
    # If price has already crossed the entire planned zone, do not issue a stale setup.
    if direction == LONG and current < zone_low:
        return None
    if direction == SHORT and current > zone_high:
        return None

    risk = make_risk_levels(direction, entry, atr_value, support, resistance)
    if not risk or risk["risk_pct"] > config.MAX_STOP_RISK_PCT:
        return None
    return {
        "direction": direction,
        "entry": float(entry),
        "zone_low": float(zone_low),
        "zone_high": float(zone_high),
        "risk": risk,
        "created_at": time.time(),
        "expires_at": time.time() + config.PULLBACK_SETUP_TTL_SECONDS,
        "current_at_setup": float(current),
        "atr_at_setup": float(atr_value),
    }


def setup_is_invalidated(setup: dict[str, Any], current_price: float, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    try:
        if now >= float(setup.get("expires_at", 0)):
            return True
        direction = str(setup["direction"])
        low, high = float(setup["zone_low"]), float(setup["zone_high"])
        atr_value = max(float(setup.get("atr_at_setup", 0)), 0.0)
    except (KeyError, TypeError, ValueError):
        return True
    if direction == LONG:
        return current_price < low - atr_value * config.PULLBACK_INVALIDATION_ATR
    if direction == SHORT:
        return current_price > high + atr_value * config.PULLBACK_INVALIDATION_ATR
    return True


def pullback_confirmed(
    direction: str,
    candles_5m: list[dict[str, float]],
    zone_low: float,
    zone_high: float,
    atr_value: float,
    not_before: float | None = None,
) -> bool:
    """Require a recent 5m wick into the zone and a directional close back out."""
    if len(candles_5m) < 2 or atr_value <= 0:
        return False
    midpoint = (zone_low + zone_high) / 2.0
    # Only the latest two closed 5m candles are eligible; stale touches cannot trigger.
    for candle in candles_5m[-2:]:
        if not_before is not None and float(candle.get("time", 0.0)) < not_before:
            continue
        low, high = float(candle["low"]), float(candle["high"])
        open_price, close = float(candle["open"]), float(candle["close"])
        touched = low <= zone_high and high >= zone_low
        if not touched:
            continue
        if direction == LONG and close > open_price and close >= midpoint and close <= zone_high + 0.55 * atr_value:
            return True
        if direction == SHORT and close < open_price and close <= midpoint and close >= zone_low - 0.55 * atr_value:
            return True
    return False


# ---------------------------------------------------------------------------
# Early entry: signal at the current price while the move is still young.
# ---------------------------------------------------------------------------
def early_triggers(direction: str, candles_5m: list[dict[str, float]],
                   candles_15m: list[dict[str, float]]) -> list[str]:
    """Return the early-move triggers that currently fire for this direction."""
    from analysis_engine import bollinger, ema_series, rsi, sma
    triggers: list[str] = []
    if direction not in (LONG, SHORT) or len(candles_5m) < 30 or len(candles_15m) < 40:
        return triggers
    lookback = max(3, int(config.EARLY_BREAK_LOOKBACK))
    closes5 = [float(c["close"]) for c in candles_5m]

    # 1) Micro-range break on either of the last two closed 5m candles.
    # (GitHub cron can start a few minutes late, so one candle is too narrow.)
    for back in (1, 2):
        idx = len(candles_5m) - back
        cand = candles_5m[idx]
        prior = candles_5m[idx - lookback:idx]
        if len(prior) < lookback:
            continue
        if direction == LONG and float(cand["close"]) > max(float(c["high"]) for c in prior):
            triggers.append("break_5m")
            break
        if direction == SHORT and float(cand["close"]) < min(float(c["low"]) for c in prior):
            triggers.append("break_5m")
            break

    # 2) 5m close crossing EMA9 within the last three candles.
    ema9 = ema_series(closes5, 9)
    if len(ema9) >= 4:
        offset = len(closes5) - len(ema9)
        for i in (-1, -2, -3, -4):
            c_now, c_prev = closes5[i], closes5[i - 1]
            e_now, e_prev = ema9[i], ema9[i - 1]
            if direction == LONG and c_now > e_now and c_prev <= e_prev:
                triggers.append("ema9_cross_5m")
                break
            if direction == SHORT and c_now < e_now and c_prev >= e_prev:
                triggers.append("ema9_cross_5m")
                break
        _ = offset

    # 3) RSI(5m) crossing 50 in direction within the last three candles.
    r_now = rsi(closes5)
    r_old = rsi(closes5[:-4])
    if r_now is not None and r_old is not None:
        if direction == LONG and r_old < 50 <= r_now:
            triggers.append("rsi_cross_50")
        if direction == SHORT and r_old > 50 >= r_now:
            triggers.append("rsi_cross_50")

    # 4) Squeeze release on 15m: tight Bollinger bandwidth then a directional expansion candle.
    closes15 = [float(c["close"]) for c in candles_15m]
    widths: list[float] = []
    for end in range(len(closes15) - 60, len(closes15) + 1):
        if end < 20:
            continue
        band = bollinger(closes15[:end])
        if band and band[1] > 0:
            widths.append((band[2] - band[0]) / band[1])
    if len(widths) >= 30:
        current_w = widths[-1]
        ranked = sorted(widths)
        pct_rank = ranked.index(current_w) / max(1, len(ranked) - 1)
        prev_w = min(widths[-6:-1]) if len(widths) > 6 else current_w
        last15 = candles_15m[-1]
        avg_range = sma([float(c["high"]) - float(c["low"]) for c in candles_15m[-21:-1]], 20) or 0.0
        expanding = (float(last15["high"]) - float(last15["low"])) > 1.2 * avg_range > 0
        directional = (last15["close"] > last15["open"]) if direction == LONG else (last15["close"] < last15["open"])
        if prev_w <= ranked[int(0.35 * (len(ranked) - 1))] and expanding and directional:
            triggers.append("squeeze_release_15m")
        _ = pct_rank
    return triggers


def make_early_entry(
    direction: str,
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    atr_value: float,
    support: float,
    resistance: float,
    live_price: float | None = None,
) -> dict[str, Any] | None:
    """Build an immediate entry plan; reject only stale/extended or unconfirmed moves."""
    if direction not in (LONG, SHORT) or len(candles_15m) < 30 or len(candles_5m) < 30:
        return None
    if not math.isfinite(atr_value) or atr_value <= 0:
        return None
    last_close = float(candles_5m[-1]["close"])
    entry = last_close
    if live_price and live_price > 0 and abs(live_price / last_close - 1.0) <= 0.01:
        entry = float(live_price)
    closes15 = [float(c["close"]) for c in candles_15m]
    ema20 = ema(closes15, 20)
    if ema20 is None or entry <= 0:
        return None
    atr_15m = atr(candles_15m) or atr_value
    atr_5m = atr(candles_5m) or atr_15m
    extension = abs(entry - ema20) / atr_15m if atr_15m > 0 else float("inf")
    if extension > config.EARLY_MAX_EXTENSION_ATR:
        return None

    triggers = early_triggers(direction, candles_5m, candles_15m)
    if len(triggers) < config.EARLY_MIN_TRIGGERS:
        return None

    vols = [float(c["volume"]) for c in candles_5m[:-2]]
    avg_vol = sum(vols[-20:]) / max(1, len(vols[-20:]))
    recent_vol = max(float(candles_5m[-1]["volume"]), float(candles_5m[-2]["volume"]))
    volume_ratio = recent_vol / avg_vol if avg_vol > 0 else 0.0
    if volume_ratio < config.EARLY_MIN_VOLUME_RATIO:
        return None

    # Do not chase a candle that is already a giant spike.
    last_range = float(candles_5m[-1]["high"]) - float(candles_5m[-1]["low"])
    if last_range > 2.5 * atr_5m:
        return None

    risk = make_risk_levels(direction, entry, atr_value, support, resistance)
    if not risk:
        return None
    now = time.time()
    return {
        "direction": direction, "entry": float(entry), "risk": risk,
        "triggers": triggers, "extension_atr": float(extension),
        "volume_ratio": float(volume_ratio), "created_at": now,
    }


def trade_cost_ratio(ticker: dict[str, Any], risk: dict[str, float]) -> tuple[float, float]:
    """Return (round_trip_cost_pct, cost_as_share_of_risk) using spread, fee and slippage."""
    bid, ask = ticker.get("bid"), ticker.get("ask")
    spread_pct = 0.0
    try:
        if bid and ask and float(bid) > 0 and float(ask) >= float(bid):
            spread_pct = (float(ask) - float(bid)) / ((float(ask) + float(bid)) / 2.0) * 100.0
    except (TypeError, ValueError):
        spread_pct = 0.0
    cost_pct = spread_pct + 2.0 * config.TAKER_FEE_PCT + config.ASSUMED_SLIPPAGE_PCT
    risk_pct = float(risk.get("risk_pct", 0.0) or 0.0)
    ratio = cost_pct / risk_pct if risk_pct > 0 else float("inf")
    return spread_pct, ratio
