"""Entries: 1h/4h decide the direction, the 15m chart times the entry."""
from __future__ import annotations

import math
import time
from typing import Any

import config
from analysis_engine import LONG, SHORT, atr, ema, make_risk_levels


# ---------------------------------------------------------------------------
# Early entry: signal at the current price while the move is still young.
# ---------------------------------------------------------------------------
def early_triggers(direction: str, candles_15m: list[dict[str, float]]) -> list[str]:
    """15m entry triggers that currently fire for this direction."""
    from analysis_engine import bollinger, rsi, sma
    triggers: list[str] = []
    if direction not in (LONG, SHORT) or len(candles_15m) < 60:
        return triggers
    lookback = max(3, int(config.EARLY_BREAK_LOOKBACK))
    closes15 = [float(c["close"]) for c in candles_15m]

    # 1) Range break on either of the last two closed 15m candles.
    # (GitHub cron can start a few minutes late, so one candle is too narrow.)
    for back in (1, 2):
        idx = len(candles_15m) - back
        cand = candles_15m[idx]
        prior = candles_15m[idx - lookback:idx]
        if len(prior) < lookback:
            continue
        if direction == LONG and float(cand["close"]) > max(float(c["high"]) for c in prior):
            triggers.append("break_15m")
            break
        if direction == SHORT and float(cand["close"]) < min(float(c["low"]) for c in prior):
            triggers.append("break_15m")
            break

    # 2) RSI(15m) crossing 50 in the trade direction within the last few candles.
    r_now = rsi(closes15)
    r_old = rsi(closes15[:-4])
    if r_now is not None and r_old is not None:
        if direction == LONG and r_old < 50 <= r_now:
            triggers.append("rsi_cross_50_15m")
        if direction == SHORT and r_old > 50 >= r_now:
            triggers.append("rsi_cross_50_15m")

    # 3) Squeeze release on 15m: tight Bollinger bandwidth then a directional expansion candle.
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
        prev_w = min(widths[-6:-1]) if len(widths) > 6 else current_w
        last15 = candles_15m[-1]
        avg_range = sma([float(c["high"]) - float(c["low"]) for c in candles_15m[-21:-1]], 20) or 0.0
        expanding = (float(last15["high"]) - float(last15["low"])) > 1.2 * avg_range > 0
        directional = (last15["close"] > last15["open"]) if direction == LONG else (last15["close"] < last15["open"])
        if prev_w <= ranked[int(0.35 * (len(ranked) - 1))] and expanding and directional:
            triggers.append("squeeze_release_15m")
        _ = current_w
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
    extension = abs(entry - ema20) / atr_15m if atr_15m > 0 else float("inf")
    if extension > config.EARLY_MAX_EXTENSION_ATR:
        return None

    triggers = early_triggers(direction, candles_15m)
    if len(triggers) < config.EARLY_MIN_TRIGGERS:
        return None

    # Volume confirmation on 15m: one of the last two closed candles must beat the 20-candle average.
    vols = [float(c["volume"]) for c in candles_15m[:-2]]
    avg_vol = sum(vols[-20:]) / max(1, len(vols[-20:]))
    recent_vol = max(float(candles_15m[-1]["volume"]), float(candles_15m[-2]["volume"]))
    volume_ratio = recent_vol / avg_vol if avg_vol > 0 else 0.0
    if volume_ratio < config.EARLY_MIN_VOLUME_RATIO:
        return None

    # Do not chase a candle that is already a giant spike.
    last_range = float(candles_15m[-1]["high"]) - float(candles_15m[-1]["low"])
    if last_range > 2.5 * atr_15m:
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


def trade_cost_ratio(ticker: dict[str, Any], risk: dict[str, float],
                     entry_type: str = "MARKET") -> tuple[float, float]:
    """Return (observed spread %, estimated cost share of 1R).

    Conservative exit assumption: the remaining position closes as Taker.
    A resting LIMIT entry is treated as Maker (0%); a MARKET entry is Taker.
    """
    bid, ask = ticker.get("bid"), ticker.get("ask")
    spread_pct = 0.0
    try:
        if bid and ask and float(bid) > 0 and float(ask) >= float(bid):
            spread_pct = (float(ask) - float(bid)) / ((float(ask) + float(bid)) / 2.0) * 100.0
    except (TypeError, ValueError):
        spread_pct = 0.0
    entry_fee_sides = 0.0 if str(entry_type or "MARKET").upper() == "LIMIT" else config.TAKER_FEE_PCT
    cost_pct = spread_pct + entry_fee_sides + config.TAKER_FEE_PCT + config.ASSUMED_SLIPPAGE_PCT
    risk_pct = float(risk.get("risk_pct", 0.0) or 0.0)
    ratio = cost_pct / risk_pct if risk_pct > 0 else float("inf")
    return spread_pct, ratio


def make_pullback_limit_entry(
    direction: str,
    candles_15m: list[dict[str, float]],
    atr_value: float,
    support: float,
    resistance: float,
    live_price: float,
    risk_atr: float | None = None,
    risk_support: float | None = None,
    risk_resistance: float | None = None,
) -> dict[str, Any] | None:
    """Build one optional retest limit plan from the nearest 15m S/R level.

    This is a pending advisory setup, not an exchange order. It is eligible only
    when the level is close enough to be realistically retested within the
    no time-based expiry and far enough from the live price to be a genuine
    pullback rather than an accidental market entry.
    """
    if direction not in (LONG, SHORT) or len(candles_15m) < 20:
        return None
    if not math.isfinite(atr_value) or atr_value <= 0 or live_price <= 0:
        return None

    buffer = max(atr_value * config.LIMIT_ENTRY_BUFFER_ATR, live_price * 0.0002)
    if direction == LONG:
        if not (0 < support < live_price):
            return None
        entry = support + buffer
        gap = live_price - entry
    else:
        if not (resistance > live_price and math.isfinite(resistance)):
            return None
        entry = resistance - buffer
        gap = entry - live_price

    if entry <= 0 or gap <= 0:
        return None
    distance_atr = gap / atr_value
    if not (config.LIMIT_MIN_DISTANCE_ATR <= distance_atr <= config.LIMIT_MAX_DISTANCE_ATR):
        return None

    # The pullback distance is measured with 15m ATR; the protective stop is
    # calculated with the slower 1h ATR and 1h/4h structure.
    stop_atr = float(risk_atr) if risk_atr is not None else atr_value
    stop_support = float(risk_support) if risk_support is not None else support
    stop_resistance = float(risk_resistance) if risk_resistance is not None else resistance
    risk = make_risk_levels(direction, entry, stop_atr, stop_support, stop_resistance)
    if not risk:
        return None

    # The latest completed 15m candle must remain on the confirmed side of the
    # entry level; this avoids placing a retest order after the setup is already
    # invalidated.
    last_close = float(candles_15m[-1]["close"])
    if direction == LONG and last_close <= entry:
        return None
    if direction == SHORT and last_close >= entry:
        return None

    return {
        "direction": direction,
        "entry": float(entry),
        "risk": risk,
        "distance_atr": float(distance_atr),
        "created_at": time.time(),
    }
