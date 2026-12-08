"""Price-only multi-timeframe trend regime used by the active signal pipeline.

The active strategy deliberately does not use indicator ballots, BOS/CHoCH, or
SMC voting to choose direction. It compares price change and linear price slope
on completed 4h and 1h candles; both timeframes must agree.
"""
from __future__ import annotations

from typing import Any

from analysis_engine import LONG, SHORT, NEUTRAL


def _closes(candles: list[dict[str, float]]) -> list[float]:
    out: list[float] = []
    for candle in candles:
        try:
            value = float(candle["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if value > 0 and value == value and abs(value) != float("inf"):
            out.append(value)
    return out


def timeframe_trend(candles: list[dict[str, float]], lookback_bars: int,
                    min_change_pct: float = 0.35) -> dict[str, Any]:
    """Classify trend from price-only net change + least-squares slope.

    This is not a pattern/structure detector and uses no technical indicators.
    Requiring the cumulative move and regression slope to agree makes a single
    final spike insufficient to label a trend.
    """
    closes = _closes(candles)
    n = max(8, int(lookback_bars))
    if len(closes) < n:
        return {"direction": NEUTRAL, "strength": 0.0,
                "net_change_pct": 0.0, "slope_change_pct": 0.0}

    sample = closes[-n:]
    first, last = sample[0], sample[-1]
    if first <= 0 or last <= 0:
        return {"direction": NEUTRAL, "strength": 0.0,
                "net_change_pct": 0.0, "slope_change_pct": 0.0}

    net_change_pct = (last / first - 1.0) * 100.0
    mean_y = sum(sample) / len(sample)
    mean_x = (n - 1) / 2.0
    denominator = sum((i - mean_x) ** 2 for i in range(n))
    slope = (sum((i - mean_x) * (value - mean_y)
                 for i, value in enumerate(sample)) / denominator) if denominator else 0.0
    slope_change_pct = slope * (n - 1) / mean_y * 100.0 if mean_y > 0 else 0.0

    threshold = max(0.0, float(min_change_pct))
    if net_change_pct >= threshold and slope_change_pct >= threshold:
        direction = LONG
    elif net_change_pct <= -threshold and slope_change_pct <= -threshold:
        direction = SHORT
    else:
        direction = NEUTRAL

    strength = max(0.0, min(100.0,
        max(abs(net_change_pct), abs(slope_change_pct)) * 8.0))
    if direction == NEUTRAL:
        strength *= 0.30
    return {
        "direction": direction,
        "strength": strength,
        "net_change_pct": net_change_pct,
        "slope_change_pct": slope_change_pct,
    }


def aligned_trend(candles_1h: list[dict[str, float]]) -> dict[str, Any]:
    """Require price trend on 20 completed 4h candles and 48 completed 1h bars."""
    from professional_engine import resample_4h

    one_hour = timeframe_trend(candles_1h, lookback_bars=48, min_change_pct=0.35)
    candles_4h = resample_4h(candles_1h)
    four_hour = timeframe_trend(candles_4h, lookback_bars=20, min_change_pct=0.50)
    d4 = four_hour["direction"]
    d1 = one_hour["direction"]
    direction = d4 if d4 in (LONG, SHORT) and d1 == d4 else NEUTRAL
    return {
        "direction": direction,
        "4h": d4,
        "1h": d1,
        "4h_strength": float(four_hour.get("strength", 0.0)),
        "1h_strength": float(one_hour.get("strength", 0.0)),
        "4h_change_pct": float(four_hour.get("net_change_pct", 0.0)),
        "1h_change_pct": float(one_hour.get("net_change_pct", 0.0)),
        "candles_4h": candles_4h,
    }


# Legacy public names kept so older tests/integrations don't break. The live
# pipeline does not consult the legacy indicator/Donchian/TSMOM gates.
GATE_NAMES = ("ema200", "tsmom", "donchian", "btc", "4h")


def trend_features(direction: str, candles_1h: list[dict[str, float]],
                   btc_candles_1h: list[dict[str, float]] | None,
                   is_btc_like: bool) -> dict[str, bool]:
    features = {name: False for name in GATE_NAMES}
    if direction not in (LONG, SHORT):
        return features
    aligned = aligned_trend(candles_1h)
    features["4h"] = aligned["direction"] == direction
    features["btc"] = bool(is_btc_like or (btc_candles_1h and aligned_trend(btc_candles_1h)["direction"] == direction))
    return features


def required_gates() -> list[str]:
    return ["4h"]


def passes(features: dict[str, bool], names: list[str] | None = None) -> bool:
    names = required_gates() if names is None else names
    return all(features.get(name, False) for name in names)
