"""Higher-timeframe trend gates taken from classic systematic trend-following.

* ema200   - price on the right side of the 200-period EMA of 1h candles and the
             EMA sloping the same way (Paul Tudor Jones "200-day MA" rule, shortened).
* tsmom    - time-series momentum: the sign of the 24h / 72h / 168h returns agrees
             with the trade (Moskowitz-Ooi-Pedersen; Hurst-Ooi-Pedersen).
* donchian - price in the favourable part of the 55-bar Donchian channel
             (Turtle System 2 trend position).
* btc      - for altcoins, BTC's own 1h trend (EMA200) agrees with the trade.
"""
from __future__ import annotations

from typing import Any

import config
from analysis_engine import LONG, SHORT, ema_series

GATE_NAMES = ("ema200", "tsmom", "donchian", "btc", "4h")


def _closes(candles: list[dict[str, float]]) -> list[float]:
    return [float(c["close"]) for c in candles]


def _ema200_ok(direction: str, closes: list[float]) -> bool:
    if len(closes) < 215:
        return False
    series = ema_series(closes, 200)
    if len(series) < 13:
        return False
    price, now, before = closes[-1], series[-1], series[-13]
    if direction == LONG:
        return price > now and now >= before
    return price < now and now <= before


def _tsmom(direction: str, closes: list[float]) -> tuple[bool, int]:
    if len(closes) < 170:
        return False, 0
    agree = 0
    aligned_long_horizon = False
    for hours in (24, 72, 168):
        past = closes[-1 - hours]
        if past <= 0:
            continue
        ret = closes[-1] / past - 1.0
        ok = ret > 0 if direction == LONG else ret < 0
        if ok:
            agree += 1
            if hours == 168:
                aligned_long_horizon = True
    return (agree >= config.TSMOM_MIN_AGREE and aligned_long_horizon), agree


def _donchian_ok(direction: str, candles: list[dict[str, float]]) -> bool:
    n = int(config.DONCHIAN_LEN)
    if len(candles) < n + 1:
        return False
    window = candles[-n - 1:-1]
    high = max(float(c["high"]) for c in window)
    low = min(float(c["low"]) for c in window)
    if high <= low:
        return False
    position = (float(candles[-1]["close"]) - low) / (high - low)
    if direction == LONG:
        return position >= config.DONCHIAN_MIN_POSITION
    return position <= 1.0 - config.DONCHIAN_MIN_POSITION


def trend_features(direction: str, candles_1h: list[dict[str, float]],
                   btc_candles_1h: list[dict[str, float]] | None,
                   is_btc_like: bool) -> dict[str, bool]:
    """Evaluate every gate for this direction; missing data counts as not confirmed."""
    if direction not in (LONG, SHORT):
        return {name: False for name in GATE_NAMES}
    closes = _closes(candles_1h)
    tsmom_ok, _ = _tsmom(direction, closes)
    if is_btc_like:
        btc_ok = True
    elif btc_candles_1h:
        btc_ok = _ema200_ok(direction, _closes(btc_candles_1h))
    else:
        btc_ok = False
    from professional_engine import resample_4h
    candles_4h = resample_4h(candles_1h)
    closes_4h = _closes(candles_4h)
    ema20_4h = ema_series(closes_4h, 20) if len(closes_4h) >= 20 else []
    ema50_4h = ema_series(closes_4h, 50) if len(closes_4h) >= 50 else []
    if ema20_4h and ema50_4h:
        four_hour_ok = (
            closes_4h[-1] > ema20_4h[-1] > ema50_4h[-1]
            if direction == LONG else
            closes_4h[-1] < ema20_4h[-1] < ema50_4h[-1]
        )
    else:
        four_hour_ok = False
    return {
        "ema200": _ema200_ok(direction, closes),
        "tsmom": tsmom_ok,
        "donchian": _donchian_ok(direction, candles_1h),
        "btc": btc_ok,
        "4h": four_hour_ok,
    }


def required_gates() -> list[str]:
    names = [x.strip().lower() for x in str(config.TREND_GATE_SET).split(",") if x.strip()]
    return [n for n in names if n in GATE_NAMES]


def passes(features: dict[str, bool], names: list[str] | None = None) -> bool:
    names = required_gates() if names is None else names
    return all(features.get(n, False) for n in names)
