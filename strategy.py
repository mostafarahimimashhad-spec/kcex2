"""SHORT-only trend + high-volume support-break + retest strategy.
All decisions use completed candles. No fees/slippage are applied by design.
"""
from __future__ import annotations
from statistics import mean


def ema(values, period):
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1)
    out = sum(values[:period]) / period
    for x in values[period:]:
        out = alpha * x + (1 - alpha) * out
    return out


def atr(candles, period=14):
    if len(candles) < period + 1:
        return 0.0
    tr = []
    for i in range(1, len(candles)):
        p, c = candles[i-1], candles[i]
        tr.append(max(c['high']-c['low'], abs(c['high']-p['close']), abs(c['low']-p['close'])))
    return mean(tr[-period:])


def trend_down(candles):
    closes = [c['close'] for c in candles]
    e20, e50 = ema(closes, 20), ema(closes, 50)
    return e20 is not None and closes[-1] < e20 < e50


def breakout_level(candles, lookback=20):
    """Prior support; current breakout candle is deliberately excluded."""
    if len(candles) < lookback + 2:
        return None
    return min(c['low'] for c in candles[-lookback-1:-1])


def find_setup(c15, c1h, c4h, i, *, lookback=20, volume_mult=1.8,
               retest_bars=8, retest_atr=0.20, stop_atr=0.50, rr=2.0):
    """At index i, detect prior confirmed breakdown and a bearish retest entry.
    Breakout must occur 1..retest_bars bars ago. Uses only data <= i.
    """
    if i < max(lookback + 25, 55) or len(c1h) < 60 or len(c4h) < 60:
        return None
    if not trend_down(c1h) or not trend_down(c4h):
        return None
    a = atr(c15[:i+1])
    if a <= 0:
        return None
    last = c15[i]
    start = max(lookback, i - retest_bars)
    for b in range(i-1, start-1, -1):
        hist = c15[:b+1]
        level = breakout_level(hist, lookback)
        if level is None:
            continue
        br = c15[b]
        prior_vols = [x['volume'] for x in c15[max(0,b-20):b]]
        if len(prior_vols) < 15 or mean(prior_vols) <= 0:
            continue
        body = br['open'] - br['close']
        span = max(br['high'] - br['low'], 1e-12)
        # Strong close below support, bearish candle and relative volume expansion.
        if not (br['close'] < level - 0.05 * a and br['close'] < br['open']
                and body / span >= 0.45
                and br['volume'] >= mean(prior_vols) * volume_mult):
            continue
        # Retest after breakdown: price trades near broken support and rejects it.
        if last['high'] < level - retest_atr*a or last['high'] > level + retest_atr*a:
            continue
        if not (last['close'] < last['open'] and last['close'] < level
                and (last['high'] - last['close']) / max(last['high']-last['low'],1e-12) >= 0.55):
            continue
        entry = last['close']
        # Stop above the retest candle and broken support with ATR buffer.
        stop = max(last['high'], level) + stop_atr*a
        risk = stop-entry
        if risk <= 0 or risk/entry > 0.08:
            continue
        target = entry - rr*risk
        return {'direction':'SHORT','entry':entry,'sl':stop,'tp':target,
                'level':level,'breakout_index':b,'entry_index':i,
                'volume_ratio':br['volume']/mean(prior_vols),
                'atr':a,'rr':rr}
    return None
