"""Daily trend regime + 4h Donchian breakout and research-only quality filters.

The live signal defaults remain the original EMA50/EMA200 + Donchian20 rule.
Quality filters are opt-in so the backtest can compare them without silently
changing the live bot before out-of-sample evidence exists.
"""
from __future__ import annotations
from bisect import bisect_right
from statistics import median

BAR_4H = 4 * 60 * 60


def ema(values, period):
    out = [None] * len(values)
    if len(values) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    out[period - 1] = sum(values[:period]) / period
    for i in range(period, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def atr(rows, period=20):
    tr = []
    for i, row in enumerate(rows):
        if i == 0:
            tr.append(row["high"] - row["low"])
        else:
            previous_close = rows[i - 1]["close"]
            tr.append(max(row["high"] - row["low"],
                          abs(row["high"] - previous_close),
                          abs(row["low"] - previous_close)))
    return ema(tr, period)


def adx_di(rows, period=14):
    """Wilder ADX, +DI and -DI. Values are None until fully warmed up."""
    n = len(rows)
    adx = [None] * n
    plus_di = [None] * n
    minus_di = [None] * n
    if n < period * 2:
        return adx, plus_di, minus_di

    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i, row in enumerate(rows):
        if i == 0:
            tr[i] = row["high"] - row["low"]
            continue
        up = row["high"] - rows[i - 1]["high"]
        down = rows[i - 1]["low"] - row["low"]
        plus_dm[i] = up if up > down and up > 0 else 0.0
        minus_dm[i] = down if down > up and down > 0 else 0.0
        tr[i] = max(row["high"] - row["low"],
                    abs(row["high"] - rows[i - 1]["close"]),
                    abs(row["low"] - rows[i - 1]["close"]))

    smooth_tr = sum(tr[:period])
    smooth_plus = sum(plus_dm[:period])
    smooth_minus = sum(minus_dm[:period])
    dx = [None] * n

    def set_di(i):
        if smooth_tr <= 0:
            return
        pdi = 100.0 * smooth_plus / smooth_tr
        mdi = 100.0 * smooth_minus / smooth_tr
        plus_di[i], minus_di[i] = pdi, mdi
        denom = pdi + mdi
        if denom > 0:
            dx[i] = 100.0 * abs(pdi - mdi) / denom

    set_di(period - 1)
    for i in range(period, n):
        smooth_tr = smooth_tr - smooth_tr / period + tr[i]
        smooth_plus = smooth_plus - smooth_plus / period + plus_dm[i]
        smooth_minus = smooth_minus - smooth_minus / period + minus_dm[i]
        set_di(i)

    seed_end = 2 * period - 2
    seed = [x for x in dx[period - 1:seed_end + 1] if x is not None]
    if len(seed) != period:
        return adx, plus_di, minus_di
    adx[seed_end] = sum(seed) / period
    for i in range(seed_end + 1, n):
        if dx[i] is not None:
            adx[i] = ((adx[i - 1] * (period - 1)) + dx[i]) / period
    return adx, plus_di, minus_di


def aggregate_daily(rows4h):
    """Build UTC daily candles only from six distinct, contiguous 4h bars."""
    buckets = {}
    for row in rows4h:
        day = int(row["time"] // 86400) * 86400
        buckets.setdefault(day, []).append(row)
    out = []
    for day, group in sorted(buckets.items()):
        group = sorted(group, key=lambda x: x["time"])
        expected = [day + i * BAR_4H for i in range(6)]
        actual = [int(x["time"]) for x in group]
        if actual != expected:
            continue
        out.append({"time": day, "open": group[0]["open"],
                    "high": max(x["high"] for x in group),
                    "low": min(x["low"] for x in group),
                    "close": group[-1]["close"],
                    "volume": sum(float(x.get("volume", 0) or 0) for x in group)})
    return out


def _latest_completed_daily_index(daily_rows, four_hour_time):
    times = [int(row["time"]) for row in daily_rows]
    # A daily candle is usable only after its full 24-hour interval has closed.
    return bisect_right(times, int(four_hour_time) - 86400) - 1


def daily_bias(daily_rows, at_time):
    eligible = [r for r in daily_rows if r["time"] + 86400 <= at_time]
    closes = [r["close"] for r in eligible]
    e50, e200 = ema(closes, 50), ema(closes, 200)
    if not closes or e200[-1] is None:
        return 0
    if closes[-1] > e200[-1] and e50[-1] > e200[-1]:
        return 1
    if closes[-1] < e200[-1] and e50[-1] < e200[-1]:
        return -1
    return 0


def daily_bias_series(daily_rows, rows4h):
    closes = [r["close"] for r in daily_rows]
    e50, e200 = ema(closes, 50), ema(closes, 200)
    d_times = [int(r["time"]) for r in daily_rows]
    out = []
    for row in rows4h:
        j = bisect_right(d_times, int(row["time"]) - 86400) - 1
        if j < 0 or e200[j] is None:
            out.append(0)
        elif closes[j] > e200[j] and e50[j] > e200[j]:
            out.append(1)
        elif closes[j] < e200[j] and e50[j] < e200[j]:
            out.append(-1)
        else:
            out.append(0)
    return out


def daily_adx_di_series(daily_rows, rows4h, period=14):
    adx, plus_di, minus_di = adx_di(daily_rows, period)
    d_times = [int(r["time"]) for r in daily_rows]
    mapped = []
    for row in rows4h:
        j = bisect_right(d_times, int(row["time"]) - 86400) - 1
        if j < 0:
            mapped.append((None, None, None))
        else:
            mapped.append((adx[j], plus_di[j], minus_di[j]))
    return mapped


def volume_breakout_quality(rows4h, i, side, lookback=20, volume_multiple=1.2,
                            close_location_long=0.65, close_location_short=0.35):
    """Require relative volume and a close near the breakout candle's extreme."""
    if i < lookback:
        return False
    prior = [float(r.get("volume", 0) or 0) for r in rows4h[i - lookback:i]]
    current_volume = float(rows4h[i].get("volume", 0) or 0)
    base = median(prior) if prior else 0.0
    if base <= 0 or current_volume <= 0 or current_volume < base * volume_multiple:
        return False
    row = rows4h[i]
    candle_range = float(row["high"]) - float(row["low"])
    if candle_range <= 0:
        return False
    close_location = (float(row["close"]) - float(row["low"])) / candle_range
    if side == "LONG":
        return close_location >= close_location_long
    return close_location <= close_location_short


def adx_direction_quality(adx_value, plus_di, minus_di, side, min_adx=18.0):
    if adx_value is None or plus_di is None or minus_di is None:
        return False
    if adx_value < min_adx:
        return False
    return plus_di > minus_di if side == "LONG" else minus_di > plus_di


def signal_at(rows4h, daily_rows, i, channel=20, atr_period=20, atr_mult=3.0,
              atr_value=None, bias=None):
    """Signal on closed 4h candle i; entry is next candle open."""
    if i < max(channel, atr_period) + 1:
        return None
    row = rows4h[i]
    bias = daily_bias(daily_rows, row["time"]) if bias is None else bias
    if not bias:
        return None
    value_atr = atr(rows4h[:i + 1], atr_period)[-1] if atr_value is None else atr_value
    if value_atr is None or value_atr <= 0:
        return None
    previous = rows4h[i - channel:i]
    upper = max(x["high"] for x in previous)
    lower = min(x["low"] for x in previous)
    if bias == 1 and row["close"] > upper:
        return {"side": "LONG", "signal_time": row["time"], "entry_ref": row["close"],
                "stop": row["close"] - atr_mult * value_atr, "atr": value_atr, "channel": upper}
    if bias == -1 and row["close"] < lower:
        return {"side": "SHORT", "signal_time": row["time"], "entry_ref": row["close"],
                "stop": row["close"] + atr_mult * value_atr, "atr": value_atr, "channel": lower}
    return None


def stop_fill_price(side, stop_price, candle_open):
    """Conservative stop fill: use the worse opening gap when it crosses stop."""
    if side == "LONG" and candle_open < stop_price:
        return candle_open
    if side == "SHORT" and candle_open > stop_price:
        return candle_open
    return stop_price


def update_trailing_stop(side, current_stop, highest_close, lowest_close, atr_value, mult=3.0):
    if side == "LONG":
        return max(current_stop, highest_close - mult * atr_value)
    return min(current_stop, lowest_close + mult * atr_value)
