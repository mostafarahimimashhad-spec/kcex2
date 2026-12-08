"""Support/resistance + trend strategy.

Analysis: 1h and 4h (levels + trend). Entry timing: 15m.
Returns either an EARLY signal (price already at the level and 15m confirms)
or a LIMIT signal (price is approaching a strong level: place a limit order there).
"""
import config

LONG, SHORT = "LONG", "SHORT"


def ema(values, period):
    if len(values) < period:
        return None
    alpha = 2 / (period + 1)
    value = sum(values[:period]) / period
    for x in values[period:]:
        value = alpha * x + (1 - alpha) * value
    return value


def atr(candles, period=14):
    if len(candles) < period + 1:
        return 0.0
    tr = []
    for i in range(1, len(candles)):
        c, p = candles[i], candles[i - 1]
        tr.append(max(c["high"] - c["low"], abs(c["high"] - p["close"]), abs(c["low"] - p["close"])))
    return sum(tr[-period:]) / period


def trend(candles):
    closes = [float(c["close"]) for c in candles]
    e20, e50 = ema(closes, 20), ema(closes, 50)
    if e20 is None or e50 is None:
        return 0
    if closes[-1] > e20 > e50:
        return 1
    if closes[-1] < e20 < e50:
        return -1
    return 0


def pivots(candles, key, left=3, right=3):
    vals = [float(c[key]) for c in candles]
    out = []
    for i in range(left, len(vals) - right):
        window = vals[i - left:i + right + 1]
        extreme = max(window) if key == "high" else min(window)
        if vals[i] == extreme and window.count(extreme) == 1:
            out.append(vals[i])
    return out


def zones(h1, h4, tol):
    """Cluster pivot highs/lows of 1h (weight 1) and 4h (weight 2) into levels."""
    pts = []
    for candles, w in ((h1[-200:], 1), (h4[-120:], 2)):
        for key in ("high", "low"):
            pts += [(p, w) for p in pivots(candles, key)]
    pts.sort()
    groups = []
    for p, w in pts:
        if groups and p - groups[-1]["last"] <= tol:
            g = groups[-1]
            g["sum"] += p * w
            g["w"] += w
            g["last"] = p
        else:
            groups.append({"sum": p * w, "w": w, "last": p})
    return [{"price": g["sum"] / g["w"], "score": g["w"]} for g in groups]


def _confirm(k, d, level, a1):
    """15m confirmation using closed candles only."""
    if len(k) < 4:
        return False
    recent = k[-3:]
    if d == LONG:
        touched = any(c["low"] <= level + 0.25 * a1 for c in recent)
        broken = any(c["close"] < level - 0.3 * a1 for c in recent)
    else:
        touched = any(c["high"] >= level - 0.25 * a1 for c in recent)
        broken = any(c["close"] > level + 0.3 * a1 for c in recent)
    if not touched or broken:
        return False
    last, prev = k[-1], k[-2]
    span = max(last["high"] - last["low"], 1e-12)
    if d == LONG:
        return last["close"] > last["open"] and (
            last["close"] > prev["high"] or (last["close"] - last["low"]) / span >= 0.5)
    return last["close"] < last["open"] and (
        last["close"] < prev["low"] or (last["high"] - last["close"]) / span >= 0.5)


def analyze(c15, c1h, c4h):
    """Return (setup | None, reject_reason). Last candle of each list may be unfinished."""
    if len(c15) < 60 or len(c1h) < 120 or len(c4h) < 60:
        return None, "no_data"
    k, h1, h4 = c15[:-1], c1h[:-1], c4h[:-1]
    price = float(c15[-1]["close"])
    a1 = atr(h1)
    if price <= 0 or a1 <= 0:
        return None, "no_data"

    t1, t4 = trend(h1), trend(h4)
    if t4 == 1 and t1 >= 0:
        d = LONG
    elif t4 == -1 and t1 <= 0:
        d = SHORT
    else:
        return None, "no_trend"
    s = 1 if d == LONG else -1

    tol = max(0.35 * a1, price * 0.001)
    zs = zones(h1, h4, tol)
    if d == LONG:
        cands = [z for z in zs if z["price"] < price and z["score"] >= config.MIN_LEVEL_SCORE]
        level = max(cands, key=lambda z: z["price"]) if cands else None
        opp = [z for z in zs if z["price"] > price]
        target = min(opp, key=lambda z: z["price"]) if opp else None
    else:
        cands = [z for z in zs if z["price"] > price and z["score"] >= config.MIN_LEVEL_SCORE]
        level = min(cands, key=lambda z: z["price"]) if cands else None
        opp = [z for z in zs if z["price"] < price]
        target = max(opp, key=lambda z: z["price"]) if opp else None
    if not level:
        return None, "no_level"

    lvl = level["price"]
    dist = abs(price - lvl)
    if dist <= config.NEAR_ATR * a1:
        if not _confirm(k, d, lvl, a1):
            return None, "no_confirmation"
        kind = "EARLY"
        entry = price
        extreme = min(c["low"] for c in k[-3:]) if d == LONG else max(c["high"] for c in k[-3:])
        base = min(lvl, extreme) if d == LONG else max(lvl, extreme)
        sl = base - s * config.SL_BUFFER_ATR * a1
    elif dist <= config.LIMIT_MAX_ATR * a1:
        kind = "LIMIT"
        entry = lvl + s * config.LIMIT_OFFSET_ATR * a1
        sl = lvl - s * config.SL_BUFFER_ATR * a1
    else:
        return None, "far_from_level"

    risk = abs(entry - sl)
    risk_pct = risk / entry * 100
    if risk <= 0 or not (config.MIN_RISK_PCT <= risk_pct <= config.MAX_RISK_PCT):
        return None, "risk_out_of_range"
    if target:
        tp = target["price"] - s * 0.1 * a1
        if (tp - entry) * s <= 0:
            return None, "no_room"
    else:
        tp = entry + s * 2 * risk
    rr = abs(tp - entry) / risk
    if rr < config.MIN_RR:
        return None, "rr_low"

    return {
        "kind": kind, "direction": d, "entry": entry, "sl": sl, "tp": tp,
        "rr": round(rr, 2), "risk_pct": round(risk_pct, 2),
        "level": lvl, "level_score": level["score"],
        "target_level": target["price"] if target else None,
        "trend_1h": t1, "trend_4h": t4, "atr_1h": a1, "price": price,
    }, None
