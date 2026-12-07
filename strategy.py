from math import isfinite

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
        c, p = candles[i], candles[i-1]
        tr.append(max(c["high"]-c["low"], abs(c["high"]-p["close"]), abs(c["low"]-p["close"])))
    return sum(tr[-period:]) / period

def rsi(closes, period=14):
    if len(closes) <= period:
        return 50.0
    changes = [closes[i]-closes[i-1] for i in range(len(closes)-period, len(closes))]
    up = sum(max(x, 0) for x in changes)/period
    down = sum(max(-x, 0) for x in changes)/period
    return 100.0 if down == 0 and up else 50.0 if down == up == 0 else 100-100/(1+up/down)

def confirmed_pivots(candles, key, left=3, right=3):
    vals = [float(c[key]) for c in candles]
    result = []
    for i in range(left, len(vals)-right):
        window = vals[i-left:i+right+1]
        if vals[i] == (max(window) if key == "high" else min(window)) and window.count(vals[i]) == 1:
            result.append((i, vals[i]))
    return result

def _cluster_levels(values, tolerance):
    groups = []
    for value in sorted(values):
        if not groups or value-groups[-1][-1] > tolerance:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [(sum(g)/len(g), len(g)) for g in groups]

def levels(c1h, c15, price, atr_value):
    tolerance = max(atr_value*0.4, price*0.001)
    lows, highs = [], []
    for candles in (c1h[-150:], c15[-120:]):
        lows += [v for _,v in confirmed_pivots(candles, "low") if v < price]
        highs += [v for _,v in confirmed_pivots(candles, "high") if v > price]
    supports, resistances = _cluster_levels(lows, tolerance), _cluster_levels(highs, tolerance)
    support = max(supports, key=lambda x:x[0]) if supports else (None, 0)
    resistance = min(resistances, key=lambda x:x[0]) if resistances else (None, 0)
    return support, resistance, tolerance

def trend(candles):
    closes = [float(c["close"]) for c in candles]
    e20, e50 = ema(closes,20), ema(closes,50)
    if e20 is None or e50 is None: return 0
    return 1 if closes[-1] > e20 > e50 else -1 if closes[-1] < e20 < e50 else 0

def _entry(c15, direction):
    c, p = c15[-1], c15[-2]
    span = max(c["high"]-c["low"], 1e-12)
    bullish = c["close"] > c["open"] and (c["close"]-c["low"])/span >= .62
    bearish = c["close"] < c["open"] and (c["high"]-c["close"])/span >= .62
    micro = c["close"] > p["high"] if direction == "LONG" else c["close"] < p["low"]
    engulf = (direction == "LONG" and p["close"] < p["open"] and c["close"] > c["open"]
              and c["open"] <= p["close"] and c["close"] >= p["open"]) or (
              direction == "SHORT" and p["close"] > p["open"] and c["close"] < c["open"]
              and c["open"] >= p["close"] and c["close"] <= p["open"])
    return bullish or bearish if False else ((bullish if direction=="LONG" else bearish) or micro or engulf), micro

def analyze(c5, c15, c1h, c4h):
    if min(len(c5),len(c15),len(c1h),len(c4h)) < 60: return None
    price = c15[-1]["close"]
    a = atr(c1h)
    if not a or price <= 0: return None
    sup, res, tol = levels(c1h,c15,price,a)
    s, st = sup; r, rt = res
    t1, t4 = trend(c1h), trend(c4h)
    cls = [x["close"] for x in c1h]
    rv = rsi(cls)
    recent_lows = [x["low"] for x in c15[-21:-1]]
    recent_highs = [x["high"] for x in c15[-21:-1]]
    sweep_up = bool(recent_lows and c15[-1]["low"] < min(recent_lows) and price > min(recent_lows))
    sweep_down = bool(recent_highs and c15[-1]["high"] > max(recent_highs) and price < max(recent_highs))
    vavg = sum(x["volume"] for x in c15[-21:-1])/20
    vr = c15[-1]["volume"]/vavg if vavg > 0 else 0
    candidates=[]
    for d,sign in (("LONG",1),("SHORT",-1)):
        near = (s is not None and price-s <= max(a, tol) and price >= s) if d=="LONG" else (r is not None and r-price <= max(a,tol) and price <= r)
        swept = sweep_up if d=="LONG" else sweep_down
        entry_ok, micro = _entry(c15,d)
        aligned = t1==sign and t4==sign
        # Reversal requires a meaningful nearby level and evidence of rejection/sweep.
        reversal = near and (swept or entry_ok)
        # Continuation requires aligned higher timeframes and a pullback into the
        # prior structure zone; avoid chasing an extended candle.
        continuation = aligned and near and entry_ok
        if not entry_ok or not (reversal or continuation): continue
        kind = "REVERSAL" if reversal and (swept or not aligned) else "CONTINUATION"
        level_touches = st if d=="LONG" else rt
        level_score = 16 + min(9, level_touches*2) if near else 0
        structure_score = 20 if swept else 15 if aligned else 10
        entry_score = 15 + (5 if micro else 0)
        volume_score = min(10,max(0,5+(vr-1)*5))
        momentum_ok = (42 <= rv <= 72) if d=="LONG" else (28 <= rv <= 58)
        momentum_score = 10 if momentum_ok else 5
        tf_score = 10 if aligned else 6 if t1==sign else 3
        quality = min(100,level_score+structure_score+entry_score+volume_score+momentum_score+tf_score)
        if quality < 75: continue
        # Structural invalidation plus ATR safety buffer.
        sl = (s-0.25*a) if d=="LONG" and s else (r+0.25*a) if d=="SHORT" and r else (price-sign*1.5*a)
        risk = abs(price-sl)
        if risk <= 0 or risk/price > .06: continue
        tp = price + sign*max(1.7*risk, 1.5*a)
        candidates.append({"symbol_direction":d,"setup":kind,"quality":round(quality,1),
            "entry":price,"sl":sl,"tp":tp,"support":s,"resistance":r,"atr":a,
            "rsi":round(rv,1),"volume_ratio":round(vr,2),"trend_1h":t1,"trend_4h":t4,
            "sweep":swept,"micro_break":micro})
    return max(candidates,key=lambda x:x["quality"]) if candidates else None
