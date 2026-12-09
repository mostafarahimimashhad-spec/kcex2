"""Two-part decision council.

PART 1 - TREND VOTERS (direction deciders). Every voter answers LONG / SHORT /
NEUTRAL from real candle or order-flow data. A direction is chosen only if its
share of all valid voters (neutral votes stay in the denominator) reaches the
consensus threshold (default 60%).

PART 2 - SUPPORTING COMPONENTS (useful evidence: news, funding, volume quality,
candle patterns, divergences, levels, session ...). They never choose the
direction. Each answers +1 (supports the chosen direction), -1 (opposes) or 0.
The Telegram card only shows the percentage that agree.

Sources that this project cannot read for free (on-chain, options GEX,
liquidation heat-maps, ETF flows, DXY ...) are NOT faked: they are simply absent.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

from analysis_engine import LONG, SHORT, NEUTRAL
import indicators as ind
from professional_engine import resample_4h

Vote = str | None


def sgn(x: float | None, dead: float = 0.0) -> Vote:
    if x is None or x != x:
        return None
    return LONG if x > dead else SHORT if x < -dead else NEUTRAL


def _last(series: list, k: int = 1):
    return series[-k] if len(series) >= k else None


# --------------------------------------------------------------------------- #
# PART 1 - per-timeframe trend voters
# --------------------------------------------------------------------------- #
def _v_ema(fast: int, slow: int):
    def f(c, cl):
        a, b = _last(ind.ema_list(cl, fast)), _last(ind.ema_list(cl, slow))
        return None if a is None or b is None else sgn(a - b)
    return f


def _v_price_ema(p: int):
    def f(c, cl):
        e = _last(ind.ema_list(cl, p))
        return None if e is None else sgn(cl[-1] - e)
    return f


def _v_sma_20_50(c, cl):
    a, b = _last(ind.sma_list(cl, 20)), _last(ind.sma_list(cl, 50))
    return None if a is None or b is None else sgn(a - b)


def _v_macd_line(c, cl):
    line, sig, _ = ind.macd_parts(cl)
    return None if line[-1] is None or sig[-1] is None else sgn(line[-1] - sig[-1])


def _v_macd_zero(c, cl):
    line, _, _ = ind.macd_parts(cl)
    return sgn(line[-1])


def _v_macd_hist(c, cl):
    _, _, h = ind.macd_parts(cl)
    if len(h) < 2 or h[-1] is None or h[-2] is None:
        return None
    if h[-1] > 0 and h[-1] >= h[-2]:
        return LONG
    if h[-1] < 0 and h[-1] <= h[-2]:
        return SHORT
    return NEUTRAL


def _v_rsi_trend(c, cl):
    r = _last(ind.rsi_list(cl))
    return None if r is None else sgn(r - 50, 2.0)


def _v_rsi_mom(c, cl):
    r = ind.rsi_list(cl)
    if len(r) < 5 or r[-1] is None or r[-4] is None:
        return None
    return sgn(r[-1] - r[-4], 1.0)


def _v_adx(c, cl):
    d = ind.dmi_adx(c)
    if d is None:
        return None
    pdi, mdi, adx = d
    return NEUTRAL if adx < 15 else sgn(pdi - mdi)


def _v_supertrend(c, cl):
    d = ind.supertrend_dir(c)
    return None if d is None else (LONG if d > 0 else SHORT)


def _v_psar(c, cl):
    d = ind.psar_dir(c)
    return None if d is None else (LONG if d > 0 else SHORT)


def _v_aroon(c, cl):
    a = ind.aroon(c)
    return None if a is None else sgn(a[0] - a[1], 10.0)


def _v_vortex(c, cl):
    v = ind.vortex(c)
    return None if v is None else sgn(v[0] - v[1])


def _v_trix(c, cl):
    t = ind.trix_last(cl)
    return None if t is None else sgn(t[0])


def _v_hma(c, cl):
    h = ind.hma_series(cl, 21)
    return None if len(h) < 2 else sgn(h[-1] - h[-2])


def _v_linreg(c, cl):
    s = ind.linreg_slope_pct(cl, 30)
    return None if s is None else sgn(s, 0.05)


def _v_donchian(c, cl):
    if len(c) < 21:
        return None
    hh = max(ind.highs(c[-21:-1]))
    ll = min(ind.lows(c[-21:-1]))
    if hh <= ll:
        return None
    pos = (cl[-1] - ll) / (hh - ll)
    return LONG if pos > 0.55 else SHORT if pos < 0.45 else NEUTRAL


def _v_structure(c, cl):
    if len(c) < 30:
        return None
    ph = ind.pivots(ind.highs(c), 3, 2, True)
    pl = ind.pivots(ind.lows(c), 3, 2, False)
    if len(ph) < 2 or len(pl) < 2:
        return None
    h, l = ind.highs(c), ind.lows(c)
    hh, hl = h[ph[-1]] > h[ph[-2]], l[pl[-1]] > l[pl[-2]]
    lh, ll = h[ph[-1]] < h[ph[-2]], l[pl[-1]] < l[pl[-2]]
    return LONG if hh and hl else SHORT if lh and ll else NEUTRAL


def _v_roc(c, cl):
    return None if len(cl) < 14 or cl[-13] <= 0 else sgn(cl[-1] / cl[-13] - 1.0)


def _v_cci(c, cl):
    return sgn(ind.cci(c))


def _v_ichi_tk(c, cl):
    i = ind.ichimoku(c)
    return None if i is None else sgn(i[0] - i[1])


def _v_ichi_cloud(c, cl):
    i = ind.ichimoku(c)
    if i is None:
        return None
    top, bot = max(i[2], i[3]), min(i[2], i[3])
    return LONG if cl[-1] > top else SHORT if cl[-1] < bot else NEUTRAL


def _v_vwap(c, cl):
    v = ind.vwap_calc(c, 48)
    return None if v is None else sgn(cl[-1] - v)


def _v_obv(c, cl):
    o = ind.obv_list(c)
    return None if len(o) < 12 else sgn(o[-1] - o[-11])


def _v_cmf(c, cl):
    return sgn(ind.cmf(c), 0.02)


def _v_mfi(c, cl):
    m = ind.mfi(c)
    return None if m is None else sgn(m - 50, 2.0)


def _v_ha(c, cl):
    h = ind.heikin_ashi_last(c)
    return None if h is None else sgn(h[1] - h[0])


def _v_keltner(c, cl):
    e = _last(ind.ema_list(cl, 20))
    a = _last(ind.atr_list(c, 10))
    if e is None or a is None:
        return None
    return LONG if cl[-1] > e + 0.5 * a else SHORT if cl[-1] < e - 0.5 * a else NEUTRAL


def _v_bbp(c, cl):
    e = _last(ind.ema_list(cl, 13))
    return None if e is None else sgn((float(c[-1]["high"]) - e) + (float(c[-1]["low"]) - e))


def _v_awesome(c, cl):
    med = [(float(x["high"]) + float(x["low"])) / 2 for x in c]
    a, b = _last(ind.sma_list(med, 5)), _last(ind.sma_list(med, 34))
    return None if a is None or b is None else sgn(a - b)


def _v_cmo(c, cl):
    if len(cl) < 15:
        return None
    ups = sum(max(cl[i] - cl[i - 1], 0) for i in range(len(cl) - 14, len(cl)))
    dns = sum(max(cl[i - 1] - cl[i], 0) for i in range(len(cl) - 14, len(cl)))
    return sgn(ups - dns)


def _v_stoch(c, cl):
    if len(c) < 14:
        return None
    hh, ll = max(ind.highs(c[-14:])), min(ind.lows(c[-14:]))
    if hh <= ll:
        return None
    return sgn((cl[-1] - ll) / (hh - ll) * 100 - 50, 5.0)


def _v_elder(c, cl):
    e = ind.ema_list(cl, 13)
    _, _, h = ind.macd_parts(cl)
    if len(e) < 2 or e[-1] is None or e[-2] is None or len(h) < 2 or h[-1] is None or h[-2] is None:
        return None
    up = e[-1] > e[-2] and h[-1] > h[-2]
    dn = e[-1] < e[-2] and h[-1] < h[-2]
    return LONG if up else SHORT if dn else NEUTRAL


TF_VOTERS: dict[str, Callable[[list, list], Vote]] = {
    "ema_9_21": _v_ema(9, 21), "ema_20_50": _v_ema(20, 50), "ema_50_200": _v_ema(50, 200),
    "price_ema20": _v_price_ema(20), "price_ema50": _v_price_ema(50), "sma_20_50": _v_sma_20_50,
    "macd_line": _v_macd_line, "macd_zero": _v_macd_zero, "macd_hist": _v_macd_hist,
    "rsi_trend": _v_rsi_trend, "rsi_momentum": _v_rsi_mom, "adx_dmi": _v_adx,
    "supertrend": _v_supertrend, "parabolic_sar": _v_psar, "aroon": _v_aroon,
    "vortex": _v_vortex, "trix": _v_trix, "hma_slope": _v_hma, "linreg_slope": _v_linreg,
    "donchian_position": _v_donchian, "swing_structure": _v_structure, "roc": _v_roc,
    "cci": _v_cci, "ichimoku_tk": _v_ichi_tk, "ichimoku_cloud": _v_ichi_cloud,
    "vwap_position": _v_vwap, "obv_trend": _v_obv, "cmf": _v_cmf, "mfi": _v_mfi,
    "heikin_ashi": _v_ha, "keltner_position": _v_keltner, "bull_bear_power": _v_bbp,
    "awesome_osc": _v_awesome, "cmo": _v_cmo, "stochastic": _v_stoch, "elder_impulse": _v_elder,
}
FAST_SUBSET = ("ema_9_21", "ema_20_50", "macd_line", "rsi_trend", "supertrend",
               "vwap_position", "parabolic_sar", "adx_dmi")


def _run(fn: Callable, c: list, cl: list) -> Vote:
    try:
        return fn(c, cl)
    except Exception:  # a broken indicator must never break the scan
        return None


def build_trend_votes(c5: list, c15: list, c1h: list, ticker: dict[str, Any] | None = None,
                      flow: dict[str, Any] | None = None, oi_change: float | None = None,
                      fast_only: bool = False) -> dict[str, Vote]:
    votes: dict[str, Vote] = {}
    min_len = 40
    if len(c5) >= min_len:
        cl5 = ind.closes(c5)
        for name in FAST_SUBSET:
            votes[f"5m:{name}"] = _run(TF_VOTERS[name], c5, cl5)
    if len(c15) >= min_len:
        cl15 = ind.closes(c15)
        for name, fn in TF_VOTERS.items():
            votes[f"15m:{name}"] = _run(fn, c15, cl15)
    if fast_only:
        return votes
    c4h = resample_4h(c1h) if len(c1h) >= 8 else []
    for tf, rows in (("1h", c1h), ("4h", c4h)):
        if len(rows) >= min_len:
            cl = ind.closes(rows)
            for name, fn in TF_VOTERS.items():
                votes[f"{tf}:{name}"] = _run(fn, rows, cl)

    # Multi-timeframe alignment (all three charts must agree).
    for key in ("ema_20_50", "macd_line", "swing_structure"):
        parts = [votes.get(f"{tf}:{key}") for tf in ("15m", "1h", "4h")]
        if any(p is None for p in parts):
            votes[f"mtf:{key}"] = None
        else:
            votes[f"mtf:{key}"] = parts[0] if parts[0] in (LONG, SHORT) and len(set(parts)) == 1 else NEUTRAL

    # Real order-flow feeds only (missing feed -> no vote).
    flow = flow or {}
    try:
        cvd = flow.get("cvd_ratio")
        if cvd is not None:
            x = float(cvd)
            votes["flow:cvd"] = LONG if x > 0.55 else SHORT if x < 0.45 else NEUTRAL
        depth = flow.get("depth_imbalance")
        if depth is not None:
            votes["flow:bid_ask_imbalance"] = sgn(float(depth), 0.05)
        taker = flow.get("taker_buy_sell_ratio")
        if taker is not None:
            x = float(taker)
            votes["flow:taker_buy_sell"] = LONG if x > 1.05 else SHORT if x < 0.95 else NEUTRAL
        if oi_change is not None and len(c1h) >= 2:
            x = float(oi_change)
            votes["flow:oi_price_trend"] = NEUTRAL if abs(x) < 1.0 else sgn(float(c1h[-1]["close"]) - float(c1h[-2]["close"]))
    except (TypeError, ValueError):
        pass
    return votes


def summarize_trend(votes: dict[str, Vote], threshold: float = 60.0, min_voters: int = 50) -> dict[str, Any]:
    valid = [v for v in votes.values() if v is not None]
    n = len(valid)
    longs, shorts = valid.count(LONG), valid.count(SHORT)
    neutral = valid.count(NEUTRAL)
    lp = longs / n * 100.0 if n else 0.0
    sp = shorts / n * 100.0 if n else 0.0
    direction = NEUTRAL
    if n >= min_voters:
        direction = LONG if lp >= threshold else SHORT if sp >= threshold else NEUTRAL
    return {"direction": direction, "long_pct": lp, "short_pct": sp,
            "neutral_pct": neutral / n * 100.0 if n else 0.0, "valid": n,
            "total_slots": len(votes), "threshold": threshold,
            "passed": direction in (LONG, SHORT)}


def group_share(votes: dict[str, Vote], direction: str, prefixes: tuple[str, ...]) -> float:
    vals = [v for k, v in votes.items() if v is not None and k.split(":", 1)[0] in prefixes]
    return vals.count(direction) / len(vals) * 100.0 if vals else 0.0


# --------------------------------------------------------------------------- #
# PART 2 - supporting components (+1 supports / -1 opposes / 0 neutral / None n/a)
# --------------------------------------------------------------------------- #
def _num(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _body(x): return abs(float(x["close"]) - float(x["open"]))
def _rng(x): return max(1e-12, float(x["high"]) - float(x["low"]))
def _green(x): return float(x["close"]) > float(x["open"])
def _red(x): return float(x["close"]) < float(x["open"])


def _pat_engulf(c) -> int:
    if len(c) < 4:
        return 0
    p, k = c[-3], c[-2]
    po, pc, ko, kc = float(p["open"]), float(p["close"]), float(k["open"]), float(k["close"])
    if _red(p) and _green(k) and kc >= po and ko <= pc:
        return 1
    if _green(p) and _red(k) and kc <= po and ko >= pc:
        return -1
    return 0


def _pat_pin(c) -> int:
    if len(c) < 3:
        return 0
    k = c[-2]
    body, rng = _body(k), _rng(k)
    lower = min(float(k["open"]), float(k["close"])) - float(k["low"])
    upper = float(k["high"]) - max(float(k["open"]), float(k["close"]))
    if lower >= 2 * body and lower / rng >= 0.6:
        return 1
    if upper >= 2 * body and upper / rng >= 0.6:
        return -1
    return 0


def _pat_star(c) -> int:
    if len(c) < 5:
        return 0
    a, b, k = c[-4], c[-3], c[-2]
    small = _body(b) <= 0.35 * _rng(b)
    mid_a = (float(a["open"]) + float(a["close"])) / 2
    if _red(a) and small and _green(k) and float(k["close"]) > mid_a and _body(a) > 0.5 * _rng(a):
        return 1
    if _green(a) and small and _red(k) and float(k["close"]) < mid_a and _body(a) > 0.5 * _rng(a):
        return -1
    return 0


def _pat_three(c) -> int:
    if len(c) < 5:
        return 0
    a, b, k = c[-4], c[-3], c[-2]
    if all(_green(x) for x in (a, b, k)) and float(b["close"]) > float(a["close"]) and float(k["close"]) > float(b["close"]):
        return 1
    if all(_red(x) for x in (a, b, k)) and float(b["close"]) < float(a["close"]) and float(k["close"]) < float(b["close"]):
        return -1
    return 0


def _pat_inside(c) -> int:
    if len(c) < 5:
        return 0
    m, i, k = c[-4], c[-3], c[-2]
    inside = float(i["high"]) <= float(m["high"]) and float(i["low"]) >= float(m["low"])
    if inside and float(k["close"]) > float(m["high"]):
        return 1
    if inside and float(k["close"]) < float(m["low"]):
        return -1
    return 0


def _rel(p: int, d: int) -> int:
    return 0 if p == 0 else (1 if p == d else -1)


def _unfilled_fvg(c, price: float, atr_v: float, d: int) -> int:
    """+1 if a nearby unfilled FVG backs the direction, -1 if one blocks it."""
    sub = c[-40:]
    sup = blk = False
    for i in range(2, len(sub)):
        hi0, lo0 = float(sub[i - 2]["high"]), float(sub[i - 2]["low"])
        lo2, hi2 = float(sub[i]["low"]), float(sub[i]["high"])
        later = sub[i + 1:]
        if lo2 > hi0:  # bullish gap [hi0, lo2]
            if not any(float(x["low"]) <= hi0 for x in later) and 0 <= price - lo2 <= 1.5 * atr_v:
                sup = True
        if hi2 < lo0:  # bearish gap [hi2, lo0]
            if not any(float(x["high"]) >= lo0 for x in later) and 0 <= hi2 - price <= 1.5 * atr_v:
                blk = True
    if d == 1:
        return 1 if sup else -1 if blk else 0
    return 1 if blk else -1 if sup else 0


def _sweep(c, d: int) -> int:
    if len(c) < 26:
        return 0
    prior = c[-24:-3]
    lo, hi = min(ind.lows(prior)), max(ind.highs(prior))
    for k in c[-3:-1]:
        if float(k["low"]) < lo and float(k["close"]) > lo:
            return 1 if d == 1 else -1
        if float(k["high"]) > hi and float(k["close"]) < hi:
            return -1 if d == 1 else 1
    return 0


def _bos(c, d: int) -> int:
    if len(c) < 23:
        return 0
    prior = c[-22:-2]
    hi, lo, cl = max(ind.highs(prior)), min(ind.lows(prior)), float(c[-2]["close"])
    p = 1 if cl > hi else -1 if cl < lo else 0
    return _rel(p, d)


def _volume_profile(c1h) -> tuple[float, float, float] | None:
    sub = c1h[-100:]
    if len(sub) < 40:
        return None
    lo, hi = min(ind.lows(sub)), max(ind.highs(sub))
    if hi <= lo:
        return None
    bins = 40
    step = (hi - lo) / bins
    vol = [0.0] * bins
    for x in sub:
        tp = (float(x["high"]) + float(x["low"]) + float(x["close"])) / 3
        vol[min(bins - 1, int((tp - lo) / step))] += max(0.0, float(x.get("volume", 0) or 0))
    total = sum(vol)
    if total <= 0:
        return None
    poc = max(range(bins), key=lambda i: vol[i])
    a = b = poc
    acc = vol[poc]
    while acc < 0.7 * total and (a > 0 or b < bins - 1):
        up = vol[b + 1] if b < bins - 1 else -1
        dn = vol[a - 1] if a > 0 else -1
        if up >= dn:
            b += 1
            acc += vol[b]
        else:
            a -= 1
            acc += vol[a]
    return lo + (poc + 0.5) * step, lo + a * step, lo + (b + 1) * step


def _day_levels(c1h, now: float) -> tuple[float, float, float] | None:
    if not c1h:
        return None
    today = int(float(c1h[-1]["time"])) // 86400
    prev = [x for x in c1h if int(float(x["time"])) // 86400 == today - 1]
    cur = [x for x in c1h if int(float(x["time"])) // 86400 == today]
    if not prev or not cur:
        return None
    return max(ind.highs(prev)), min(ind.lows(prev)), float(cur[0]["open"])


def _vol_ratio(c) -> float | None:
    if len(c) < 22:
        return None
    avg = sum(ind.vols(c[-22:-2])) / 20
    return float(c[-2].get("volume", 0) or 0) / avg if avg > 0 else None


def build_support_votes(ctx: dict[str, Any], direction: str) -> dict[str, int | None]:
    """Each value: +1 supports `direction`, -1 opposes, 0 neutral, None = no data."""
    d = 1 if direction == LONG else -1
    c5, c15, c1h = ctx.get("c5") or [], ctx.get("c15") or [], ctx.get("c1h") or []
    tk, flow, intel = ctx.get("ticker") or {}, ctx.get("flow") or {}, ctx.get("intel") or {}
    mkt = ctx.get("market") or {}
    price = _num(ctx.get("price")) or (float(c15[-1]["close"]) if c15 else 0.0)
    atr15 = _num(ctx.get("atr15")) or 0.0
    now = float(ctx.get("now") or time.time())
    out: dict[str, int | None] = {}

    def put(name: str, fn: Callable[[], int | None]) -> None:
        try:
            out[name] = fn()
        except Exception:
            out[name] = None

    # --- news / sentiment ---------------------------------------------------
    def news():
        if not intel or int(intel.get("headline_count", 0) or 0) == 0:
            return None
        s = _num(intel.get("score")) or 0.0
        return 0 if abs(s) < 0.2 else (1 if s * d > 0 else -1)
    put("news_sentiment", news)
    put("no_critical_news", lambda: None if not intel or int(intel.get("headline_count", 0) or 0) == 0
        else (-1 if intel.get("critical_bearish") and d == 1 else 1))

    def fng():
        f = intel.get("fear_greed") if isinstance(intel, dict) else None
        v = _num(f.get("value")) if isinstance(f, dict) else None
        if v is None:
            return None
        if v >= 80:
            return -d
        if v <= 20:
            return d
        return 0
    put("fear_greed_contrarian", fng)

    # --- derivatives crowding ---------------------------------------------------
    def funding():
        f = _num(tk.get("funding_rate"))
        f = f if f is not None else _num(flow.get("funding_rate"))
        if f is None:
            return None
        crowd = 1 if f >= 0.0004 else -1 if f <= -0.0004 else 0
        return 0 if crowd == 0 else (-1 if crowd == d else 1)
    put("funding_not_crowded", funding)

    def oi():
        x = _num(flow.get("oi_change_pct"))
        x = x if x is not None else _num(ctx.get("oi_change"))
        if x is None or len(c1h) < 2:
            return None
        if abs(x) < 1.0:
            return 0
        move = 1 if float(c1h[-1]["close"]) > float(c1h[-2]["close"]) else -1
        return (1 if move == d else -1) if x > 0 else 0
    put("open_interest_confirms", oi)

    def ls():
        r = _num(flow.get("long_short_ratio"))
        if r is None:
            return None
        crowd = 1 if r >= 1.8 else -1 if r <= 0.55 else 0
        return 0 if crowd == 0 else (-1 if crowd == d else 1)
    put("long_short_not_crowded", ls)

    def spread():
        b, a = _num(tk.get("bid")), _num(tk.get("ask"))
        if not b or not a or b <= 0 or a < b:
            return None
        sp = (a - b) / ((a + b) / 2) * 100
        return 1 if sp < 0.05 else -1 if sp > 0.15 else 0
    put("tight_spread", spread)

    def liq():
        t = _num(tk.get("turnover_usdt"))
        m = _num(ctx.get("min_turnover")) or 1.0
        return None if t is None else (1 if t >= 3 * m else 0)
    put("deep_liquidity", liq)

    # --- volume quality -----------------------------------------------------------
    for tf, rows in (("15m", c15), ("1h", c1h)):
        def vr(rows=rows):
            r = _vol_ratio(rows)
            if r is None:
                return None
            if r < 1.2:
                return 0
            return 1 if (_green(rows[-2]) == (d == 1)) else -1
        put(f"{tf}_volume_confirms", vr)

        def vt(rows=rows):
            if len(rows) < 25:
                return None
            v = ind.vols(rows)
            a5, a20 = sum(v[-6:-1]) / 5, sum(v[-25:-5]) / 20
            if a20 <= 0:
                return None
            return 1 if a5 / a20 >= 1.1 else -1 if a5 / a20 <= 0.7 else 0
        put(f"{tf}_volume_rising", vt)

        def climax(rows=rows):
            r = _vol_ratio(rows)
            if r is None:
                return None
            k = rows[-2]
            wick = (float(k["high"]) - max(float(k["open"]), float(k["close"]))) if d == 1 else (min(float(k["open"]), float(k["close"])) - float(k["low"]))
            return -1 if r >= 3.0 and wick / _rng(k) >= 0.45 else 0
        put(f"{tf}_no_volume_climax", climax)

    # --- momentum health / not-extended --------------------------------------------
    for tf, rows in (("15m", c15), ("1h", c1h)):
        def rs(rows=rows):
            r = _last(ind.rsi_list(ind.closes(rows))) if len(rows) > 20 else None
            if r is None:
                return None
            r = r if d == 1 else 100 - r
            return 1 if r < 68 else -1 if r > 78 else 0
        put(f"{tf}_rsi_not_extreme", rs)

        def bb(rows=rows):
            cl = ind.closes(rows)
            if len(cl) < 21:
                return None
            w = cl[-20:]
            m = sum(w) / 20
            sd = math.sqrt(sum((x - m) ** 2 for x in w) / 20)
            if sd <= 0:
                return None
            z = (cl[-1] - m) / sd * d
            return 1 if z < 1.6 else -1 if z > 2.2 else 0
        put(f"{tf}_bollinger_not_stretched", bb)

        def ext(rows=rows):
            e = _last(ind.ema_list(ind.closes(rows), 20)) if len(rows) > 25 else None
            a = _last(ind.atr_list(rows, 14)) if len(rows) > 20 else None
            if e is None or not a:
                return None
            x = (float(rows[-1]["close"]) - e) / a * d
            return 1 if x <= 1.2 else -1 if x > 2.5 else 0
        put(f"{tf}_not_extended_from_ema20", ext)

        def zs(rows=rows):
            z = ind.zscore(ind.closes(rows), 50)
            return None if z is None else (1 if z * d < 1.8 else -1 if z * d > 2.6 else 0)
        put(f"{tf}_zscore_ok", zs)

    def atr_regime():
        a = _last(ind.atr_list(c1h, 14)) if len(c1h) > 20 else None
        if not a or price <= 0:
            return None
        p = a / price * 100
        return 1 if 0.25 <= p <= 4.0 else -1 if p > 8.0 else 0
    put("volatility_regime_ok", atr_regime)

    def chop():
        v = ind.choppiness(c1h, 14) if len(c1h) > 20 else None
        return None if v is None else (1 if v < 45 else -1 if v > 61 else 0)
    put("1h_trending_not_choppy", chop)

    def adx_strength():
        a = ind.dmi_adx(c1h) if len(c1h) > 40 else None
        return None if a is None else (1 if a[2] > 22 else -1 if a[2] < 15 else 0)
    put("1h_adx_strength", adx_strength)

    def er():
        v = ind.efficiency_ratio(ind.closes(c1h), 14) if len(c1h) > 20 else None
        return None if v is None else (1 if v > 0.30 else -1 if v < 0.15 else 0)
    put("1h_efficiency_ratio", er)

    # --- levels / structure ---------------------------------------------------------
    def room():
        lvl = _num(ctx.get("resistance")) if d == 1 else _num(ctx.get("support"))
        if lvl is None or atr15 <= 0 or not math.isfinite(lvl) or lvl <= 0:
            return None
        gap = abs(lvl - price) / atr15
        return 1 if gap >= 3 else -1 if gap < 1.2 else 0
    put("room_to_next_level", room)
    put("15m_break_of_structure", lambda: _bos(c15, d) if len(c15) > 30 else None)
    put("1h_break_of_structure", lambda: _bos(c1h, d) if len(c1h) > 30 else None)
    put("15m_liquidity_sweep", lambda: _sweep(c15, d) if len(c15) > 30 else None)
    put("1h_liquidity_sweep", lambda: _sweep(c1h, d) if len(c1h) > 30 else None)
    put("15m_fair_value_gap", lambda: _unfilled_fvg(c15, price, atr15, d) if len(c15) > 45 and atr15 > 0 else None)

    def prem_disc():
        if len(c1h) < 50:
            return None
        hi, lo = max(ind.highs(c1h[-48:])), min(ind.lows(c1h[-48:]))
        if hi <= lo:
            return None
        pos = (price - lo) / (hi - lo)
        pos = pos if d == 1 else 1 - pos
        return 1 if pos < 0.45 else -1 if pos > 0.85 else 0
    put("premium_discount", prem_disc)

    vp = _volume_profile(c1h)
    put("price_vs_poc", lambda: None if vp is None else (1 if (price - vp[0]) * d > 0 else -1))
    put("price_vs_value_area", lambda: None if vp is None else (
        (1 if d == 1 else -1) if price > vp[2] else ((-1 if d == 1 else 1) if price < vp[1] else 0)))

    dl = _day_levels(c1h, now)
    put("daily_open_bias", lambda: None if dl is None else (1 if (price - dl[2]) * d > 0 else -1))
    put("previous_day_levels", lambda: None if dl is None else (
        (1 if d == 1 else -1) if price > dl[0] else ((-1 if d == 1 else 1) if price < dl[1] else 0)))

    # --- candlestick patterns (last closed candles) ---------------------------------
    for tf, rows in (("15m", c15), ("1h", c1h)):
        for pname, pf in (("engulfing", _pat_engulf), ("pin_bar", _pat_pin), ("star", _pat_star),
                          ("three_candles", _pat_three), ("inside_bar_break", _pat_inside)):
            put(f"{tf}_{pname}", lambda pf=pf, rows=rows: _rel(pf(rows), d) if len(rows) > 6 else None)

    # --- divergences ---------------------------------------------------------------------
    for tf, rows in (("15m", c15), ("1h", c1h)):
        def rdiv(rows=rows):
            if len(rows) < 60:
                return None
            return _rel(ind.divergence(rows, ind.rsi_list(ind.closes(rows))), d)
        put(f"{tf}_rsi_divergence", rdiv)
    put("1h_macd_divergence", lambda: None if len(c1h) < 70 else _rel(ind.divergence(c1h, ind.macd_parts(ind.closes(c1h))[2]), d))
    put("1h_obv_divergence", lambda: None if len(c1h) < 70 else _rel(ind.divergence(c1h, ind.obv_list(c1h)), d))

    # --- time / session ---------------------------------------------------------------------
    t = time.gmtime(now)

    def session():
        if t.tm_wday >= 5:
            return -1
        return 1 if 7 <= t.tm_hour < 21 else 0 if 5 <= t.tm_hour < 7 or 21 <= t.tm_hour < 23 else -1
    put("liquid_session", session)

    def settle():
        m = t.tm_hour % 8 * 60 + t.tm_min
        return -1 if m >= 8 * 60 - 10 or m <= 5 else 0
    put("away_from_funding_settlement", settle)

    # --- market context (never Bitcoin) --------------------------------------------------------
    def rel_strength():
        ch, med = _num(tk.get("change_pct")), _num(mkt.get("median_change"))
        if ch is None or med is None:
            return None
        diff = (ch - med) * d
        return 1 if diff > 1.0 else -1 if diff < -1.0 else 0
    put("relative_strength_vs_market", rel_strength)

    def breadth():
        b = _num(mkt.get("breadth_pct"))
        if b is None:
            return None
        b = b if d == 1 else 100 - b
        return 1 if b >= 55 else -1 if b <= 40 else 0
    put("market_breadth", breadth)

    def chase():
        ch = _num(tk.get("change_pct"))
        if ch is None:
            return None
        return -1 if ch * d > 25 else 1 if 0 < ch * d <= 12 else 0
    put("not_chasing_24h_move", chase)

    return out


def summarize_support(votes: dict[str, int | None]) -> dict[str, Any]:
    valid = [v for v in votes.values() if v is not None]
    pos, neg = valid.count(1), valid.count(-1)
    opinionated = pos + neg
    return {
        "total_slots": len(votes), "valid": len(valid), "active": opinionated,
        "positive": pos, "negative": neg,
        "agree_pct": pos / opinionated * 100.0 if opinionated else 0.0,
        "oppose_pct": neg / opinionated * 100.0 if opinionated else 0.0,
    }
