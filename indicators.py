"""Pure indicator math (no network). Every function returns None when data is short."""
from __future__ import annotations

import math
from typing import Sequence


def closes(c): return [float(x["close"]) for x in c]
def highs(c): return [float(x["high"]) for x in c]
def lows(c): return [float(x["low"]) for x in c]
def opens(c): return [float(x["open"]) for x in c]
def vols(c): return [max(0.0, float(x.get("volume", 0.0) or 0.0)) for x in c]


def sma_list(v: Sequence[float], p: int) -> list[float | None]:
    out: list[float | None] = [None] * len(v)
    if len(v) < p:
        return out
    s = sum(v[:p])
    out[p - 1] = s / p
    for i in range(p, len(v)):
        s += v[i] - v[i - p]
        out[i] = s / p
    return out


def ema_list(v: Sequence[float], p: int) -> list[float | None]:
    out: list[float | None] = [None] * len(v)
    if len(v) < p:
        return out
    a = 2.0 / (p + 1.0)
    cur = sum(v[:p]) / p
    out[p - 1] = cur
    for i in range(p, len(v)):
        cur = a * v[i] + (1 - a) * cur
        out[i] = cur
    return out


def wma_last(v: Sequence[float], p: int, end: int | None = None) -> float | None:
    end = len(v) if end is None else end
    if end < p:
        return None
    w = v[end - p:end]
    den = p * (p + 1) / 2
    return sum((i + 1) * x for i, x in enumerate(w)) / den


def hma_series(v: Sequence[float], p: int = 21) -> list[float]:
    half, root = max(2, p // 2), max(2, int(math.sqrt(p)))
    raw: list[float] = []
    for i in range(p, len(v) + 1):
        a, b = wma_last(v, half, i), wma_last(v, p, i)
        if a is not None and b is not None:
            raw.append(2 * a - b)
    out: list[float] = []
    for i in range(root, len(raw) + 1):
        w = wma_last(raw, root, i)
        if w is not None:
            out.append(w)
    return out


def rsi_list(v: Sequence[float], p: int = 14) -> list[float | None]:
    out: list[float | None] = [None] * len(v)
    if len(v) <= p:
        return out
    g = l = 0.0
    for i in range(1, p + 1):
        d = v[i] - v[i - 1]
        g += max(d, 0.0)
        l += max(-d, 0.0)
    g /= p
    l /= p
    out[p] = 100.0 if l == 0 else 100.0 - 100.0 / (1 + g / l)
    for i in range(p + 1, len(v)):
        d = v[i] - v[i - 1]
        g = (g * (p - 1) + max(d, 0.0)) / p
        l = (l * (p - 1) + max(-d, 0.0)) / p
        out[i] = 100.0 if l == 0 else 100.0 - 100.0 / (1 + g / l)
    return out


def true_ranges(c) -> list[float]:
    out = [float(c[0]["high"]) - float(c[0]["low"])] if c else []
    for i in range(1, len(c)):
        h, l, pc = float(c[i]["high"]), float(c[i]["low"]), float(c[i - 1]["close"])
        out.append(max(h - l, abs(h - pc), abs(l - pc)))
    return out


def atr_list(c, p: int = 14) -> list[float | None]:
    tr = true_ranges(c)
    out: list[float | None] = [None] * len(c)
    if len(tr) <= p:
        return out
    cur = sum(tr[1:p + 1]) / p
    out[p] = cur
    for i in range(p + 1, len(tr)):
        cur = (cur * (p - 1) + tr[i]) / p
        out[i] = cur
    return out


def macd_parts(v: Sequence[float]):
    """Return (line, signal, hist) lists aligned to v (None where undefined)."""
    f, s = ema_list(v, 12), ema_list(v, 26)
    line = [(a - b) if a is not None and b is not None else None for a, b in zip(f, s)]
    valid = [x for x in line if x is not None]
    if len(valid) < 9:
        return line, [None] * len(v), [None] * len(v)
    start = len(line) - len(valid)
    sig_v = ema_list(valid, 9)
    sig = [None] * start + sig_v
    hist = [(a - b) if a is not None and b is not None else None for a, b in zip(line, sig)]
    return line, sig, hist


def dmi_adx(c, p: int = 14):
    """Return (+DI, -DI, ADX) for the latest bar or None."""
    n = len(c)
    if n < p * 2 + 2:
        return None
    pdm, mdm, tr = [], [], true_ranges(c)
    for i in range(1, n):
        up = float(c[i]["high"]) - float(c[i - 1]["high"])
        dn = float(c[i - 1]["low"]) - float(c[i]["low"])
        pdm.append(up if up > dn and up > 0 else 0.0)
        mdm.append(dn if dn > up and dn > 0 else 0.0)
    tr = tr[1:]
    sp, sm, st = sum(pdm[:p]), sum(mdm[:p]), sum(tr[:p])
    dxs = []
    pdi = mdi = 0.0
    for i in range(p, len(tr) + 1):
        if i > p:
            sp = sp - sp / p + pdm[i - 1]
            sm = sm - sm / p + mdm[i - 1]
            st = st - st / p + tr[i - 1]
        if st <= 0:
            continue
        pdi, mdi = 100 * sp / st, 100 * sm / st
        s = pdi + mdi
        dxs.append(100 * abs(pdi - mdi) / s if s > 0 else 0.0)
    if len(dxs) < p:
        return None
    adx = sum(dxs[:p]) / p
    for d in dxs[p:]:
        adx = (adx * (p - 1) + d) / p
    return pdi, mdi, adx


def supertrend_dir(c, p: int = 10, mult: float = 3.0) -> int | None:
    """+1 / -1 direction of Supertrend on the last bar."""
    a = atr_list(c, p)
    if len(c) < p + 5 or a[-1] is None:
        return None
    fub = flb = None
    direction = 1
    prev_close = float(c[0]["close"])
    for i in range(len(c)):
        if a[i] is None:
            prev_close = float(c[i]["close"])
            continue
        hl2 = (float(c[i]["high"]) + float(c[i]["low"])) / 2
        ub, lb = hl2 + mult * a[i], hl2 - mult * a[i]
        if fub is None:
            fub, flb = ub, lb
        else:
            fub = ub if ub < fub or prev_close > fub else fub
            flb = lb if lb > flb or prev_close < flb else flb
        close = float(c[i]["close"])
        if direction == 1 and close < flb:
            direction = -1
        elif direction == -1 and close > fub:
            direction = 1
        prev_close = close
    return direction


def psar_dir(c, step: float = 0.02, max_step: float = 0.2) -> int | None:
    if len(c) < 10:
        return None
    h, l = highs(c), lows(c)
    up = h[1] >= h[0]
    sar = l[0] if up else h[0]
    ep = h[1] if up else l[1]
    af = step
    for i in range(2, len(c)):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, max_step)
        else:
            sar = max(sar, h[i - 1], h[i - 2])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, max_step)
    return 1 if up else -1


def aroon(c, p: int = 25):
    if len(c) < p + 1:
        return None
    w = c[-(p + 1):]
    hi = max(range(len(w)), key=lambda i: float(w[i]["high"]))
    lo = min(range(len(w)), key=lambda i: float(w[i]["low"]))
    return 100.0 * hi / p, 100.0 * lo / p


def vortex(c, p: int = 14):
    if len(c) < p + 2:
        return None
    vp = vm = tr = 0.0
    for i in range(len(c) - p, len(c)):
        vp += abs(float(c[i]["high"]) - float(c[i - 1]["low"]))
        vm += abs(float(c[i]["low"]) - float(c[i - 1]["high"]))
        tr += max(float(c[i]["high"]) - float(c[i]["low"]),
                  abs(float(c[i]["high"]) - float(c[i - 1]["close"])),
                  abs(float(c[i]["low"]) - float(c[i - 1]["close"])))
    return (vp / tr, vm / tr) if tr > 0 else None


def trix_last(v: Sequence[float], p: int = 15) -> tuple[float, float] | None:
    e1 = [x for x in ema_list(v, p) if x is not None]
    e2 = [x for x in ema_list(e1, p) if x is not None]
    e3 = [x for x in ema_list(e2, p) if x is not None]
    if len(e3) < 3 or e3[-2] == 0 or e3[-3] == 0:
        return None
    return (e3[-1] / e3[-2] - 1) * 100, (e3[-2] / e3[-3] - 1) * 100


def linreg_slope_pct(v: Sequence[float], n: int = 30) -> float | None:
    if len(v) < n:
        return None
    s = v[-n:]
    mean_y, mean_x = sum(s) / n, (n - 1) / 2.0
    den = sum((i - mean_x) ** 2 for i in range(n))
    if den == 0 or mean_y <= 0:
        return None
    slope = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(s)) / den
    return slope * (n - 1) / mean_y * 100.0


def cci(c, p: int = 20) -> float | None:
    if len(c) < p:
        return None
    tp = [(float(x["high"]) + float(x["low"]) + float(x["close"])) / 3 for x in c[-p:]]
    m = sum(tp) / p
    md = sum(abs(x - m) for x in tp) / p
    return (tp[-1] - m) / (0.015 * md) if md > 0 else 0.0


def mfi(c, p: int = 14) -> float | None:
    if len(c) < p + 1:
        return None
    pos = neg = 0.0
    for i in range(len(c) - p, len(c)):
        tp = (float(c[i]["high"]) + float(c[i]["low"]) + float(c[i]["close"])) / 3
        pt = (float(c[i - 1]["high"]) + float(c[i - 1]["low"]) + float(c[i - 1]["close"])) / 3
        flow = tp * max(0.0, float(c[i].get("volume", 0) or 0))
        if tp > pt:
            pos += flow
        elif tp < pt:
            neg += flow
    if neg == 0:
        return 100.0 if pos > 0 else 50.0
    return 100.0 - 100.0 / (1 + pos / neg)


def cmf(c, p: int = 20) -> float | None:
    if len(c) < p:
        return None
    num = den = 0.0
    for x in c[-p:]:
        h, l, cl, v = float(x["high"]), float(x["low"]), float(x["close"]), max(0.0, float(x.get("volume", 0) or 0))
        rng = h - l
        mfm = ((cl - l) - (h - cl)) / rng if rng > 0 else 0.0
        num += mfm * v
        den += v
    return num / den if den > 0 else None


def obv_list(c) -> list[float]:
    out, cur = [0.0], 0.0
    for i in range(1, len(c)):
        d = float(c[i]["close"]) - float(c[i - 1]["close"])
        v = max(0.0, float(c[i].get("volume", 0) or 0))
        cur += v if d > 0 else -v if d < 0 else 0.0
        out.append(cur)
    return out


def heikin_ashi_last(c) -> tuple[float, float] | None:
    if len(c) < 5:
        return None
    ho = (float(c[0]["open"]) + float(c[0]["close"])) / 2
    hc = (float(c[0]["open"]) + float(c[0]["high"]) + float(c[0]["low"]) + float(c[0]["close"])) / 4
    for x in c[1:]:
        o, h, l, cl = (float(x["open"]), float(x["high"]), float(x["low"]), float(x["close"]))
        ho, hc = (ho + hc) / 2, (o + h + l + cl) / 4
    return ho, hc


def ichimoku(c):
    """Return (tenkan, kijun, spanA_now, spanB_now) or None; spans are the cloud at the current bar."""
    if len(c) < 78:
        return None

    def mid(end: int, n: int) -> float:
        w = c[end - n:end]
        return (max(float(x["high"]) for x in w) + min(float(x["low"]) for x in w)) / 2

    n = len(c)
    tenkan, kijun = mid(n, 9), mid(n, 26)
    e = n - 26
    span_a = (mid(e, 9) + mid(e, 26)) / 2
    span_b = mid(e, 52)
    return tenkan, kijun, span_a, span_b


def vwap_calc(c, period: int = 48) -> float | None:
    s = c[-period:]
    den = sum(max(0.0, float(x.get("volume", 0) or 0)) for x in s)
    if den <= 0:
        return None
    return sum(((float(x["high"]) + float(x["low"]) + float(x["close"])) / 3) * max(0.0, float(x.get("volume", 0) or 0)) for x in s) / den


def pivots(v: Sequence[float], left: int = 3, right: int = 3, high: bool = True) -> list[int]:
    out = []
    for i in range(left, len(v) - right):
        w = v[i - left:i + right + 1]
        if (high and v[i] == max(w) and w.count(v[i]) == 1) or (not high and v[i] == min(w) and w.count(v[i]) == 1):
            out.append(i)
    return out


def efficiency_ratio(v: Sequence[float], p: int = 14) -> float | None:
    if len(v) < p + 1:
        return None
    net = abs(v[-1] - v[-p - 1])
    path = sum(abs(v[i] - v[i - 1]) for i in range(len(v) - p, len(v)))
    return net / path if path > 0 else 0.0


def choppiness(c, p: int = 14) -> float | None:
    if len(c) < p + 1:
        return None
    tr = true_ranges(c)[-p:]
    hh = max(float(x["high"]) for x in c[-p:])
    ll = min(float(x["low"]) for x in c[-p:])
    if hh <= ll or sum(tr) <= 0:
        return None
    return 100 * math.log10(sum(tr) / (hh - ll)) / math.log10(p)


def zscore(v: Sequence[float], p: int = 50) -> float | None:
    if len(v) < p:
        return None
    w = v[-p:]
    m = sum(w) / p
    sd = math.sqrt(sum((x - m) ** 2 for x in w) / p)
    return (v[-1] - m) / sd if sd > 0 else 0.0


def divergence(c, indicator: Sequence[float | None], lookback: int = 60) -> int:
    """+1 regular bullish, -1 regular bearish, 0 none (last two pivots on price vs indicator)."""
    n = len(c)
    if n < 30:
        return 0
    start = max(0, n - lookback)
    lo, hi = lows(c), highs(c)
    pl = [i for i in pivots(lo, 3, 2, high=False) if i >= start and indicator[i] is not None]
    ph = [i for i in pivots(hi, 3, 2, high=True) if i >= start and indicator[i] is not None]
    if len(pl) >= 2 and n - pl[-1] <= 12:
        a, b = pl[-2], pl[-1]
        if lo[b] < lo[a] and indicator[b] > indicator[a]:
            return 1
    if len(ph) >= 2 and n - ph[-1] <= 12:
        a, b = ph[-2], ph[-1]
        if hi[b] > hi[a] and indicator[b] < indicator[a]:
            return -1
    return 0
