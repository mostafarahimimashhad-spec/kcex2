"""موتور سخت‌گیرانه‌ی حمایت/مقاومت و سیگنال. بدون شبکه؛ ورودی فقط کندل‌های «بسته» است.

candles = {"Min60": [...], "Hour4": [...], "Day1": [...], "Week1": [...]}
هر کندل: dict(t, o, h, l, c, v)
"""
import math, random
from datetime import datetime, timezone

SEC = {"Min60": 3600, "Hour4": 14400, "Day1": 86400, "Week1": 604800}
# منبع: (خانواده، وزن، نام فارسی)
SOURCES = {
    "swing_week": ("swing", 14, "سوینگ هفتگی"), "swing_day": ("swing", 12, "سوینگ روزانه"),
    "swing_4h": ("swing", 7, "سوینگ ۴ساعته"), "poc": ("volume", 12, "پرحجم‌ترین قیمت (POC)"),
    "hvn": ("volume", 8, "گره حجمی"), "prev_month": ("period", 10, "سقف/کف ماه قبل"),
    "prev_week": ("period", 9, "سقف/کف هفته قبل"), "prev_day": ("period", 6, "سقف/کف دیروز"),
    "avwap": ("vwap", 6, "VWAP لنگری"), "fib": ("fib", 4, "فیبوناچی"),
    "ema200": ("ema", 4, "EMA200 روزانه"), "round": ("round", 3, "عدد رُند"),
}
CORE = {"swing", "volume", "period"}  # بدون یکی از این‌ها ناحیه قبول نیست
MIN_SCORE = 55
HALF_LIFE = 250  # کندل ۴ساعته؛ اثر برگشت‌های قدیمی کم می‌شود

def atr(cs, n=14):
    trs = [max(b["h"] - b["l"], abs(b["h"] - a["c"]), abs(b["l"] - a["c"])) for a, b in zip(cs[-n - 1:], cs[-n:])]
    return sum(trs) / max(1, len(trs))

def ema(values, n):
    e, k = values[0], 2 / (n + 1)
    for v in values[1:]:
        e += k * (v - e)
    return e

def trend_of(cs):
    c = [x["c"] for x in cs[-200:]]
    if len(c) < 50:
        return "نامشخص"
    fast, slow = ema(c, 20), ema(c, 50)
    if c[-1] > fast > slow:
        return "صعودی"
    if c[-1] < fast < slow:
        return "نزولی"
    return "خنثی"

def swings(cs, w, min_move):
    """فقط سقف/کف محلی‌ای که قیمت بعدش دست‌کم min_move از آن دور شده"""
    out = []
    for i in range(w, len(cs) - w):
        part, after = cs[i - w:i + w + 1], cs[i:i + 3 * w]
        h, l = cs[i]["h"], cs[i]["l"]
        if h == max(x["h"] for x in part) and h - min(x["l"] for x in after) >= min_move:
            out.append(h)
        if l == min(x["l"] for x in part) and max(x["h"] for x in after) - l >= min_move:
            out.append(l)
    return out

def volume_nodes(cs, step, top=5):
    """پروفایل حجم: حجم هر کندل بین قیمت‌های کف تا سقفش پخش می‌شود"""
    bins = {}
    for x in cs:
        a, b = int(x["l"] / step), int(x["h"] / step)
        for k in range(a, b + 1):
            bins[k] = bins.get(k, 0) + x["v"] / (b - a + 1)
    if not bins:
        return []
    keys = range(min(bins), max(bins) + 1)
    sm = {k: (bins.get(k - 1, 0) + 2 * bins.get(k, 0) + bins.get(k + 1, 0)) / 4 for k in keys}
    mean = sum(sm.values()) / len(sm)
    peaks = [k for k in keys if sm[k] >= 1.3 * mean and sm[k] == max(sm.get(j, 0) for j in range(k - 3, k + 4))]
    peaks.sort(key=sm.get, reverse=True)
    return [((k + 0.5) * step, "poc" if n == 0 else "hvn") for n, k in enumerate(peaks[:top])]

def period_extremes(day, now):
    """سقف و کف روز/هفته/ماهِ کاملِ قبلی"""
    def date(t):
        return datetime.fromtimestamp(t, timezone.utc)
    keys = {"prev_day": lambda d: d.date(), "prev_week": lambda d: tuple(d.isocalendar())[:2],
            "prev_month": lambda d: (d.year, d.month)}
    out, recent = [], day[-70:]
    for name, key in keys.items():
        current = key(date(now))
        older = [x for x in recent if key(date(x["t"] + 43200)) < current]
        if not older:
            continue
        last = key(date(older[-1]["t"] + 43200))
        part = [x for x in older if key(date(x["t"] + 43200)) == last]
        out += [(max(x["h"] for x in part), name), (min(x["l"] for x in part), name)]
    return out

def avwap(cs, start):
    part = cs[start:]
    vol = sum(x["v"] for x in part)
    return sum((x["h"] + x["l"] + x["c"]) / 3 * x["v"] for x in part) / vol if vol else None

def round_step(price):
    return 5 * 10 ** (math.floor(math.log10(price)) - 1)

def candidates(candles, now):
    """همه‌ی پیشنهادهای سطح از همه‌ی روش‌ها: [(قیمت، منبع)]"""
    h4, day, week = candles["Hour4"][-1000:], candles["Day1"][-500:], candles.get("Week1", [])[-200:]
    price, a4 = candles["Min60"][-1]["c"], atr(h4)
    out = []
    for cs, w, name in ((h4[-500:], 4, "swing_4h"), (day[-250:], 3, "swing_day"), (week, 2, "swing_week")):
        if len(cs) > 20:
            out += [(p, name) for p in swings(cs, w, 1.5 * atr(cs, 30))]
    out += volume_nodes(h4[-500:], 0.25 * a4)
    out += period_extremes(day, now)
    for start in (max(range(len(h4)), key=lambda i: h4[i]["h"]), min(range(len(h4)), key=lambda i: h4[i]["l"])):
        v = avwap(h4, start)
        if v and len(h4) - start > 20:
            out.append((v, "avwap"))
    part = day[-120:]
    if len(part) > 30:
        hi_i = max(range(len(part)), key=lambda i: part[i]["h"])
        lo_i = min(range(len(part)), key=lambda i: part[i]["l"])
        hi, lo = part[hi_i]["h"], part[lo_i]["l"]
        for f in (0.5, 0.618):
            out.append((hi - f * (hi - lo) if hi_i > lo_i else lo + f * (hi - lo), "fib"))
    if len(day) >= 200:
        out.append((ema([x["c"] for x in day], 200), "ema200"))
    step = round_step(price)
    base = math.floor(price / step) * step
    out += [(base + k * step, "round") for k in (-1, 0, 1, 2)]
    return [(p, s) for p, s in out if p > 0 and abs(p / price - 1) <= 0.15], price, a4

def cluster(cands, a):
    """ادغام سطح‌های نزدیک در یک «ناحیه»"""
    groups = []
    for p, s in sorted(cands):
        if groups and p - groups[-1][0][0] <= 0.6 * a:
            groups[-1].append((p, s))
        else:
            groups.append([(p, s)])
    zones = []
    for g in groups:
        fam = {}
        for _, s in g:
            f, w, _ = SOURCES[s]
            fam[f] = max(fam.get(f, 0), w)
        weight = sum(SOURCES[s][1] for _, s in g)
        zones.append(dict(lo=g[0][0] - 0.15 * a, hi=g[-1][0] + 0.15 * a,
                          mid=sum(p * SOURCES[s][1] for p, s in g) / weight,
                          sources=sorted({s for _, s in g}, key=lambda s: -SOURCES[s][1]), families=fam))
    return zones

def tests_of(cs, lo, hi, a, horizon=12):
    """برخوردهای گذشته: [(اندیس پایان، برگشت؟)].
    برگشت = دور شدن ۱ ATR از لبه، قبل از بسته‌شدن کندل آن‌طرفِ ناحیه."""
    events, i = [], 1
    while i < len(cs):
        prev, c = cs[i - 1]["c"], cs[i]
        side = 1 if prev > hi else -1 if prev < lo else 0
        if not side or c["l"] > hi or c["h"] < lo:
            i += 1
            continue
        for j in range(i, min(i + horizon, len(cs))):
            x = cs[j]
            if (side == 1 and x["c"] < lo - 0.25 * a) or (side == -1 and x["c"] > hi + 0.25 * a):
                events.append((j, False))
                break
            if j > i and ((side == 1 and x["h"] >= hi + a) or (side == -1 and x["l"] <= lo - a)):
                events.append((j, True))
                break
        i = j + 1
    return events

def weighted(events, n):
    wb = sum(0.5 ** ((n - 1 - j) / HALF_LIFE) for j, ok in events if ok)
    wk = sum(0.5 ** ((n - 1 - j) / HALF_LIFE) for j, ok in events if not ok)
    return wb, wk

def baseline(cs, width, a, count=60):
    """نرخ برگشت سطح‌های تصادفی روی همین داده؛ معیار مقایسه (روش Osler)"""
    rng = random.Random(7)
    low, high = min(x["l"] for x in cs), max(x["h"] for x in cs)
    wb = wk = 0
    for _ in range(count):
        m = rng.uniform(low, high)
        b, k = weighted(tests_of(cs, m - width / 2, m + width / 2, a), len(cs))
        wb, wk = wb + b, wk + k
    return wb / (wb + wk) if wb + wk else 0.5

def analyze(candles, now):
    """ناحیه‌ها با امتیاز ۰ تا ۱۰۰ و برچسب قبول/رد"""
    cands, price, a4 = candidates(candles, now)
    zones = cluster(cands, a4)
    if not zones:
        return []
    h4 = candles["Hour4"][-1000:]
    widths = sorted(z["hi"] - z["lo"] for z in zones)
    base = baseline(h4, widths[len(widths) // 2], a4)
    for z in zones:
        ev = tests_of(h4, z["lo"], z["hi"], a4)
        wb, wk = weighted(ev, len(h4))
        bounces = sum(ok for _, ok in ev)
        rate = (wb + 1) / (wb + wk + 2)
        confluence = min(45, 1.25 * sum(z["families"].values()))
        hist = 5 * min(bounces, 4) + max(0, min(20, 80 * (rate - base)))
        last = max((j for j, ok in ev if ok), default=None)
        fresh = 10 * 0.5 ** ((len(h4) - 1 - last) / HALF_LIFE) if last is not None else 0
        htf = 5 if {"swing_week", "swing_day"} & set(z["sources"]) else 0
        score = round(min(100, confluence + hist + fresh + htf))
        reasons = []
        if len(z["families"]) < 2 or not CORE & set(z["families"]):
            reasons.append("هم‌پوشانی کم")
        if bounces < 2:
            reasons.append("کمتر از ۲ برگشت")
        if rate < base + 0.05:
            reasons.append("بهتر از سطح تصادفی نیست")
        if ev and not ev[-1][1]:
            reasons.append("آخرین برخورد شکست بوده")
        if score < MIN_SCORE:
            reasons.append("امتیاز کم")
        z.update(score=score, grade="A" if score >= 75 else "B", ok=not reasons, reasons=reasons,
                 bounces=bounces, breaks=len(ev) - bounces, rate=rate, base=base)
    return zones

def nearest(zones, price, side):
    """نزدیک‌ترین ناحیه‌ی قبول‌شده؛ side=1 حمایت، -1 مقاومت"""
    group = [z for z in zones if z["ok"] and (z["mid"] < price if side == 1 else z["mid"] > price)]
    return min(group, key=lambda z: abs(z["mid"] - price), default=None)

def signal(candles, zones, btc_trend, fee=0.0012, min_rr=1.5, max_risk=0.04):
    """سیگنال فقط بعد از «پس زدن» تأییدشده روی کندل ۱ساعته‌ی بسته. وگرنه None."""
    h1 = candles["Min60"]
    if len(h1) < 30:
        return None
    x, a = h1[-1], atr(h1)
    last3 = h1[-3:]
    avg_vol = sum(c["v"] for c in h1[-21:-1]) / 20
    rng = x["h"] - x["l"]
    if not rng or not a or x["v"] < avg_vol:
        return None
    t4, td = trend_of(candles["Hour4"]), trend_of(candles["Day1"])
    best = None
    for z in (z for z in zones if z["ok"]):
        for side in (1, -1):
            near, far = (z["hi"], z["lo"]) if side == 1 else (z["lo"], z["hi"])
            extreme = min(c["l"] for c in last3) if side == 1 else max(c["h"] for c in last3)
            if (extreme - near) * side > 0:        # به ناحیه نرسیده
                continue
            if (x["c"] - near) * side <= 0 or (x["c"] - near) * side > a:  # بیرون بسته نشده / دیر شده
                continue
            if (h1[-5]["c"] - far) * side <= 0:    # از سمت درست نیامده
                continue
            body_ok = (x["c"] - x["o"]) * side > 0
            close_pos = (x["c"] - x["l"]) / rng if side == 1 else (x["h"] - x["c"]) / rng
            if not body_ok or close_pos < 0.6:
                continue
            against = "نزولی" if side == 1 else "صعودی"
            if against in (t4, td, btc_trend):
                continue
            sweep = (extreme - far) * side < 0      # شکار استاپ و پس‌گیری
            if (h1[-8]["c"] - extreme) * side > 4 * a and not sweep:  # سقوط/جهش خیلی تند
                continue
            entry = x["c"]
            stop = (min(far, extreme) if side == 1 else max(far, extreme)) - side * 0.3 * a
            step = round_step(entry)
            rnd = round(stop / step) * step         # استاپ‌ها دقیقاً پشت عدد رُند جمع می‌شوند
            if abs(stop - rnd) <= 0.15 * a:
                stop = rnd - side * 0.25 * a
            walls = [o["lo"] if side == 1 else o["hi"] for o in zones
                     if len(o["families"]) >= 2 and (o["lo"] - entry if side == 1 else entry - o["hi"]) > 0]
            if not walls:
                continue
            target = (min(walls) if side == 1 else max(walls)) - side * 0.1 * a
            risk, reward, cost = (entry - stop) * side, (target - entry) * side, entry * fee
            rr = (reward - cost) / (risk + cost) if risk > 0 else 0
            if rr < min_rr or risk / entry > max_risk:
                continue
            sig = dict(side=side, entry=entry, stop=stop, target=target, rr=rr, zone=z, sweep=sweep,
                       vol=x["v"] / avg_vol if avg_vol else 1, t4=t4, td=td, at=x["t"])
            if not best or z["score"] > best["zone"]["score"]:
                best = sig
    return best

def signal_result(s, bars, now, expiry=259200):
    """("stop"|"target"|"expired", قیمت خروج) یا None. اگر هر دو در یک کندل باشند، استاپ حساب می‌شود."""
    side = s["side"]
    for b in bars:
        if ((b["l"] if side == 1 else b["h"]) - s["stop"]) * side <= 0:
            return "stop", s["stop"]
        if ((b["h"] if side == 1 else b["l"]) - s["target"]) * side >= 0:
            return "target", s["target"]
    if bars and now - s["opened"] > expiry:
        return "expired", bars[-1]["c"]
    return None

def r_multiple(s, price, fee):
    """سود/ضرر بر حسب ریسک اولیه، بعد از کارمزد"""
    return ((price - s["entry"]) * s["side"] - s["entry"] * fee) / abs(s["entry"] - s["stop"])
