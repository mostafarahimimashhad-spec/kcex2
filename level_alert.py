"""هشدار رسیدن قیمت به حمایت/مقاومت (MEXC Futures). سیگنال خرید و فروش نمی‌دهد."""
import os, json, math, time, html, re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
import requests

BASE = os.getenv("MEXC_BASE_URL", "https://contract.mexc.com")
MIN_TURNOVER = float(os.getenv("MIN_TURNOVER", "20000000"))  # حجم ۲۴ساعته به دلار
TOP_COINS = int(os.getenv("TOP_COINS", "4"))
MAX_CANDIDATES = int(os.getenv("MAX_CANDIDATES", "60"))
EXCLUDE = set(os.getenv("EXCLUDE", "USDC_USDT,FDUSD_USDT").split(","))
NON_CRYPTO = set(("USOIL UKOIL BRENT SILVER XAG GOLD XAUT PAXG XPT XPD COPPER NATGAS SP500 SPX500 NAS100 US30 "
                  "TESLA TSLA NVIDIA NVDA APPLE AAPL MSTR COIN HOOD CRCL ANTHROPIC OPENAI SPACEX SPCX USDC FDUSD").split())
STATE = os.getenv("STATE_FILE", "data/level_alerts.json")
# نام در MEXC: (برچسب، ثانیه، وزن اعتبار)
TFS = {"Min30": ("۳۰ دقیقه", 1800, 0), "Min60": ("۱ ساعته", 3600, 3), "Hour4": ("۴ ساعته", 14400, 7),
       "Hour8": ("۸ ساعته", 28800, 9), "Day1": ("روزانه", 86400, 13), "Week1": ("هفتگی", 604800, 17),
       "Month1": ("ماهانه", 2592000, 20)}
FEEDS = ["https://cointelegraph.com/rss", "https://www.coindesk.com/arc/outboundfeeds/rss/"]
CALENDAR = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NAMES = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana", "XRP": "ripple", "DOGE": "dogecoin",
         "LTC": "litecoin", "PEPE": "pepe", "TAO": "bittensor", "ENA": "ethena", "HYPE": "hyperliquid",
         "WLD": "worldcoin", "ADA": "cardano", "AVAX": "avalanche", "LINK": "chainlink", "SUI": "sui", "NEAR": "near protocol", "ZEC": "zcash"}
KEYWORDS = {90: "hack exploit delist bankrupt insolvency ban", 80: "sec etf fed fomc cpi lawsuit tariff war",
            60: "listing unlock upgrade fork regulation liquidation whale"}

def get(url, **params):
    for i in range(3):
        try:
            r = requests.get(url, params=params or None, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 2: raise
            time.sleep(2 * (i + 1))

def mexc(path, **params):
    for i in range(3):
        j = get(BASE + path, **params).json()
        if j.get("success", True) and "data" in j: return j["data"]
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"MEXC {path}: {j.get('message') or j.get('code')}")

def candles(symbol, tf, bars=500):
    sec = TFS[tf][1]
    now = int(time.time())
    d = mexc(f"/api/v1/contract/kline/{symbol}", interval=tf, start=now - bars * sec, end=now)
    return [dict(t=t, o=float(o), h=float(h), l=float(l), c=float(c), v=float(v))
            for t, o, h, l, c, v in zip(d["time"], d["open"], d["high"], d["low"], d["close"], d["vol"])]

def atr(cs, n=14):
    trs = [max(b["h"] - b["l"], abs(b["h"] - a["c"]), abs(b["l"] - a["c"])) for a, b in zip(cs, cs[1:])]
    return sum(trs[-n:]) / max(1, len(trs[-n:]))

def pivots(cs, w=3):
    out = []
    for i in range(w, len(cs) - w):
        part = cs[i - w:i + w + 1]
        if cs[i]["h"] == max(x["h"] for x in part): out.append((cs[i]["h"], i))
        if cs[i]["l"] == min(x["l"] for x in part): out.append((cs[i]["l"], i))
    return sorted(out)

def levels(cs, a):
    groups = []
    for price, i in pivots(cs):
        if groups and price - groups[-1][0][0] <= 0.5 * a: groups[-1].append((price, i))
        else: groups.append([(price, i)])
    return [(sum(p for p, _ in g) / len(g), min(i for _, i in g)) for g in groups]

def history(cs, level, first, a):
    """بعد از شکل‌گیری سطح: (تعداد برخورد، دفعات برگشت، دفعات شکست)"""
    w, touches, held, broke, i = 0.25 * a, 0, 0, 0, first + 4
    while i < len(cs):
        prev, c = cs[i - 1]["c"], cs[i]
        side = 1 if prev > level + w else -1 if prev < level - w else 0  # 1=حمایت، -1=مقاومت
        if not side or not (c["l"] <= level + w and c["h"] >= level - w):
            i += 1
            continue
        touches += 1
        j = i
        while j < min(i + 10, len(cs)):
            x = cs[j]
            if (level - x["c"]) * side > 0.5 * a:
                broke += 1
                break
            if j > i and ((x["h"] - level) if side == 1 else (level - x["l"])) >= a:
                held += 1
                break
            j += 1
        i = j + 1
    return touches, held, broke

def rsi(cs, n=14):
    d = [b["c"] - a["c"] for a, b in zip(cs, cs[1:])][-n:]
    up, down = sum(x for x in d if x > 0), -sum(x for x in d if x < 0)
    return 100 * up / (up + down) if up + down else 50

def is_crypto(symbol):
    base = symbol.split("_")[0]
    return symbol not in EXCLUDE and base not in NON_CRYPTO and not base.endswith("STOCK")

def fmt(x):
    """قیمت خوانا، بدون نماد علمی مثل 3.9e-06"""
    digits = max(2, 4 - math.floor(math.log10(abs(x)))) if x else 2
    return f"{x:,.{digits}f}"

def pct(level, entry, side):
    x = (level / entry - 1) * 100 * side
    return f"{'سود' if x >= 0 else 'ضرر'} {abs(x):.2f}%"

def plan(side, level, entry, a):
    """حد ضرر پشت سطح، هدف ۱.۵ برابر ریسک"""
    stop = level - side * a
    return stop, entry + side * 1.5 * abs(entry - stop)

def verdict(side, ctx):
    """side=1 حمایت (لانگ)، side=-1 مقاومت (شورت)"""
    against = "نزولی" if side == 1 else "صعودی"
    if ctx["td"] == against: return None, f"روند روزانه‌ی ارز {against} است"
    if ctx["t4"] == against and ctx["b4"] == against: return None, f"روند ۴ساعته‌ی ارز و بیت‌کوین {against} است"
    return ("لانگ" if side == 1 else "شورت"), ""

def liquid_symbols():
    """قراردادهای USDT با حجم ۲۴ساعته بالاتر از حد، از پرحجم به کم‌حجم"""
    rows = mexc("/api/v1/contract/ticker")
    good = [(float(r.get("amount24") or 0), r["symbol"]) for r in rows if r.get("symbol", "").endswith("_USDT") and is_crypto(r["symbol"])]
    return [sym for amount, sym in sorted(good, reverse=True) if amount >= MIN_TURNOVER]

def reaction(symbol):
    """نمره واکنش ارز به سطح‌ها (۱ساعته، ۴ساعته، روزانه) و تعداد نمونه"""
    held = broke = 0
    for tf in ("Min60", "Hour4", "Day1"):
        closed = candles(symbol, tf)[:-1]
        if len(closed) < 100: return 0, 0  # ارز تازه‌وارد
        a = atr(closed)
        # سطح فقط از نیمه اول ساخته و روی نیمه دوم سنجیده می‌شود
        half = len(closed) // 2
        for level, _ in levels(closed[:half], a):
            _, h, b = history(closed, level, half, a)
            held, broke = held + h, broke + b
        time.sleep(0.15)
    n = held + broke
    return ((held + 5) / (n + 10) if n >= 15 else 0), n

def select_coins(state, liquid):
    """روزی یک بار بهترین ارزها انتخاب می‌شوند"""
    pick = state.get("pick", {})
    if (time.time() - pick.get("at", 0) < 86400 and pick.get("coins")
            and all(is_crypto(c["symbol"]) for c in pick["coins"])):
        return pick["coins"]
    ranked = []
    for symbol in liquid[:MAX_CANDIDATES]:
        try:
            rate, n = reaction(symbol)
            if rate: ranked.append((rate, n, symbol))
        except Exception as e:
            print("[WARN] rank", symbol, e)
    coins = [dict(symbol=sym, rate=round(100 * r), n=n) for r, n, sym in sorted(ranked, reverse=True)[:TOP_COINS]]
    if not coins: raise SystemExit("هیچ ارزی انتخاب نشد")
    state["pick"] = {"at": time.time(), "coins": coins}
    send("🔎 ارزهای امروز (بیشترین واکنش به سطح‌ها در گذشته):\n" +
         "\n".join(f"• {c['symbol']}: {c['rate']}% از {c['n']} برخورد" for c in coins) + "\n\nمبنا: روی داده تصادفی هم حدود ۵۰٪ است.")
    return coins

def ema(values, n):
    e, k = values[0], 2 / (n + 1)
    for v in values[1:]: e += k * (v - e)
    return e

def trend(symbol, tf):
    c = [x["c"] for x in candles(symbol, tf, 200)[:-1]]
    if len(c) < 50: return "نامشخص"
    fast, slow = ema(c, 20), ema(c, 50)
    if c[-1] > fast > slow: return "صعودی"
    if c[-1] < fast < slow: return "نزولی"
    return "خنثی"

def scan_tf(symbol, tf, price, recent, early, ref):
    closed = candles(symbol, tf)[:-1]
    if len(closed) < 30: return []
    a = atr(closed)
    total = sum(x["v"] for x in closed) or 1
    best = {}
    for level, first in sorted(levels(closed, a), key=lambda z: abs(price - z[0])):
        w = 0.25 * a  # پهنای ناحیه برای آمار همان تایم‌فریم
        tol = min(w, 0.35 * early)  # «رسید» بر اساس نوسان ۱ساعته، نه ATR ماهانه
        touched = abs(price - level) <= tol or (recent[0] <= level <= recent[1] and abs(price - level) <= 2 * tol)
        side = -1 if level >= ref else 1
        if side in best or not (touched or abs(price - level) <= early): continue
        touches, held, broke = history(closed, level, first, a)
        vol_share = 100 * sum(x["v"] for x in closed if x["l"] <= level + w and x["h"] >= level - w) / total
        best[side] = dict(tf=tf, level=level, w=tol, side=side, touches=touches, held=held, broke=broke,
                          vol_share=vol_share, touched=touched)
    return list(best.values())

def main_zone(zones):
    """بالاترین تایم‌فریم، با اولویت سطحی که قیمت به آن رسیده"""
    return max([z for z in zones if z["touched"]] or zones, key=lambda z: TFS[z["tf"]][2])

def score(zones, vol_ratio):
    """امتیاز قدرت ۰ تا ۱۰۰ (فرمول تجربی، نه احتمال برگشت)"""
    best = max(zones, key=lambda z: TFS[z["tf"]][2])
    held, n = best["held"], best["held"] + best["broke"]
    rate = (held + 1) / (n + 2)
    s = 35 * rate + min(best["touches"], 5) * 4 + TFS[best["tf"]][2] + min(len(zones) - 1, 3) * 5
    s += min(best["vol_share"], 20) / 2 + (5 if vol_ratio >= 1.5 else 0)
    return round(min(s, 100))

def fetch_news():
    items, events, ok = [], [], True
    for url in FEEDS:
        try:
            for it in ET.fromstring(get(url).content).iter("item"):
                items.append((it.findtext("title", "").strip(), it.findtext("link", "").strip(), it.findtext("pubDate", "")))
        except Exception as e:
            ok = False; print("[WARN] news", url, e)
    try:
        now = datetime.now(timezone.utc)
        for e in get(CALENDAR).json():
            when = datetime.fromisoformat(e["date"])
            if e.get("country") == "USD" and e.get("impact") in ("High", "Medium") and now <= when <= now + timedelta(hours=24):
                hours = (when - now).total_seconds() / 3600
                events.append((90 if e["impact"] == "High" else 55, f"{e['title']} (حدود {hours:.0f} ساعت دیگر)"))
    except Exception as e:
        ok = False; print("[WARN] calendar", e)
    return items, events, ok

def news_for(symbol, items, events):
    base = symbol.split("_")[0]
    out = [(s, t, "") for s, t in events]
    for title, link, date in items:
        try:
            age = datetime.now(timezone.utc) - datetime.strptime(date[:25], "%a, %d %b %Y %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        words = set(re.findall(r"[a-z]+", title.lower()))
        direct = bool(re.search(rf"\b{re.escape(base)}\b", title)
                      or (base in NAMES and re.search(rf"\b{NAMES[base]}\b", title.lower())))
        imp = max([s for s, k in KEYWORDS.items() if words & set(k.split())], default=30)
        if age > timedelta(hours=24) or not (direct or imp >= 80): continue
        out.append((imp if direct else imp - 20, title, link))
    return sorted({t: (p, t, l) for p, t, l in out}.values(), reverse=True)[:3]

def effect(p):
    return "زیاد" if p >= 75 else "متوسط" if p >= 50 else "کم"

def message(symbol, side, zones, price, ctx, news, news_ok, sig, reason, entry, stop, target):
    z0, coin = main_zone(zones), symbol.split("_")[0]
    touched = any(z["touched"] for z in zones)
    name = "حمایت" if side == 1 else "مقاومت"
    if not sig: title = f"⚪️ وارد نشو | <b>{coin}</b>"
    elif touched: title = f"{'🟢' if side == 1 else '🔴'} پیشنهاد: <b>{sig}</b> | <b>{coin}</b>"
    else: title = f"⏳ آماده باش برای <b>{sig}</b> | <b>{coin}</b>"
    lines = [title, "", f"قیمت الان: <code>{fmt(price)}</code>"]
    if sig:
        lines += [f"ورود: <code>{fmt(entry)}</code>" + ("" if touched else " (فقط اگر قیمت به آن رسید)"),
                  f"🛑 حد ضرر: <code>{fmt(stop)}</code> ({pct(stop, entry, side)})",
                  f"🎯 هدف: <code>{fmt(target)}</code> ({pct(target, entry, side)})"]
    else:
        lines.append(f"دلیل: {reason}")
    tfs = "، ".join(TFS[z["tf"]][0] for z in sorted(zones, key=lambda z: -TFS[z["tf"]][1]))
    n = z0["held"] + z0["broke"]
    power = score(zones, ctx["vol"])
    strength = "قوی" if power >= 70 else "متوسط" if power >= 50 else "ضعیف"
    vol = "بالا" if ctx["vol"] >= 1.5 else "کم" if ctx["vol"] < 0.7 else "معمولی"
    rsi_word = "خیلی بالا" if ctx["rsi"] >= 70 else "خیلی پایین" if ctx["rsi"] <= 30 else "عادی"
    lines += ["", f"• قیمت {'رسیده' if touched else 'نزدیک'} به {name} <code>{fmt(z0['level'])}</code> ({tfs})",
              f"• قدرت سطح: {strength}" + (f"، قبلاً {z0['held']} بار از {n} بار برگشته (حدود نصف یعنی شانسی)" if n >= 5 else "، سابقه‌ی کمی دارد"),
              f"• روند ارز: ۴ساعته {ctx['t4']}، روزانه {ctx['td']}", f"• روند بیت‌کوین: ۴ساعته {ctx['b4']}",
              f"• حجم {vol}، RSI {rsi_word}"]
    important = [x for x in news if x[0] >= 60][:2]
    if important:
        lines += ["", "📰 خبر مهم:"]
        for p, text, link in important:
            t = html.escape(text)
            lines.append(f"اثر {effect(p)} ({p}%): " + (f'<a href="{html.escape(link)}">{t}</a>' if link else t))
    elif not news_ok:
        lines += ["", "📰 دریافت خبر ناقص بود"]
    if sig: lines += ["", "آزمایشی است و تضمینی ندارد."]
    return "\n".join(lines)

def squeeze_message(symbol, price, groups):
    low, high = main_zone(groups[1])["level"], main_zone(groups[-1])["level"]
    return (f"⚪️ وارد نشو | <b>{symbol.split('_')[0]}</b>\n\nقیمت <code>{fmt(price)}</code> بین حمایت "
            f"<code>{fmt(low)}</code> و مقاومت <code>{fmt(high)}</code> گیر کرده. صبر کن یکی بشکند.")

def send(text):
    r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage", timeout=25,
                      json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text, "parse_mode": "HTML",
                            "disable_web_page_preview": True})
    time.sleep(1.1)
    if not r.ok: print("[WARN] telegram", r.status_code, r.text[:200])
    return r.ok

def outcome(t, bars):
    """کدام زودتر لمس شد: هدف (held) یا حد ضرر (broke)؟ اگر هر دو در یک کندل، ضرر حساب می‌شود"""
    d, a = t["side"], t["atr"]
    stop = t.get("stop", t["level"] - d * a)
    target = t.get("target", t["level"] + d * 2 * a)
    for x in bars:
        if x["t"] <= t["at"]: continue
        if ((x["l"] if d == 1 else x["h"]) - stop) * d <= 0: return "broke", stop
        if ((x["h"] if d == 1 else x["l"]) - target) * d >= 0: return "held", target
    return None, bars[-1]["c"] if bars else t["level"]

def follow(state):
    """پیگیری نتیجه‌ی پیشنهادها و سطح‌های لمس‌شده"""
    tracks = state.setdefault("tracks", {})
    stats = state.setdefault("stats", {"held": 0, "broke": 0, "none": 0})
    sig_stats = state.setdefault("sig_stats", {"held": 0, "broke": 0, "none": 0})
    for key, t in list(tracks.items()):
        if not is_crypto(t["symbol"]):
            del tracks[key]
            continue
        try:
            result, price = outcome(t, candles(t["symbol"], "Min30")[:-1])
            expired = time.time() - t["at"] > 172800  # ۴۸ ساعت
            t1, t4 = trend(t["symbol"], "Min60"), trend(t["symbol"], "Hour4")
            flipped = [f"{n}: {old} ← {new}" for n, old, new in (("۱ساعته", t["t1"], t1), ("۴ساعته", t["t4"], t4))
                       if new in ("صعودی", "نزولی") and new != old]
            sig, coin = t.get("sig"), t["symbol"].split("_")[0]
            who = f"<b>{coin}</b> " + (sig if sig else "مقاومت" if t["side"] < 0 else "حمایت")
            change = "\nتغییر روند: " + "، ".join(flipped) if flipped else ""
            if not (result or expired):
                if flipped and not t.get("told") and send(f"🔄 روند عوض شد | {who}{change}"):
                    t["told"] = True
                continue
            result = result or "none"
            book = sig_stats if sig else stats
            trial = dict(book); trial[result] += 1
            done = trial["held"] + trial["broke"]
            if sig:
                title = {"held": "✅ هدف خورد", "broke": "🛑 حد ضرر خورد", "none": "➖ ۴۸ ساعت گذشت، بی‌نتیجه"}[result]
                move = f" ({pct(price, t['entry'], t['side'])})"
                total = f"\n\nآمار پیشنهادها: {trial['held']} برد، {trial['broke']} باخت" + (
                    f" ({100 * trial['held'] / done:.0f}% برد)\n۴۰٪ یا کمتر یعنی سودی ندارد." if done else "")
            else:
                title = {"held": "↩️ برگشت داشت", "broke": "💥 سطح شکست", "none": "➖ بی‌نتیجه"}[result]
                move, total = "", ""
            if send(f"{title} | {who}{move}\nقیمت: <code>{fmt(price)}</code>{change}{total}"):
                book[result] += 1
                del tracks[key]
        except Exception as e:
            print("[WARN] follow", key, e)

def main():
    try:
        with open(STATE) as f: state = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    try:
        run(state)
    finally:
        os.makedirs(os.path.dirname(STATE) or ".", exist_ok=True)
        with open(STATE, "w") as f: json.dump(state, f)

def run(state):
    follow(state)
    items, events, news_ok = fetch_news()
    liquid = liquid_symbols()
    coins = select_coins(state, liquid)
    b4, bd = trend("BTC_USDT", "Hour4"), trend("BTC_USDT", "Day1")
    failed = 0
    for symbol in [c["symbol"] for c in coins if c["symbol"] in liquid]:
        try:
            m30, h1 = candles(symbol, "Min30"), candles(symbol, "Min60")
            price, recent = m30[-1]["c"], (min(x["l"] for x in m30[-2:]), max(x["h"] for x in m30[-2:]))
            early = atr(h1[:-1])  # هشدار زودهنگام: یک ATR ساعتی مانده به سطح
            move = (price / m30[-5]["c"] - 1) * 100
            zones = []
            for tf in TFS:
                zones += scan_tf(symbol, tf, price, recent, early, m30[-5]["c"])
                time.sleep(0.15)
            if not zones: continue
            closed = h1[:-1]
            avg = sum(x["v"] for x in closed[-21:-1]) / 20 or 1
            ctx = dict(vol=closed[-1]["v"] / avg, rsi=rsi(closed), t4=trend(symbol, "Hour4"),
                       td=trend(symbol, "Day1"), b4=b4, bd=bd, move=move, funding=None)
            try:
                ctx["funding"] = float(mexc(f"/api/v1/contract/funding_rate/{symbol}")["fundingRate"])
            except Exception as e:
                print("[WARN] funding", symbol, e)
            tracks = state.setdefault("tracks", {})
            if any(t["symbol"] == symbol and t.get("sig") for t in tracks.values()):
                continue  # تا نتیجه‌ی پیشنهاد قبلی معلوم نشده، پیشنهاد تازه نمی‌آید
            groups = {side: group for side in (-1, 1) if (group := [
                z for z in zones if z["side"] == side and (z["touched"] or move * side < 0)])}
            if len(groups) == 2:  # هیچ‌وقت لانگ و شورت هم‌زمان
                old = state.get(f"{symbol}:0")
                if not (old and time.time() - old["at"] < 43200) and send(squeeze_message(symbol, price, groups)):
                    state[f"{symbol}:0"] = {"at": time.time()}
                continue
            for side, group in groups.items():
                key, main_z = f"{symbol}:{side}", main_zone(group)
                touched = any(z["touched"] for z in group)
                sig, reason = verdict(side, ctx)
                if not (sig or touched): continue
                old = state.get(key)
                # تکرار نشود مگر مرحله جلو رفته، سطح تازه باشد یا ۱۲ ساعت گذشته باشد
                if (old and (old.get("touched") or not touched) and (old.get("sig") or not sig)
                        and abs(old["level"] - main_z["level"]) <= 2 * early and time.time() - old["at"] < 43200):
                    continue
                entry = price if touched else main_z["level"]
                stop, target = plan(side, main_z["level"], entry, early)
                text = message(symbol, side, group, price, ctx, news_for(symbol, items, events), news_ok,
                               sig, reason, entry, stop, target)
                if not send(text): continue
                state[key] = {"level": main_z["level"], "at": time.time(), "touched": touched, "sig": sig}
                if not touched: continue
                near = [k for k, t in tracks.items() if t["symbol"] == symbol and t["side"] == side
                        and abs(t["level"] - main_z["level"]) <= early]
                if sig:
                    for k in near: del tracks[k]
                if sig or not near:
                    tracks[f"{key}:{main_z['level']:.8g}"] = dict(
                        symbol=symbol, side=side, level=main_z["level"], atr=early, at=time.time(), sig=sig,
                        entry=entry, stop=stop, target=target, t1=trend(symbol, "Min60"), t4=ctx["t4"])
        except Exception as e:
            failed += 1; print("[ERROR]", symbol, e)
    if failed == len(coins): raise SystemExit("همه‌ی نمادها خطا دادند")

if __name__ == "__main__":
    main()
