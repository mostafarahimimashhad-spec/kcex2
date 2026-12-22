"""هشدار و سیگنال حمایت/مقاومت (MEXC Futures). سیگنال‌ها آزمایشی‌اند، نه توصیه‌ی مالی."""
import os, json, time, html, re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
import requests
import sr_engine as E

BASE = os.getenv("MEXC_BASE_URL", "https://contract.mexc.com")
MIN_TURNOVER = float(os.getenv("MIN_TURNOVER", "20000000"))  # حجم ۲۴ساعته به دلار
SCAN_COINS = int(os.getenv("SCAN_COINS", "15"))
SIGNALS = os.getenv("SIGNALS", "1") == "1"
FEE = float(os.getenv("FEE_ROUNDTRIP", "0.0012"))  # کارمزد رفت‌وبرگشت + لغزش
MIN_RR = float(os.getenv("MIN_RR", "1.5"))
EXCLUDE = set(os.getenv("EXCLUDE", "USDC_USDT,FDUSD_USDT").split(","))
# سهام، فلزات و نفت: فیلتر بیت‌کوین رویشان معنی ندارد
NON_CRYPTO = re.compile(os.getenv("NON_CRYPTO", r"STOCK|^(XAU|XAUT|PAXG|SILVER|USOIL|UKOIL|NVIDIA|TESLA|ANTHROPIC|OPENAI|SP500|NAS100)_"))
STATE = os.getenv("STATE_FILE", "data/level_alerts.json")
SEC = dict(E.SEC, Min30=1800)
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

def candles(symbol, tf, bars=500, end=None):
    sec, end = SEC[tf], int(end or time.time())
    d = mexc(f"/api/v1/contract/kline/{symbol}", interval=tf, start=end - bars * sec, end=end)
    return [dict(t=t, o=float(o), h=float(h), l=float(l), c=float(c), v=float(v))
            for t, o, h, l, c, v in zip(d["time"], d["open"], d["high"], d["low"], d["close"], d["vol"])]

def liquid_symbols():
    """قراردادهای کریپتوی USDT با حجم ۲۴ساعته بالاتر از حد، از پرحجم به کم‌حجم"""
    rows = mexc("/api/v1/contract/ticker")
    good = [(float(r.get("amount24") or 0), r["symbol"]) for r in rows
            if r.get("symbol", "").endswith("_USDT") and r["symbol"] not in EXCLUDE and not NON_CRYPTO.search(r["symbol"])]
    return [sym for amount, sym in sorted(good, reverse=True) if amount >= MIN_TURNOVER]

def trend(symbol, tf):
    return E.trend_of(candles(symbol, tf, 200)[:-1])

def load(symbol, now):
    """کندل‌های بسته‌ی هر چهار تایم‌فریم + قیمت لحظه‌ای"""
    data, price = {}, None
    for tf, bars in (("Min60", 500), ("Hour4", 1000), ("Day1", 500), ("Week1", 200)):
        cs = candles(symbol, tf, bars)
        if tf == "Min60" and cs:
            price = cs[-1]["c"]
        data[tf] = [c for c in cs if c["t"] + SEC[tf] <= now]
        time.sleep(0.15)
    if len(data["Min60"]) < 100 or len(data["Hour4"]) < 300 or len(data["Day1"]) < 60:
        return None, price  # ارز تازه‌وارد؛ سابقه کافی ندارد
    return data, price

def wall_ratio(symbol, z, side):
    """حجم سفارش‌های دفتر داخل ناحیه نسبت به میانگین (ممکن است سفارش نمایشی باشد)"""
    try:
        d = mexc(f"/api/v1/contract/depth/{symbol}")
        rows = [(float(r[0]), float(r[1])) for r in d["bids" if side == 1 else "asks"]]
        width = z["hi"] - z["lo"]
        span = abs(rows[-1][0] - rows[0][0])
        inside = sum(v for p, v in rows if z["lo"] <= p <= z["hi"])
        if not inside or span < 2 * width:
            return None
        return inside / (sum(v for _, v in rows) * width / span)
    except Exception as e:
        print("[WARN] depth", symbol, e)

def fetch_news():
    items, events, ok, blackout = [], [], True, False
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
            hours = (when - now).total_seconds() / 3600
            if e.get("country") == "USD" and e.get("impact") == "High" and -1 <= hours <= 2:
                blackout = True  # نزدیک خبر مهم سیگنال نمی‌دهیم
            if e.get("country") == "USD" and e.get("impact") in ("High", "Medium") and 0 <= hours <= 24:
                events.append((90 if e["impact"] == "High" else 55, f"{e['title']} (حدود {hours:.0f} ساعت دیگر)"))
    except Exception as e:
        ok = False; print("[WARN] calendar", e)
    return items, events, ok, blackout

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

def effect(p):
    return "زیاد" if p >= 75 else "متوسط" if p >= 50 else "کم"

def zone_lines(z, wall):
    lines = [f"ناحیه: <code>{z['lo']:.8g}</code> تا <code>{z['hi']:.8g}</code> | امتیاز <b>{z['score']}/100 ({z['grade']})</b>",
             "چرا: " + "، ".join(E.SOURCES[s][2] for s in z["sources"]),
             f"سابقه: {z['bounces']} برگشت و {z['breaks']} شکست | وزنی {100 * z['rate']:.0f}% (سطح تصادفی: {100 * z['base']:.0f}%)"]
    if wall:
        lines.append(f"دیوار دفتر سفارش: {wall:.1f} برابر میانگین")
    return lines

def news_lines(news, news_ok):
    lines = ["", "📰 خبرها (اهمیت تخمینی):"]
    for p, title, link in news:
        t = html.escape(title)
        lines.append(f"{p}% ({effect(p)}) " + (f'<a href="{html.escape(link)}">{t}</a>' if link else t))
    if not news:
        lines.append("خبر مرتبطی پیدا نشد" if news_ok else "دریافت خبر ناقص بود")
    return lines

def alert_message(symbol, side, z, price, touched, ctx, wall, news, news_ok):
    stage = "رسید به" if touched else "⏳ نزدیک می‌شود به"
    lines = [f"{'🟢' if side > 0 else '🔴'} {stage} {'حمایت' if side > 0 else 'مقاومت'} | <b>{symbol}</b>",
             f"قیمت: <code>{price:.8g}</code>", *zone_lines(z, wall),
             f"روند: ۴ساعته {ctx['t4']}، روزانه {ctx['td']} | BTC ۴ساعته {ctx['b4']}",
             "هنوز سیگنال ورود نیست؛ منتظر کندل برگشتی می‌مانیم."]
    return "\n".join(lines + news_lines(news, news_ok))

def signal_message(symbol, s, wall, news, news_ok):
    long = s["side"] > 0
    risk = abs(s["entry"] - s["stop"]) / s["entry"]
    lines = [f"{'🟢 سیگنال خرید (لانگ)' if long else '🔴 سیگنال فروش (شورت)'} آزمایشی | <b>{symbol}</b>",
             f"ورود: <code>{s['entry']:.8g}</code>",
             f"حد ضرر: <code>{s['stop']:.8g}</code> ({100 * risk:.2f}%)",
             f"هدف: <code>{s['target']:.8g}</code> ({100 * abs(s['target'] / s['entry'] - 1):.2f}%)",
             f"سود به ضرر بعد از کارمزد: {s['rr']:.1f}",
             f"برای ریسک ۱٪ سرمایه، ارزش پوزیشن حداکثر {0.01 / (risk + FEE):.2f} برابر سرمایه",
             f"تأیید: کندل ۱ساعته‌ی برگشتی، حجم {s['vol']:.1f}×" + (" + شکار استاپ و پس‌گیری" if s["sweep"] else ""),
             "", *zone_lines(s["zone"], wall)]
    return "\n".join(lines + news_lines(news, news_ok))

def send(text):
    r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage", timeout=25,
                      json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text, "parse_mode": "HTML",
                            "disable_web_page_preview": True})
    time.sleep(1.1)
    if not r.ok: print("[WARN] telegram", r.status_code, r.text[:200])
    return r.ok

def follow_signals(state):
    """نتیجه‌ی واقعی هر سیگنال (بر حسب R = چند برابر ریسک) برای کارنامه‌ی ربات"""
    stats = state.setdefault("signal_stats", {"n": 0, "win": 0, "r": 0.0})
    open_ = state.setdefault("signals", [])
    for s in list(open_):
        try:
            bars = [b for b in candles(s["symbol"], "Min30")[:-1] if b["t"] >= s["opened"]]
            result = E.signal_result(s, bars, time.time())
            if not result:
                continue
            kind, price = result
            r = E.r_multiple(s, price, FEE)
            n, win, total = stats["n"] + 1, stats["win"] + (r > 0), stats["r"] + r
            title = {"target": "✅ به هدف رسید", "stop": "❌ حد ضرر خورد", "expired": "⌛ بعد از ۷۲ ساعت بسته شد"}[kind]
            if send(f"{title} | <b>{s['symbol']}</b>\nنتیجه: {r:+.2f}R\n"
                    f"کارنامه: {n} سیگنال، {100 * win / n:.0f}% سودده، جمع {total:+.2f}R"):
                stats.update(n=n, win=win, r=total)
                open_.remove(s)
        except Exception as e:
            print("[WARN] signal follow", s.get("symbol"), e)

def outcome(t, bars):
    """نتیجه برخورد از روی کندل‌های بسته ۳۰دقیقه‌ای بعد از هشدار"""
    side, level, a = t["side"], t["level"], t["atr"]  # side: -1 مقاومت، 1 حمایت
    for x in bars:
        if x["t"] <= t["at"]: continue
        if (level - x["c"]) * side > max(a, t["w"]): return "broke", x["c"]
        far = x["h"] if side == 1 else x["l"]
        if (far - level) * side >= max(2 * a, t["w"]): return "held", x["c"]
    return None, bars[-1]["c"] if bars else level

def follow(state):
    """پیگیری سطح‌هایی که قیمت به آن‌ها برخورد کرده"""
    tracks = state.setdefault("tracks", {})
    stats = state.setdefault("stats", {"held": 0, "broke": 0, "none": 0})
    for key, t in list(tracks.items()):
        try:
            bars = candles(t["symbol"], "Min30")[:-1]
            result, price = outcome(t, bars)
            expired = time.time() - t["at"] > 172800  # ۴۸ ساعت
            t1, t4 = trend(t["symbol"], "Min60"), trend(t["symbol"], "Hour4")
            flipped = [f"{n}: {old} ← {new}" for n, old, new in (("۱ساعته", t["t1"], t1), ("۴ساعته", t["t4"], t4))
                       if new in ("صعودی", "نزولی") and new != old]
            name = "مقاومت" if t["side"] < 0 else "حمایت"
            head = f"<b>{t['symbol']}</b> | {name} <code>{t['level']:.8g}</code>\nقیمت فعلی: <code>{price:.8g}</code>"
            change = "تغییر روند: " + ("، ".join(flipped) if flipped else "دیده نشد")
            if not (result or expired):
                if flipped and not t.get("told") and send(f"🔄 تغییر روند بعد از برخورد\n{head}\n{change}"):
                    t["told"] = True
                continue
            result = result or "none"
            title = {"held": "↩️ برگشت داشت", "broke": "💥 سطح شکست", "none": "➖ بعد از ۴۸ ساعت بی‌نتیجه"}[result]
            trial = dict(stats); trial[result] += 1
            done = trial["held"] + trial["broke"]
            total = f"\nآمار ربات: {trial['held']} برگشت، {trial['broke']} شکست" + (
                f" ({100 * trial['held'] / done:.0f}% برگشت؛ تصادفی ≈ ۴۰٪)" if done else "")
            if send(f"{title}\n{head}\n{change}{total}"):
                stats[result] += 1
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
    follow_signals(state)
    items, events, news_ok, blackout = fetch_news()
    symbols = liquid_symbols()[:SCAN_COINS]
    if not symbols:
        raise SystemExit("هیچ ارزی پیدا نشد")
    b4 = trend("BTC_USDT", "Hour4")
    failed = 0
    for symbol in symbols:
        try:
            scan(state, symbol, b4, items, events, news_ok, blackout)
        except Exception as e:
            failed += 1; print("[ERROR]", symbol, e)
    if failed == len(symbols): raise SystemExit("همه‌ی نمادها خطا دادند")

def scan(state, symbol, b4, items, events, news_ok, blackout):
    now = time.time()
    data, price = load(symbol, now)
    if not data:
        return
    zones = E.analyze(data, now)
    h1 = data["Min60"]
    a1 = E.atr(h1)

    sig = E.signal(data, zones, b4, fee=FEE, min_rr=MIN_RR) if SIGNALS and not blackout else None
    # سیگنال کهنه (دیر رسیده یا قیمت دور شده) فرستاده نمی‌شود
    if sig and now - (sig["at"] + 3600) < 2700 and abs(price - sig["entry"]) <= 0.3 * abs(sig["entry"] - sig["stop"]):
        key = f"sig:{symbol}:{sig['side']}"
        busy = any(s["symbol"] == symbol for s in state["signals"])
        funding = 0.0
        try:
            funding = float(mexc(f"/api/v1/contract/funding_rate/{symbol}")["fundingRate"])
        except Exception as e:
            print("[WARN] funding", symbol, e)
        crowded = funding * sig["side"] > 0.0005  # همه یک طرف‌اند
        if not busy and not crowded and now - state.get(key, 0) > 43200:
            news = news_for(symbol, items, events)
            if send(signal_message(symbol, sig, wall_ratio(symbol, sig["zone"], sig["side"]), news, news_ok)):
                state[key] = now
                # بعد از سیگنال، برای همین ناحیه دیگر «هنوز سیگنال نیست» نیاید
                state[f"{symbol}:{sig['side']}"] = {"level": sig["zone"]["mid"], "at": now, "touched": True}
                state["signals"].append(dict(symbol=symbol, side=sig["side"], entry=sig["entry"],
                                             stop=sig["stop"], target=sig["target"], opened=sig["at"] + 3600))
                return

    ref, recent = h1[-3]["c"], h1[-1:]
    near = [z for z in zones if z["ok"] and max(z["lo"] - price, price - z["hi"], 0) <= a1]
    for side in (1, -1):
        group = [z for z in near if (z["mid"] < ref) == (side > 0)]
        if not group:
            continue
        z = max(group, key=lambda z: z["score"])
        touched = min(price, recent[0]["l"]) <= z["hi"] and max(price, recent[0]["h"]) >= z["lo"]
        key, old = f"{symbol}:{side}", state.get(f"{symbol}:{side}")
        # تکرار نشود مگر سطح تازه باشد یا ۱۲ ساعت گذشته باشد
        if old and (old.get("touched") or not touched) and abs(old["level"] - z["mid"]) <= 2 * a1 and now - old["at"] < 43200:
            continue
        ctx = dict(t4=E.trend_of(data["Hour4"]), td=E.trend_of(data["Day1"]), b4=b4)
        news = news_for(symbol, items, events)
        if send(alert_message(symbol, side, z, price, touched, ctx, wall_ratio(symbol, z, side), news, news_ok)):
            state[key] = {"level": z["mid"], "at": now, "touched": touched}
            tracks = state.setdefault("tracks", {})
            if touched and not any(t["symbol"] == symbol and t["side"] == side and abs(t["level"] - z["mid"]) <= a1
                                   for t in tracks.values()):
                tracks[f"{key}:{z['mid']:.8g}"] = dict(symbol=symbol, side=side, level=z["mid"], w=(z["hi"] - z["lo"]) / 2,
                                                      atr=a1, at=now, t1=E.trend_of(h1), t4=ctx["t4"])

if __name__ == "__main__":
    main()
