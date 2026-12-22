"""بک‌تست بدون نگاه به آینده:
۱) برگشت از ناحیه‌های جدید در برابر روش قبلی ربات و سطح تصادفی
۲) نتیجه‌ی سیگنال‌ها بعد از کارمزد (بر حسب R)
اجرا: python sr_backtest.py --days 365
"""
import argparse, bisect, json, math, os, random, time
import level_alert as B
import sr_engine as E

SYMBOLS = "BTC_USDT,ETH_USDT,SOL_USDT,XRP_USDT,DOGE_USDT,BNB_USDT,ADA_USDT,LINK_USDT"
KEEP = {"Min60": 500, "Hour4": 1000, "Day1": 500, "Week1": 200}
METHODS = ("new", "old", "random")

def download(symbol, days):
    data = {}
    for tf, warm in KEEP.items():
        sec, end, rows = E.SEC[tf], int(time.time()), {}
        start = end - days * 86400 - warm * sec
        while end > start:
            cs = B.candles(symbol, tf, 1999, end)
            if not cs or cs[0]["t"] >= end:
                break
            rows.update({c["t"]: c for c in cs if c["t"] + sec <= time.time()})
            end = cs[0]["t"] - 1
            time.sleep(0.2)
        data[tf] = [rows[t] for t in sorted(rows)]
    return data

def old_levels(cs):
    """روش قبلی ربات: هر سقف/کف محلی ۷ کندلی"""
    a, pts, groups = E.atr(cs), [], []
    for i in range(3, len(cs) - 3):
        part = cs[i - 3:i + 4]
        if cs[i]["h"] == max(x["h"] for x in part): pts.append(cs[i]["h"])
        if cs[i]["l"] == min(x["l"] for x in part): pts.append(cs[i]["l"])
    for p in sorted(pts):
        if groups and p - groups[-1][0] <= 0.5 * a: groups[-1].append(p)
        else: groups.append([p])
    return [sum(g) / len(g) for g in groups]

def run_symbol(data, btc4, days, step=43200):
    """خروجی: برخوردها {روش: [برگشت، کل]} و معاملات [(زمان، R)]"""
    times = {tf: [c["t"] for c in data[tf]] for tf in data}
    btc_t = [c["t"] for c in btc4]
    h1, rng = data["Min60"], random.Random(11)
    touches, trades = {m: [0, 0] for m in METHODS}, []
    if not h1:
        return touches, trades
    first = h1[-1]["t"] - days * 86400
    zones, built, next_test, busy = None, 0, 0, 0
    for i in range(100, len(h1)):
        now = h1[i]["t"] + 3600
        if h1[i]["t"] < first:
            continue
        counts = {tf: bisect.bisect_right(times[tf], now - E.SEC[tf]) for tf in data}
        if counts["Hour4"] < 300 or counts["Day1"] < 60:
            continue
        # فقط کندل‌هایی که تا این لحظه بسته شده‌اند
        window = {tf: data[tf][max(0, counts[tf] - KEEP[tf]):counts[tf]] for tf in data}
        window["Min60"] = h1[max(0, i + 1 - KEEP["Min60"]):i + 1]
        if zones is None or now - built >= step:
            zones, built = E.analyze(window, now), now
        if now >= next_test and now % 14400 == 0:
            next_test = now + 172800
            a4, price, n4 = E.atr(window["Hour4"]), h1[i]["c"], counts["Hour4"]
            future = data["Hour4"][n4 - 1:n4 + 24]
            good = [z for z in zones if z["ok"]]
            if good and len(future) == 25:
                width = sum(z["hi"] - z["lo"] for z in good) / len(good)
                pools = {"new": [(z["lo"], z["hi"]) for z in good],
                         "old": [(p - width / 2, p + width / 2) for p in old_levels(window["Hour4"][-500:])],
                         "random": [(p - width / 2, p + width / 2)
                                    for p in (price * rng.uniform(0.9, 1.1) for _ in range(20))]}
                for method, pool in pools.items():
                    below = max((z for z in pool if z[1] < price), default=None, key=lambda z: z[1])
                    above = min((z for z in pool if z[0] > price), default=None, key=lambda z: z[0])
                    for z in (below, above):
                        ev = E.tests_of(future, z[0], z[1], a4) if z else []
                        if ev:
                            touches[method][0] += ev[0][1]
                            touches[method][1] += 1
        if i < busy:
            continue
        n_btc = bisect.bisect_right(btc_t, now - 14400)
        s = E.signal(window, zones, E.trend_of(btc4[max(0, n_btc - 200):n_btc]), fee=B.FEE, min_rr=B.MIN_RR)
        if not s:
            continue
        s["opened"] = now
        for k in range(i + 1, len(h1)):
            result = E.signal_result(s, [h1[k]], h1[k]["t"] + 3600)
            if result:
                trades.append((now, E.r_multiple(s, result[1], B.FEE)))
                busy = k
                break
        else:
            busy = len(h1)  # هنوز باز است
    return touches, trades

def summary(touches, trades):
    names = {"new": "ناحیه‌ی جدید", "old": "روش قبلی", "random": "تصادفی"}
    lines = ["برگشت در اولین برخورد:"]
    for m in METHODS:
        ok, n = touches[m]
        p = ok / n if n else 0
        ci = 196 * math.sqrt(p * (1 - p) / n) if n else 0
        lines.append(f"{names[m]}: {100 * p:.1f}% ±{ci:.1f} از {n}")
    rs = [r for _, r in sorted(trades)]
    n = len(rs)
    if not n:
        return "\n".join(lines + ["", "هیچ سیگنالی صادر نشد."])
    mean = sum(rs) / n
    se = math.sqrt(sum((r - mean) ** 2 for r in rs) / max(1, n - 1) / n)
    peak = total = drawdown = 0
    for r in rs:
        total += r
        peak = max(peak, total)
        drawdown = max(drawdown, peak - total)
    half = lambda x: f"{sum(x):+.1f}R از {len(x)}" if x else "—"
    lines += ["", f"سیگنال‌ها: {n} | سودده {100 * sum(r > 0 for r in rs) / n:.0f}%",
              f"میانگین {mean:+.3f}R ±{1.96 * se:.3f} | جمع {total:+.1f}R | بدترین افت {drawdown:.1f}R",
              f"نیمه‌ی اول: {half(rs[:n // 2])} | نیمه‌ی دوم: {half(rs[n // 2:])}", ""]
    if n < 100:
        lines.append("نتیجه: نمونه کم است؛ هنوز چیزی ثابت نشده.")
    elif mean - 1.96 * se <= 0:
        lines.append("نتیجه: برتری سیگنال ثابت نشده؛ پول واقعی نگذار.")
    else:
        lines.append("نتیجه: روی این داده مثبت بوده (تضمین آینده نیست)؛ اول دمو.")
    return "\n".join(lines)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--symbols", default=SYMBOLS)
    args = p.parse_args()
    touches, trades, used = {m: [0, 0] for m in METHODS}, [], []
    btc = download("BTC_USDT", args.days)
    for symbol in [s.strip() for s in args.symbols.split(",") if s.strip()]:
        try:
            data = btc if symbol == "BTC_USDT" else download(symbol, args.days)
            t, tr = run_symbol(data, btc["Hour4"], args.days)
        except Exception as e:
            print("[ERROR]", symbol, e)
            continue
        for m in METHODS:
            touches[m] = [a + b for a, b in zip(touches[m], t[m])]
        trades += tr
        used.append(symbol)
        print(f"{symbol}: {len(data['Min60']) // 24} روز کندل ۱ساعته، سیگنال {len(tr)}، جمع {sum(r for _, r in tr):+.1f}R", flush=True)
    if not used:
        raise SystemExit("هیچ داده‌ای دریافت نشد")
    text = f"📊 بک‌تست {args.days} روزه، {len(used)} ارز\n\n" + summary(touches, trades)
    print("\n" + text)
    os.makedirs("data", exist_ok=True)
    with open("data/sr_backtest.json", "w") as f:
        json.dump(dict(symbols=used, days=args.days, touches=touches, trades=trades), f)
    if os.getenv("TELEGRAM_TOKEN"):
        B.send(text)

if __name__ == "__main__":
    main()
