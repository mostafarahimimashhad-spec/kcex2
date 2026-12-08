import json, time
from html import escape
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutTimeout
from collections import Counter

from kcex_client import KCEXClient
from strategy import analyze
from config import *
from telegram_sender import send_message


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        state = {}
    state.setdefault("signals", {})
    state.setdefault("last_sent", {})
    return state


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def fprice(x):
    return f"{x:.8g}"


def arrow(d):
    return "🟢" if d == "LONG" else "🔴"


def track_open(state, client):
    if not TRACKING_ENABLED:
        return
    now = time.time()
    for sid, it in list(state["signals"].items()):
        if it.get("status") not in ("PENDING", "ACTIVE"):
            continue
        age = now - it["created"]
        sym, d = it["symbol"], it["direction"]
        try:
            if it["status"] == "PENDING" and age > PENDING_HOURS * 3600:
                it["status"] = "EXPIRED"
                send_message(f"⌛ <b>{sym}</b> {d}: قیمت به سطح لیمیت نرسید؛ سفارش لیمیت را کنسل کنید.")
                continue
            if it["status"] == "ACTIVE" and age > TRACK_MAX_HOURS * 3600:
                it["status"] = "EXPIRED"
                continue
            candles = client.klines(it["api_symbol"], "Min5", 120)
            if not candles:
                continue
            long = d == "LONG"
            for c in candles:
                if c["time"] < it.get("checked", it["created"]):
                    continue
                hi, lo = c["high"], c["low"]
                if it["status"] == "PENDING":
                    reached_tp = hi >= it["tp"] if long else lo <= it["tp"]
                    filled = lo <= it["entry"] if long else hi >= it["entry"]
                    if not filled:
                        if reached_tp:
                            it["status"] = "CANCELLED"
                            send_message(f"❎ <b>{sym}</b> {d}: قیمت قبل از رسیدن به ورود به هدف رسید؛ لیمیت را کنسل کنید.")
                            break
                        continue
                    it["status"] = "ACTIVE"
                    it["fill_bar"] = c["time"]
                    send_message(f"✅ <b>{sym}</b> {d}: قیمت به ورود لیمیت <code>{fprice(it['entry'])}</code> رسید؛ معامله فعال شد.")
                if it["status"] == "ACTIVE":
                    hit_sl = lo <= it["sl"] if long else hi >= it["sl"]
                    hit_tp = (hi >= it["tp"] if long else lo <= it["tp"]) and c["time"] != it.get("fill_bar")
                    if hit_sl:  # conservative: SL first if both touched
                        it["status"] = "STOP LOSS"
                        send_message(f"🛑 <b>نتیجه {sym}</b>: حد ضرر فعال شد\nنوع: {d} | ورود: <code>{fprice(it['entry'])}</code>")
                        break
                    if hit_tp:
                        it["status"] = "TAKE PROFIT"
                        send_message(f"🎯 <b>نتیجه {sym}</b>: هدف سود لمس شد\nنوع: {d} | ورود: <code>{fprice(it['entry'])}</code>")
                        break
            it["checked"] = candles[-1]["time"]
        except Exception as exc:
            print(f"TRACK ERROR {sym}: {exc}")


def scan_symbol(client, t):
    sym = t["symbol"]
    api = t.get("api_symbol", sym)
    c15 = client.klines(api, "Min15", 120)
    c1h, c4h = client.klines_1h_4h(api, 200, 120)
    setup, reason = analyze(c15, c1h, c4h)
    return t, setup, reason


def build_message(sym, s):
    d = s["direction"]
    tr = {1: "صعودی", -1: "نزولی", 0: "خنثی"}
    if s["kind"] == "LIMIT":
        head = f"{arrow(d)} <b>{d} | {sym}</b>\n⏳ <b>سفارش لیمیت</b> (اگر قیمت رسید وارد شو)"
        entry_label = "📌 ورود (لیمیت)"
    else:
        head = f"{arrow(d)} <b>{d} | {sym}</b>\n⚡ <b>سیگنال زودهنگام</b> (قیمت روی سطح، تأیید ۱۵ دقیقه)"
        entry_label = "🎯 ورود (قیمت فعلی)"
    lvl_name = "حمایت" if d == "LONG" else "مقاومت"
    tgt_name = "مقاومت" if d == "LONG" else "حمایت"
    tgt = f"{tgt_name} بعدی: <code>{fprice(s['target_level'])}</code>\n" if s["target_level"] else ""
    return (f"{head}\n━━━━━━━━━━━━━━\n"
            f"{entry_label}: <code>{fprice(s['entry'])}</code>\n"
            f"🛑 حد ضرر: <code>{fprice(s['sl'])}</code> ({s['risk_pct']}٪)\n"
            f"💰 هدف: <code>{fprice(s['tp'])}</code> | R:R = {s['rr']}\n"
            f"━━━━━━━━━━━━━━\n"
            f"📍 {lvl_name}: <code>{fprice(s['level'])}</code> (قدرت {s['level_score']:g})\n"
            f"{tgt}"
            f"⏱ روند ۴H: {tr[s['trend_4h']]} | ۱H: {tr[s['trend_1h']]}\n"
            f"💵 قیمت فعلی: <code>{fprice(s['price'])}</code>\n"
            f"⚠️ هشدار تحلیلی؛ سفارش خودکار ثبت نمی‌شود.")


def main():
    client = KCEXClient()
    state = load_state()
    track_open(state, client)
    try:
        tickers = client.tickers()
    except Exception as exc:
        detail = str(exc)
        print("TICKER ERROR:", detail)
        # Do not let a failed data connection look like a healthy scan. Send a
        # concise Telegram diagnostic when credentials are available.
        send_message(
            "⚠️ <b>ربات KCEX به دادهٔ بازار دسترسی ندارد</b>\n"
            f"<code>{escape(detail[:900])}</code>\n"
            "این اجرا سیگنال تولید نکرد؛ دسترسی API باید برقرار شود."
        )
        save_state(state)
        raise SystemExit(1)  # a green run must mean market data was received
    markets = [x for x in tickers if x["turnover"] >= MIN_TURNOVER_USDT]
    markets.sort(key=lambda x: x["turnover"], reverse=True)
    markets = markets[:MAX_SYMBOLS]
    print(f"MARKET: tickers={len(tickers)} eligible(>= {MIN_TURNOVER_USDT:g} USDT)={len(markets)}")

    now = time.time()
    open_syms = {i["symbol"] for i in state["signals"].values() if i.get("status") in ("PENDING", "ACTIVE")}
    todo = [t for t in markets
            if t["symbol"] not in open_syms
            and now - state["last_sent"].get(t["symbol"], 0) >= COOLDOWN_MINUTES * 60]

    found, stats = [], Counter()
    ex = ThreadPoolExecutor(max_workers=WORKERS)
    futs = [ex.submit(scan_symbol, client, t) for t in todo]
    try:
        for f in as_completed(futs, timeout=SCAN_DEADLINE_SECONDS):
            try:
                t, setup, reason = f.result()
            except Exception as exc:
                stats["error"] += 1
                print("SYMBOL ERROR:", exc)
                continue
            if setup:
                found.append((t, setup))
            else:
                stats[reason] += 1
    except FutTimeout:
        print("SCAN DEADLINE reached; using results so far")
    ex.shutdown(wait=False, cancel_futures=True)

    found.sort(key=lambda x: (x[1]["kind"] == "EARLY", x[1]["level_score"], x[1]["rr"]), reverse=True)
    sent = 0
    for t, s in found:
        if sent >= MAX_SIGNALS_PER_SCAN:
            break
        sym = t["symbol"]
        msg = build_message(sym, s)
        if t.get("price_source", "KCEX") != "KCEX":
            msg += f"\nℹ️ منبع داده: {t['price_source']} (دسترسی به KCEX ممکن نبود؛ قیمت‌ها نزدیک ولی نه دقیقاً KCEX است)"
        if not send_message(msg):
            continue
        sid = f"{sym}_{int(now)}"
        state["signals"][sid] = {
            "symbol": sym, "api_symbol": t.get("api_symbol", sym), "direction": s["direction"],
            "kind": s["kind"], "entry": s["entry"], "sl": s["sl"], "tp": s["tp"],
            "created": now, "checked": now, "status": "PENDING" if s["kind"] == "LIMIT" else "ACTIVE",
        }
        state["last_sent"][sym] = now
        sent += 1
        print(f"SIGNAL SENT {sym} {s['direction']} {s['kind']} rr={s['rr']}")
        time.sleep(.15)

    # keep state small
    state["signals"] = {k: v for k, v in state["signals"].items()
                        if v.get("status") in ("PENDING", "ACTIVE") or now - v["created"] < 48 * 3600}
    save_state(state)
    print(f"SCAN COMPLETE | scanned={len(todo)} candidates={len(found)} sent={sent} rejects={dict(stats)}")


if __name__ == "__main__":
    main()
