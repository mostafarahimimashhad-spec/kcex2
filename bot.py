import json, os, time
from datetime import datetime, timezone
from kcex_client import KCEXClient
from strategy import analyze
from config import *
from telegram_sender import send_message

def load_state():
    try:
        with open(STATE_FILE,"r",encoding="utf-8") as f: return json.load(f)
    except Exception: return {"signals":{},"last_sent":{}}

def save_state(state):
    with open(STATE_FILE,"w",encoding="utf-8") as f: json.dump(state,f,ensure_ascii=False,indent=2)

def fprice(x):
    return f"{x:.8g}"

def track_open(state, client):
    if not TRACKING_ENABLED: return
    now=time.time()
    for sid,item in list(state["signals"].items()):
        if item.get("status")!="OPEN": continue
        if now-item["created"] > TRACK_MAX_HOURS*3600:
            item["status"]="EXPIRED"; continue
        try:
            candles=client.klines(item["api_symbol"],"Min5",3)
            if not candles: continue
            high=max(x["high"] for x in candles[-2:]); low=min(x["low"] for x in candles[-2:])
            hit_sl = low <= item["sl"] if item["direction"]=="LONG" else high >= item["sl"]
            hit_tp = high >= item["tp"] if item["direction"]=="LONG" else low <= item["tp"]
            if hit_sl or hit_tp:
                # Conservative same-window rule: if both levels touched, count SL first.
                result="STOP LOSS" if hit_sl else "TAKE PROFIT"
                item["status"]=result
                send_message(f"🔔 <b>نتیجه سیگنال {item['symbol']}</b>\n\n{'🛑 حد ضرر فعال شد' if hit_sl else '🎯 هدف سود لمس شد'}\nنوع: {item['direction']}\nقیمت ورود: <code>{fprice(item['entry'])}</code>")
        except Exception as exc:
            print(f"TRACK ERROR {item['symbol']}: {exc}")

def main():
    client=KCEXClient(); state=load_state()
    track_open(state,client)
    try: tickers=client.tickers()
    except Exception as exc:
        print("TICKER ERROR:",exc); save_state(state); return
    markets=[x for x in tickers if x["symbol"].endswith("USDT") and x["last"]>0 and x["turnover"]>=MIN_TURNOVER_USDT]
    markets=sorted(markets,key=lambda x:x["turnover"],reverse=True)[:MAX_SYMBOLS]
    print(f"DATA SOURCE: Binance USD-M Futures | KCEX allowlist symbols={len(client._kcex_symbols)}")
    print(f"MARKET: tickers={len(tickers)} eligible={len(markets)}")
    sent=0; now=time.time()
    for t in markets:
        if sent>=MAX_SIGNALS_PER_SCAN: break
        symbol=t["symbol"]
        if now-state["last_sent"].get(symbol,0)<COOLDOWN_MINUTES*60: continue
        try:
            # API interval aliases used by the KCEX/MEXC-compatible futures candle route.
            c5=client.klines(api_symbol,"Min5",100)
            c15=client.klines(api_symbol,"Min15",120)
            c1=client.klines(api_symbol,"Hour1",120)
            c4=client.klines(api_symbol,"Hour4",100)
            setup=analyze(c5,c15,c1,c4)
            if not setup: continue
            direction=setup["symbol_direction"]
            emoji="🟢" if direction=="LONG" else "🔴"
            message=(f"{emoji} <b>KCEX {direction} | {symbol}</b>\n"
                f"━━━━━━━━━━━━━━\n"
                f"🧭 مدل: <b>{'برگشت از ناحیه' if setup['setup']=='REVERSAL' else 'ادامه روند'}</b>\n"
                f"⭐ کیفیت: <b>{setup['quality']:.1f}/100</b>\n"
                f"🎯 ورود: <code>{fprice(setup['entry'])}</code>\n"
                f"🛑 حد ضرر: <code>{fprice(setup['sl'])}</code>\n"
                f"💰 هدف: <code>{fprice(setup['tp'])}</code>\n"
                f"📡 داده قیمت/کندل: <b>Binance Futures</b> (مرجع قیمت؛ نه قیمت لحظه‌ای KCEX)\n"
                f"📊 RSI یک‌ساعته: {setup['rsi']} | حجم: {setup['volume_ratio']}x\n"
                f"📍 حمایت: {fprice(setup['support']) if setup['support'] else '—'} | مقاومت: {fprice(setup['resistance']) if setup['resistance'] else '—'}\n"
                f"⏱ روند ۱H: {setup['trend_1h']} | روند ۴H: {setup['trend_4h']}\n"
                f"━━━━━━━━━━━━━━\n⚠️ هشدار تحلیلی؛ سفارش خودکار ثبت نمی‌شود.")
            if not send_message(message): continue
            sid=f"{symbol}_{int(now)}"
            state["signals"][sid]={"symbol":symbol,"api_symbol":api_symbol,"direction":direction,
                "entry":setup["entry"],"sl":setup["sl"],"tp":setup["tp"],"created":now,"status":"OPEN"}
            state["last_sent"][symbol]=now; sent+=1
            print(f"SIGNAL SENT {symbol} {direction} quality={setup['quality']}")
            time.sleep(.15)
        except Exception as exc:
            print(f"SYMBOL ERROR {symbol}: {exc}")
    save_state(state)
    print(f"SCAN COMPLETE | sent={sent} tracked={sum(1 for x in state['signals'].values() if x['status']=='OPEN')}")

if __name__=="__main__": main()
