"""Signal-only Telegram bot. No order placement."""
import time
from datetime import datetime, timezone
from kcex_client import KCEXClient
from market_data import fetch_universe, fetch_4h_history
from strategy import aggregate_daily, signal_at
from telegram_sender import send_message
from config import MAX_SYMBOLS, MIN_24H_TURNOVER_USDT

def main():
    client=KCEXClient()
    universe=fetch_universe(client,MAX_SYMBOLS,MIN_24H_TURNOVER_USDT)
    messages=[]
    for item in universe:
        sym=item["api_symbol"]
        try:
            rows=fetch_4h_history(client,sym,380)
            if len(rows)<6*210: continue
            daily=aggregate_daily(rows)
            sig=signal_at(rows,daily,len(rows)-1)
            if not sig: continue
            messages.append(f"<b>{sig['side']} | {sym}</b>\nتحلیل روند: روزانه (EMA50/EMA200)\nورود: کندل ۴ ساعته بعدی؛ قیمت مرجع {sig['entry_ref']:.8g}\nحد ضرر اولیه: {sig['stop']:.8g}\nATR(20): {sig['atr']:.8g}\nشکست کانال ۲۰ کندلی تأیید شد.\nزمان: {datetime.fromtimestamp(sig['signal_time'],timezone.utc).isoformat()} UTC")
        except Exception as e: print(sym,e)
    if messages: send_message("\n\n━━━━━━━━━━━━━━\n\n".join(messages[:15]))
    else: print("No confirmed 4h breakout signals.")

if __name__=="__main__": main()
