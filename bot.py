#!/usr/bin/env python3
"""Four-strategy crypto signal bot. Signals only; it never places orders."""
from __future__ import annotations
import json, os, time
from pathlib import Path
from datetime import datetime, timezone
import requests
import numpy as np
import pandas as pd

BASE_URL = os.getenv('MEXC_BASE_URL', 'https://contract.mexc.com').rstrip('/')
TOKEN = os.getenv('TELEGRAM_TOKEN', '')
CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')
STATE_PATH = Path(os.getenv('STATE_FILE', 'data/sent_signals.json'))
SYMBOLS = [s.strip().upper() for s in os.getenv(
    'SYMBOLS', 'BTC_USDT,ETH_USDT,ZEC_USDT,SOL_USDT,XRP_USDT,PEPE_USDT,HYPE_USDT,SUI_USDT,DOGE_USDT,TAO_USDT,NEAR_USDT,WLD_USDT,LINK_USDT,LTC_USDT,ENA_USDT,QNT_USDT'
).split(',') if s.strip()]

STRATEGIES = {
    'EMA_12_26_D': ('EMA 12/26 روزانه', '1D'),
    'ADX_25_DI_D': ('ADX بالای 25 + DI روزانه', '1D'),
    'GOLDEN_DEATH_50_200_4H': ('Golden/Death Cross SMA 50/200', '4H'),
    'TRIPLE_EMA_10_20_50_4H': ('Triple EMA 10/20/50', '4H'),
}

# Diagnostics only: these counters do not participate in signal decisions.
DIAG_COUNTS = {
    key: {"evaluated": 0, "new_signal": 0, "unchanged": 0, "neutral": 0, "insufficient": 0}
    for key in STRATEGIES
}


def reset_diagnostics():
    for counts in DIAG_COUNTS.values():
        for name in counts:
            counts[name] = 0


def adx_calc(df: pd.DataFrame, n: int = 14):
    h, l, c = (df[x].astype(float) for x in ('high','low','close'))
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    pdi = 100 * pdm.ewm(alpha=1/n, adjust=False).mean() / atr.replace(0, np.nan)
    mdi = 100 * mdm.ewm(alpha=1/n, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (pdi-mdi).abs() / (pdi+mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1/n, adjust=False).mean()
    return adx, pdi, mdi


def state_from_entries(entry_long: pd.Series, entry_short: pd.Series) -> pd.Series:
    el = np.nan_to_num(entry_long.to_numpy(dtype=float), nan=0).astype(bool)
    es = np.nan_to_num(entry_short.to_numpy(dtype=float), nan=0).astype(bool)
    out = np.zeros(len(el), dtype=np.int8)
    cur = 0
    for i in range(len(el)):
        if cur == 1 and es[i]: cur = -1
        elif cur == -1 and el[i]: cur = 1
        elif cur == 0:
            if el[i]: cur = 1
            elif es[i]: cur = -1
        out[i] = cur
    return pd.Series(out, index=entry_long.index, dtype=int)


def fetch_klines(symbol: str, interval: str, bars: int) -> pd.DataFrame:
    seconds = 86400 if interval == 'Day1' else 14400
    end = int(time.time())
    start = end - seconds * (bars + 5)
    url = f'{BASE_URL}/api/v1/contract/kline/{symbol}'
    r = requests.get(url, params={'interval': interval, 'start': start, 'end': end}, timeout=25)
    r.raise_for_status()
    payload = r.json()
    if not payload.get('success') or not payload.get('data'):
        raise RuntimeError(f'{symbol} {interval}: API returned no data: {payload}')
    data = payload['data']
    # MEXC contract kline returns parallel arrays.
    if isinstance(data, dict):
        keys = ['time','open','high','low','close','vol']
        missing = [k for k in keys if k not in data]
        if missing: raise RuntimeError(f'MEXC response missing {missing}: {symbol} {interval}')
        df = pd.DataFrame({k: data[k] for k in keys})
        df = df.rename(columns={'vol':'volume'})
    elif isinstance(data, list):
        # Defensive support for row arrays [time,open,high,low,close,vol,...]
        df = pd.DataFrame(data)
        if df.shape[1] < 6: raise RuntimeError(f'Unexpected kline row shape for {symbol}')
        df = df.iloc[:,:6]
        df.columns = ['time','open','high','low','close','volume']
    else:
        raise RuntimeError(f'Unexpected MEXC kline format for {symbol}')
    df['time'] = pd.to_numeric(df.time, errors='coerce')
    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().sort_values('time').drop_duplicates('time')
    # Remove current incomplete candle. Only closed candles may produce signals.
    df = df[df.time + seconds <= end]
    df.index = pd.to_datetime(df.pop('time'), unit='s', utc=True)
    if len(df) < (205 if interval == 'Hour4' else 220):
        raise RuntimeError(f'Not enough closed {interval} candles for {symbol}: {len(df)}')
    return df


def evaluate_symbol(symbol: str):
    daily = fetch_klines(symbol, 'Day1', 320)
    h4 = fetch_klines(symbol, 'Hour4', 360)
    out = []
    # EMA 12/26 daily; state changes only after the daily candle has closed.
    dc = daily.close.astype(float)
    e12, e26 = dc.ewm(span=12, adjust=False).mean(), dc.ewm(span=26, adjust=False).mean()
    ema_state = pd.Series(np.where(e12 > e26, 1, -1), index=daily.index)
    out.append(('EMA_12_26_D', daily, ema_state, {'EMA12':float(e12.iloc[-1]),'EMA26':float(e26.iloc[-1])}))

    adx, pdi, mdi = adx_calc(daily)
    adx_state = state_from_entries((adx > 25) & (pdi > mdi), (adx > 25) & (mdi > pdi))
    out.append(('ADX_25_DI_D', daily, adx_state, {'ADX14':float(adx.iloc[-1]),'DI+':float(pdi.iloc[-1]),'DI-':float(mdi.iloc[-1])}))

    c = h4.close.astype(float)
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    golden_state = pd.Series(np.where(sma50 > sma200, 1, -1), index=h4.index).where(sma200.notna(), 0)
    out.append(('GOLDEN_DEATH_50_200_4H', h4, golden_state, {'SMA50':float(sma50.iloc[-1]),'SMA200':float(sma200.iloc[-1])}))

    e10, e20, e50 = (c.ewm(span=x, adjust=False).mean() for x in (10,20,50))
    triple_state = state_from_entries((e10>e20)&(e20>e50), (e10<e20)&(e20<e50))
    out.append(('TRIPLE_EMA_10_20_50_4H', h4, triple_state, {'EMA10':float(e10.iloc[-1]),'EMA20':float(e20.iloc[-1]),'EMA50':float(e50.iloc[-1])}))

    signals=[]
    for key, frame, state, details in out:
        state = state.dropna()
        counts = DIAG_COUNTS[key]
        if len(state) < 2:
            counts["insufficient"] += 1
            print(f"[DIAG] {symbol} | {key} | insufficient_state_history={len(state)}")
            continue
        prev, cur = int(state.iloc[-2]), int(state.iloc[-1])
        counts["evaluated"] += 1
        if cur == 0:
            counts["neutral"] += 1
            result = "neutral_state"
        elif cur == prev:
            counts["unchanged"] += 1
            result = "state_unchanged"
        else:
            counts["new_signal"] += 1
            result = "NEW_SIGNAL"
        print(
            f"[DIAG] {symbol} | {key} | previous={prev} current={cur} "
            f"result={result} candle={frame.index[-1].isoformat()}"
        )
        if cur == prev or cur == 0:
            continue
        candle_time = frame.index[-1]
        price = float(frame.close.iloc[-1])
        signals.append({
            'id': f'{symbol}:{key}:{int(candle_time.timestamp())}:{cur}',
            'symbol': symbol, 'strategy': key, 'strategy_label': STRATEGIES[key][0],
            'timeframe': STRATEGIES[key][1], 'direction': 'LONG' if cur > 0 else 'SHORT',
            'price': price, 'candle_time': candle_time.isoformat(), 'details': details,
        })
    return signals


def load_state():
    if STATE_PATH.exists():
        try: return json.loads(STATE_PATH.read_text(encoding='utf-8'))
        except Exception: pass
    return {'sent_ids': []}


def send_telegram(text: str) -> bool:
    if not TOKEN or not CHAT_ID:
        print('\n[TELEGRAM NOT CONFIGURED]\n' + text)
        return False
    url = f'https://api.telegram.org/bot{TOKEN}/sendMessage'
    r = requests.post(url, json={'chat_id':CHAT_ID,'text':text,'parse_mode':'HTML','disable_web_page_preview':True}, timeout=25)
    r.raise_for_status()
    data = r.json()
    if not data.get('ok'): raise RuntimeError(f'Telegram send failed: {data}')
    return True


def format_signal(s):
    direction = '🟢 LONG' if s['direction']=='LONG' else '🔴 SHORT'
    details = '\n'.join(f"• {k}: {v:.4f}" for k,v in s['details'].items() if np.isfinite(v))
    return (f"{direction} | <b>{s['symbol']}</b>\n"
            f"استراتژی: {s['strategy_label']}\n"
            f"تایم‌فریم: {s['timeframe']}\n"
            f"قیمت بسته‌شدن: <code>{s['price']:.8g}</code>\n"
            f"زمان کندل: {s['candle_time']}\n{details}\n"
            f"منبع قیمت: MEXC Futures\n"
            f"⚠️ فقط سیگنال آزمایشی؛ سفارش خودکار ثبت نمی‌شود.")


def main():
    reset_diagnostics()
    state = load_state()
    sent = set(state.get('sent_ids', []))
    new_signals = []
    successful_symbols = 0
    failed_symbols = 0
    sent_count = 0
    send_failed_count = 0

    print(f"[INFO] Starting Four Strategy Crypto Signals scan: {len(SYMBOLS)} symbols")
    print(f"[INFO] Market data provider: MEXC Futures | base_url={BASE_URL}")
    print(f"[INFO] Telegram configured: {'yes' if TOKEN and CHAT_ID else 'no'}")

    for symbol in SYMBOLS:
        try:
            symbol_signals = evaluate_symbol(symbol)
            successful_symbols += 1
            new_signals.extend(sig for sig in symbol_signals if sig['id'] not in sent)
        except Exception as e:
            failed_symbols += 1
            print(f'[ERROR] {symbol}: {type(e).__name__}: {e}')

    print(f"[DIAG] Symbol scan summary: successful={successful_symbols} failed={failed_symbols} total={len(SYMBOLS)}")
    print("[DIAG] Strategy evaluation summary:")
    for key, counts in DIAG_COUNTS.items():
        print(
            f"[DIAG] {key}: evaluated={counts['evaluated']} "
            f"new_signal={counts['new_signal']} unchanged={counts['unchanged']} "
            f"neutral={counts['neutral']} insufficient={counts['insufficient']}"
        )

    for sig in new_signals:
        msg = format_signal(sig)
        try:
            sent_ok = send_telegram(msg)
        except Exception as e:
            send_failed_count += 1
            print(f"[ERROR] Telegram send failed for {sig['symbol']} {sig['strategy']}: {type(e).__name__}: {e}")
            continue
        print(msg.replace('<b>','').replace('</b>','').replace('<code>','').replace('</code>',''))
        if sent_ok:
            sent.add(sig['id'])
            sent_count += 1
        else:
            send_failed_count += 1

    state['sent_ids'] = list(sent)[-2500:]
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')

    print(
        f"Finished. New signals: {len(new_signals)} / scanned symbols: {len(SYMBOLS)} "
        f"| telegram_sent={sent_count} telegram_failed={send_failed_count}"
    )
    if successful_symbols == 0 and SYMBOLS:
        raise SystemExit("All symbols failed during market-data retrieval/analysis; check [ERROR] lines above.")
    if new_signals and sent_count == 0 and send_failed_count:
        raise SystemExit("New signals were found, but none could be delivered to Telegram.")

if __name__ == '__main__':
    main()
