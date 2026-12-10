#!/usr/bin/env python3
"""Indicator-free crypto market factor research.

Uses completed Binance USD-M 1h candles as an explicitly external reference.
No orders, PnL, TP/SL or legacy technical indicators are evaluated.
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, os, time, bisect
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from statistics import median
from typing import Any
import requests

ROOT = Path(__file__).resolve().parent
BASE = os.getenv('BINANCE_FUTURES_BASE', 'https://fapi.binance.com').rstrip('/')
DEFAULT_SYMBOLS = ['BTCUSDT','ETHUSDT','SOLUSDT','XRPUSDT','DOGEUSDT','BNBUSDT','BCHUSDT','PEPEUSDT','ZECUSDT','HYPEUSDT','APEUSDT','COMPUSDT','TRUMPUSDT','ARKMUSDT','AXSUSDT','SAGAUSDT']
HOUR = 3600
HORIZONS = (1, 4, 24)
FACTORS = ('orderflow_cvd_1h','orderflow_cvd_4h','market_structure_breakout','liquidity_sweep','open_interest_change','funding_contrarian','long_short_crowding','market_regime','cross_market_relative_strength','orderbook_imbalance','liquidation_pressure','news_event_risk')


def _get(session: requests.Session, path: str, params: dict[str, Any]) -> Any:
    last = None
    for attempt in range(5):
        try:
            r = session.get(BASE + path, params=params, timeout=25)
            if r.status_code == 429:
                time.sleep(min(30, 2 ** (attempt + 1))); continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last = exc
            if attempt < 4: time.sleep(min(12, 0.7 * (2 ** attempt)))
    raise RuntimeError(f'{path} failed: {last}')


def fetch_klines(session: requests.Session, symbol: str, start_ms: int, end_ms: int, cache: Path) -> list[dict[str, Any]]:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f'{symbol}_1h_{start_ms}_{end_ms}.json.gz'
    if path.exists():
        with gzip.open(path, 'rt', encoding='utf-8') as f: return json.load(f)
    rows, cursor = [], start_ms
    while cursor < end_ms:
        payload = _get(session, '/fapi/v1/klines', {'symbol':symbol,'interval':'1h','startTime':cursor,'endTime':end_ms,'limit':1500})
        if not isinstance(payload, list) or not payload: break
        for x in payload:
            try:
                rows.append({'time':int(x[0])//1000,'open':float(x[1]),'high':float(x[2]),'low':float(x[3]),'close':float(x[4]),'volume':float(x[5]),'quote_volume':float(x[7]),'taker_buy_base':float(x[9]),'taker_buy_quote':float(x[10]),'close_time':int(x[6])//1000})
            except (ValueError,TypeError,IndexError): continue
        nxt = int(payload[-1][0]) + HOUR*1000
        if nxt <= cursor: break
        cursor = nxt
        if len(payload) < 1500: break
        time.sleep(0.08)
    rows.sort(key=lambda x:x['time'])
    with gzip.open(path,'wt',encoding='utf-8') as f: json.dump(rows,f,separators=(',',':'))
    return rows


def fetch_time_series(session: requests.Session, path: str, symbol: str, start_ms: int, end_ms: int, cache: Path, label: str) -> list[dict[str, Any]]:
    """Fetch bounded public futures series. Some Binance data endpoints only retain ~30 days."""
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f'{symbol}_{label}_{start_ms}_{end_ms}.json.gz'
    if file.exists():
        with gzip.open(file,'rt',encoding='utf-8') as f: return json.load(f)
    rows=[]; cursor=start_ms; failed=False
    while cursor < end_ms:
        params={'symbol':symbol,'startTime':cursor,'endTime':end_ms,'limit':500}
        if label!='funding': params['period']='1h'
        try: payload=_get(session,path,params)
        except Exception:
            failed=True; break
        if not isinstance(payload,list) or not payload: break
        rows.extend(x for x in payload if isinstance(x,dict))
        ts_key='fundingTime' if label=='funding' else 'timestamp'
        last=max((int(x.get(ts_key,0)) for x in payload if str(x.get(ts_key,'')).isdigit()),default=0)
        if not last: break
        nxt=last+1
        if nxt<=cursor: break
        cursor=nxt
        if len(payload)<500: break
        time.sleep(0.08)
    rows.sort(key=lambda x:int(x.get('timestamp',0)))
    # Cache even an empty response, but mark it in coverage as unavailable.
    with gzip.open(file,'wt',encoding='utf-8') as f: json.dump(rows,f,separators=(',',':'))
    return rows


def sign_vote(value: float | None, threshold: float, inverse: bool=False) -> int | None:
    if value is None or not math.isfinite(value): return None
    if value > threshold: return -1 if inverse else 1
    if value < -threshold: return 1 if inverse else -1
    return 0


def _ret(rows: list[dict[str,Any]], i: int, bars: int) -> float | None:
    if i < bars: return None
    old=float(rows[i-bars]['close']); now=float(rows[i]['close'])
    return (now/old-1)*100 if old>0 else None


def _lookup(rows: list[dict[str,Any]], timestamp: int, key: str) -> float | None:
    # Series are small (up to ~8760 hourly points); rightmost prior timestamp.
    best=None
    for row in rows:
        ts=int(row.get('timestamp',row.get('fundingTime',0)))//1000
        if ts>timestamp: break
        try: best=float(row[key])
        except (KeyError,TypeError,ValueError): continue
    return best


def build_features(all_rows: dict[str,list[dict[str,Any]]], oi: dict[str,list[dict[str,Any]]], funding: dict[str,list[dict[str,Any]]], ls: dict[str,list[dict[str,Any]]], news_rows: list[dict[str,Any]]|None=None) -> list[dict[str,Any]]:
    records=[]
    # Timestamp intersection per symbol; only use data available at or before signal candle close.
    by_time={s:{int(r['time']):i for i,r in enumerate(rows)} for s,rows in all_rows.items()}
    common_times=sorted(set(t for m in by_time.values() for t in m))
    for ts in common_times:
        idxs={s:m[ts] for s,m in by_time.items() if ts in m}
        changes={s:_ret(all_rows[s],i,24) for s,i in idxs.items()}
        valid=[x for x in changes.values() if x is not None]
        breadth=sum(x>0 for x in valid)/len(valid) if valid else None
        btc=changes.get('BTCUSDT'); eth=changes.get('ETHUSDT')
        if btc is not None and eth is not None and btc>0.3 and eth>0.3 and (breadth is None or breadth>0.55): regime=1
        elif btc is not None and eth is not None and btc<-.3 and eth<-.3 and (breadth is None or breadth<.45): regime=-1
        else: regime=0
        market_median=median(valid) if valid else None
        for symbol,i in idxs.items():
            rows=all_rows[symbol]; row=rows[i]
            # Current candle is closed at row.close_time; future labels start after that close.
            signal_ts=int(row['close_time'])
            votes={f:None for f in FACTORS}
            quote=float(row.get('quote_volume') or 0); taker=float(row.get('taker_buy_quote') or 0)
            if quote>0:
                cvd=(2*taker-quote)/quote
                votes['orderflow_cvd_1h']=sign_vote(cvd,0.06)
            if i>=3:
                q=sum(float(x.get('quote_volume') or 0) for x in rows[i-3:i+1])
                b=sum(float(x.get('taker_buy_quote') or 0) for x in rows[i-3:i+1])
                if q>0: votes['orderflow_cvd_4h']=sign_vote((2*b-q)/q,0.04)
            if i>=24:
                prior=rows[i-24:i]
                prev_hi=max(float(x['high']) for x in prior); prev_lo=min(float(x['low']) for x in prior)
                if float(row['close'])>prev_hi: votes['market_structure_breakout']=1
                elif float(row['close'])<prev_lo: votes['market_structure_breakout']=-1
                # Sweep: take prior extreme but close back inside.
                if float(row['high'])>prev_hi and float(row['close'])<prev_hi: votes['liquidity_sweep']=-1
                elif float(row['low'])<prev_lo and float(row['close'])>prev_lo: votes['liquidity_sweep']=1
            oi_val=_lookup(oi.get(symbol,[]),signal_ts*1000,'sumOpenInterestValue')
            oi_prev=_lookup(oi.get(symbol,[]),(signal_ts-4*HOUR)*1000,'sumOpenInterestValue')
            oi_change_pct=None
            if oi_val is not None and oi_prev and oi_prev>0:
                oi_change_pct=(oi_val/oi_prev-1)*100
                # OI expansion confirms the direction of the concurrent 4h price move;
                # OI growth alone is not interpreted as bullish or bearish.
                price_4h=_ret(rows,i,4)
                if oi_change_pct>0.25 and price_4h is not None:
                    votes['open_interest_change']=sign_vote(price_4h,0.15)
            fr=_lookup(funding.get(symbol,[]),signal_ts*1000,'fundingRate')
            if fr is not None:
                votes['funding_contrarian']=-1 if fr>0.0005 else 1 if fr< -0.0005 else 0
            ratio=_lookup(ls.get(symbol,[]),signal_ts*1000,'longShortRatio')
            if ratio is not None:
                votes['long_short_crowding']=-1 if ratio>1.2 else 1 if ratio<0.8 else 0
            if regime: votes['market_regime']=regime
            sr=changes.get(symbol)
            if sr is not None and btc is not None:
                rel=sr-btc
                if rel>1.0 and btc>0: votes['cross_market_relative_strength']=1
                elif rel< -1.0 and btc<0: votes['cross_market_relative_strength']=-1
                elif rel>1.5: votes['cross_market_relative_strength']=1
                elif rel< -1.5: votes['cross_market_relative_strength']=-1
                else: votes['cross_market_relative_strength']=0
            # No historical order-book, liquidation-stream or verified news archive is invented.
            news_vote=None
            if news_rows:
                candidates=[n for n in news_rows if n.get('symbol') in (symbol,'ALL') and int(n.get('timestamp',0))<=signal_ts]
                if candidates:
                    n=candidates[-1]; level=str(n.get('risk_level','')).lower(); direction=str(n.get('direction','')).upper()
                    news_vote=1 if direction=='LONG' else -1 if direction=='SHORT' else 0
                    if level in ('high','critical'): news_vote=0  # high event risk means stand aside
            votes['news_event_risk']=news_vote
            close=float(row['close'])
            out={'signal_time':signal_ts,'symbol':symbol,'reference_price':close,'market_regime':regime,'btc_return_24h_pct':btc,'eth_return_24h_pct':eth,'market_breadth_pct':breadth*100 if breadth is not None else None,'symbol_return_24h_pct':sr,'funding_rate':fr,'open_interest_value':oi_val,'open_interest_change_pct':oi_change_pct,'long_short_ratio':ratio,'orderbook_imbalance':None,'liquidation_pressure':None,'news_vote':news_vote}
            for f,v in votes.items(): out[f'vote_{f}']=v
            for h in HORIZONS:
                j=i+h
                out[f'future_return_{h}h_pct']=(float(rows[j]['close'])/close-1)*100 if j<len(rows) and close>0 else None
                ret=out[f'future_return_{h}h_pct']
                exact_future = j < len(rows) and int(rows[j]['time']) - int(row['time']) == h*HOUR
                if not exact_future:
                    out[f'future_return_{h}h_pct']=None; ret=None
                out[f'outcome_{h}h']=1 if ret is not None and ret>0.10 else -1 if ret is not None and ret< -0.10 else 0 if ret is not None else None
            records.append(out)
    return records


def write_gz_csv(path: Path, rows: list[dict[str,Any]]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with gzip.open(path,'wt',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def accuracy_rows(records: list[dict[str,Any]]) -> list[dict[str,Any]]:
    out=[]
    for factor in FACTORS:
        key='vote_'+factor
        for h in HORIZONS:
            for direction in ('ALL','LONG','SHORT'):
                correct=wrong=neutral=missing=unlabeled=0
                for r in records:
                    v=r.get(key); y=r.get(f'outcome_{h}h')
                    if v is None or v=='':
                        missing+=1; continue
                    v=int(v)
                    if v==0:
                        neutral+=1; continue
                    if direction=='LONG' and v!=1: continue
                    if direction=='SHORT' and v!=-1: continue
                    if y is None:
                        unlabeled+=1; continue
                    if int(y)==0: continue
                    if v==int(y): correct+=1
                    else: wrong+=1
                n=correct+wrong
                out.append({'factor':factor,'horizon_hours':h,'vote_direction':direction,'correct':correct,'wrong':wrong,'directional_votes':n,'neutral_votes':neutral if direction=='ALL' else 0,'missing_votes':missing if direction=='ALL' else 0,'unlabeled_future':unlabeled,'accuracy_pct':round(correct/n*100,4) if n else None})
    return out


def run(days: int, symbols: list[str], output: Path, cache: Path, start_override: int|None=None, end_override: int|None=None) -> dict[str,Any]:
    end=int(end_override or time.time()); start=int(start_override or end-days*86400)
    start_ms=start*1000; end_ms=end*1000
    session=requests.Session(); session.headers.update({'User-Agent':'KCEX-New-Factor-Research/1.0'})
    all_rows={}; coverage={}; oi={}; funding={}; ls={}
    for n,symbol in enumerate(symbols,1):
        print(f'[{n}/{len(symbols)}] downloading {symbol} hourly candles')
        try:
            rows=fetch_klines(session,symbol,start_ms-30*86400*1000,end_ms,cache)
            all_rows[symbol]=rows
            coverage[symbol]={'candles':len(rows),'first_utc':datetime.fromtimestamp(rows[0]['time'],timezone.utc).isoformat() if rows else None,'last_utc':datetime.fromtimestamp(rows[-1]['time'],timezone.utc).isoformat() if rows else None,'source':'Binance USD-M futures 1h klines'}
        except Exception as exc: coverage[symbol]={'error':str(exc)}; continue
        # Binance public OI and account-ratio history have limited retention (roughly 30d).
        for label,path,target in [('oi','/futures/data/openInterestHist',oi),('long_short','/futures/data/globalLongShortAccountRatio',ls)]:
            try: target[symbol]=fetch_time_series(session,path,symbol,max(start_ms,end_ms-30*86400*1000),end_ms,cache,label)
            except Exception: target[symbol]=[]
        try: funding[symbol]=fetch_time_series(session,'/fapi/v1/fundingRate',symbol,start_ms,end_ms,cache,'funding')
        except Exception: funding[symbol]=[]
        coverage[symbol]['oi_points']=len(oi.get(symbol,[])); coverage[symbol]['funding_points']=len(funding.get(symbol,[])); coverage[symbol]['long_short_points']=len(ls.get(symbol,[]))
    if not all_rows: raise RuntimeError('No candle data was downloaded. Check network/API access.')
    # Never use an unfinished current hourly candle as a feature or future outcome.
    for sym in list(all_rows):
        all_rows[sym]=[r for r in all_rows[sym] if int(r.get('close_time',0))<=end]
    news_rows=[]
    news_file=ROOT/'news_events.csv'
    if news_file.exists():
        with news_file.open('r',newline='',encoding='utf-8-sig') as nf:
            for nr in csv.DictReader(line for line in nf if not line.lstrip().startswith('#')):
                try: news_rows.append({'timestamp':int(nr['timestamp']),'symbol':nr.get('symbol','ALL') or 'ALL','risk_level':nr.get('risk_level',''),'direction':nr.get('direction',''),'headline':nr.get('headline',''),'source':nr.get('source','')})
                except (KeyError,TypeError,ValueError): continue
        news_rows.sort(key=lambda x:x['timestamp'])
    records=build_features(all_rows,oi,funding,ls,news_rows)
    # Keep only signal timestamps in requested core window; warmup candles only feed features.
    records=[r for r in records if start<=int(r['signal_time'])<=end]
    output.mkdir(parents=True,exist_ok=True)
    write_gz_csv(output/'factor_votes.csv.gz',records)
    acc=accuracy_rows(records)
    with (output/'factor_accuracy.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(acc[0]) if acc else ['factor']); w.writeheader(); w.writerows(acc)
    (output/'data_coverage.json').write_text(json.dumps({'requested_days':days,'start_utc':datetime.fromtimestamp(start,timezone.utc).isoformat(),'end_utc':datetime.fromtimestamp(end,timezone.utc).isoformat(),'sources':'Binance USD-M public futures data; external reference, not KCEX-native','symbols':coverage,'factor_availability':{'orderflow_cvd_1h':'hourly kline taker-buy quote volume proxy','orderflow_cvd_4h':'4 hourly candles taker-buy quote volume proxy','open_interest_change':'limited public history, approx last 30 days','funding_contrarian':'funding history endpoint; availability varies','long_short_crowding':'limited public history, approx last 30 days','market_regime':'derived from BTC/ETH 24h returns and universe breadth','cross_market_relative_strength':'derived from relative 24h return vs BTC','market_structure_breakout':'derived from prior 24 hourly highs/lows','liquidity_sweep':'derived from prior 24 hourly highs/lows','orderbook_imbalance':'NOT historically available; collect prospectively with live_capture.py','liquidation_pressure':'NOT historically available in this package; collect prospectively from a liquidation stream','news_event_risk':'manual news_events.csv input; no historical news archive bundled'}},ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'summary_fa.txt').write_text(make_report(days,records,acc,coverage),encoding='utf-8')
    return {'records':len(records),'symbols':len(all_rows),'output':str(output),'accuracy':acc,'coverage':coverage}


def make_report(days:int,records:list[dict[str,Any]],acc:list[dict[str,Any]],coverage:dict[str,Any])->str:
    lines=[f'گزارش آزمایش عوامل جدید بازار - {days} روز','='*54,f'تعداد ردیف‌های رأی: {len(records):,}',f'تعداد نمادهای دارای داده کندلی: {len(coverage)}','منبع: Binance USD-M؛ داده مرجع خارجی، نه KCEX','', 'دقت جهت بر اساس قیمت مرجع زمان سیگنال تا قیمت بسته‌شدن ۱، ۴ و ۲۴ ساعت بعد است.','رأی‌ها: 1=LONG، -1=SHORT، 0=خنثی، خالی=داده موجود نیست.','']
    for h in HORIZONS:
        lines.append(f'افق {h} ساعت:')
        rows=sorted((x for x in acc if x['horizon_hours']==h and x.get('vote_direction')=='ALL' and x['accuracy_pct'] is not None),key=lambda x:x['accuracy_pct'],reverse=True)
        for x in rows[:8]: lines.append(f"  {x['factor']}: {x['accuracy_pct']}% | درست {x['correct']} | غلط {x['wrong']} | رأی جهت‌دار {x['directional_votes']}")
        lines.append('')
    lines += ['محدودیت‌های مهم:','- دفتر سفارشات تاریخی، داده لیکوییدیشن و آرشیو اخبار در این بک‌تست موجود نیست؛ خالی ثبت می‌شوند، نه حدس زده.','- Open Interest و نسبت Long/Short در API عمومی تاریخچه محدود (حدود ۳۰ روز) دارند؛ پوشش واقعی در data_coverage.json ثبت می‌شود.','- CVD از حجم خرید تیکر در کندل یک‌ساعته استخراج شده و جایگزین کامل تیک‌دیتای واقعی نیست.','- نتیجه‌ها احتمال موفقیت معامله یا سودآوری نیستند؛ فقط تطابق رأی عامل با جهت قیمت آینده‌اند.','- برای جلوگیری از نشت آینده، ویژگی‌ها فقط از کندل‌ها و داده‌هایی استفاده می‌کنند که timestamp آن‌ها تا زمان سیگنال رسیده باشد.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--days',type=int,choices=(30,365),required=True); p.add_argument('--symbols',default=','.join(DEFAULT_SYMBOLS)); p.add_argument('--output',type=Path,default=ROOT/'results'); p.add_argument('--cache',type=Path,default=ROOT/'data_cache'); p.add_argument('--start-utc',type=int); p.add_argument('--end-utc',type=int)
    a=p.parse_args(); symbols=[x.strip().upper() for x in a.symbols.split(',') if x.strip()]
    result=run(a.days,symbols,a.output/f'{a.days}d',a.cache,a.start_utc,a.end_utc)
    print(f"Done: {result['records']} rows -> {result['output']}")

if __name__=='__main__': main()
