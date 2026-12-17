#!/usr/bin/env python3
"""Download a reusable one-year MEXC USDT perpetual market archive.

Primary archive: every active USDT perpetual contract, complete 4h candles.
Execution detail: 5m candles for the top-N contracts by current 24h turnover.
All timestamps are UTC candle-open timestamps. Incomplete candles are excluded.
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, os, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any
import requests

BASE = 'https://contract.mexc.com/api/v1'
FIELDS = ['time','open','high','low','close','volume','quote_volume']
INTERVALS = {'4h': ('Hour4', 14400, 1800), '5m': ('Min5', 300, 1800)}

class ArchiveError(RuntimeError): pass

def utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace('+00:00','Z')

def request_json(session: requests.Session, path: str, params=None, retries=7):
    url = BASE + path
    last = None
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=35)
            if r.status_code == 429:
                time.sleep(float(r.headers.get('Retry-After', min(30, 2 + attempt*3))))
                continue
            r.raise_for_status()
            obj = r.json()
            if isinstance(obj, dict) and obj.get('success') is False:
                raise ArchiveError(f'API rejected {path}: {str(obj)[:300]}')
            return obj
        except (requests.RequestException, ValueError, ArchiveError) as e:
            last = e
            if isinstance(e, ArchiveError):
                raise
            time.sleep(min(25, 1.2 * (2 ** attempt)))
    raise ArchiveError(f'Request failed {url}: {last}')

def unwrap(obj):
    if isinstance(obj, dict) and 'data' in obj: return obj['data']
    return obj

def discover_symbols(session):
    details = unwrap(request_json(session, '/contract/detail'))
    if isinstance(details, dict): details = details.get('data', details.get('list', []))
    if not isinstance(details, list): raise ArchiveError('Unexpected contract/detail response')
    tickers = unwrap(request_json(session, '/contract/ticker'))
    if isinstance(tickers, dict): tickers = tickers.get('data', tickers.get('list', []))
    if not isinstance(tickers, list): raise ArchiveError('Unexpected contract/ticker response')
    turnover = {}
    for t in tickers:
        if not isinstance(t, dict): continue
        sym = str(t.get('symbol','')).upper()
        try: turnover[sym] = float(t.get('amount24', t.get('turnover24', t.get('quoteVolume', 0))) or 0)
        except (TypeError, ValueError): turnover[sym] = 0.0
    found=[]
    for d in details:
        if not isinstance(d, dict): continue
        sym = str(d.get('symbol','')).upper()
        quote = str(d.get('quoteCoin', d.get('quoteAsset',''))).upper()
        settle = str(d.get('settleCoin','')).upper()
        try: state = int(d.get('state', 0))
        except (TypeError, ValueError): state = -1
        if sym.endswith('_USDT') and (quote == 'USDT' or settle == 'USDT') and state == 0 and sym in turnover:
            found.append({'symbol':sym, 'turnover_24h':turnover[sym], 'state':state,
                          'quote_coin':quote or settle, 'contract_size':d.get('contractSize'),
                          'max_leverage':d.get('maxLeverage'), 'maker_fee_rate':d.get('makerFeeRate'),
                          'taker_fee_rate':d.get('takerFeeRate')})
    found.sort(key=lambda x: x['symbol'])
    if not found: raise ArchiveError('No active USDT perpetual contracts discovered; archive aborted')
    return found

def parse_klines(payload):
    data = unwrap(payload)
    if isinstance(data, dict) and isinstance(data.get('data'), dict): data=data['data']
    if not isinstance(data, dict): raise ArchiveError(f'Unexpected kline body: {str(payload)[:250]}')
    time_arr=data.get('time'); o=data.get('open'); h=data.get('high'); l=data.get('low'); c=data.get('close')
    if not all(isinstance(x,list) for x in (time_arr,o,h,l,c)):
        raise ArchiveError('Kline response missing time/open/high/low/close arrays')
    v=data.get('vol',data.get('volume',[])) or []
    q=data.get('amount',data.get('quoteVolume',[])) or []
    out=[]
    for i in range(min(map(len,(time_arr,o,h,l,c)))):
        try:
            ts=int(float(time_arr[i])); ts=ts//1000 if ts>10_000_000_000 else ts
            op,hi,lo,cl=map(float,(o[i],h[i],l[i],c[i]))
            vol=float(v[i]) if i<len(v) and v[i] not in (None,'') else 0.0
            qv=float(q[i]) if i<len(q) and q[i] not in (None,'') else 0.0
            if ts>0 and min(op,hi,lo,cl)>0 and hi>=max(op,cl,lo) and lo<=min(op,cl,hi) and vol>=0:
                out.append(dict(time=ts,open=op,high=hi,low=lo,close=cl,volume=vol,quote_volume=qv))
        except (ValueError,TypeError,IndexError): continue
    return out, bool(q)

def fetch_interval(session, symbol, start, end, interval, delay):
    label, step, chunk_bars = INTERVALS[interval]
    # MEXC contract kline uses underscore symbols and inclusive start/end seconds.
    got={}; calls=0; quote_real=True; cursor=start-(start%step)
    while cursor < end:
        chunk_end=min(end, cursor + step*(chunk_bars-1))
        payload=request_json(session, f'/contract/kline/{symbol}', {'interval':label,'start':cursor,'end':chunk_end})
        rows, has_quote=parse_klines(payload); calls+=1; quote_real = quote_real and has_quote
        for row in rows:
            ts=row['time']
            if start <= ts and ts+step <= end: got[ts]=row
        cursor=chunk_end+step
        if delay: time.sleep(delay)
    rows=[got[t] for t in sorted(got)]
    if not rows: raise ArchiveError(f'{symbol} {interval}: provider returned no candles')
    return rows, calls, quote_real

def add_features(rows):
    """Add causal indicators and candle/volume structure; never reads future bars."""
    out=[]; closes=[]; volumes=[]; ema={20:None,50:None,200:None}
    prev=None; tr_smooth=plus_smooth=minus_smooth=None
    avg_gain=avg_loss=None; dx_values=[]; adx=None
    for i,r in enumerate(rows):
        c=r['close']; h=r['high']; l=r['low']; o=r['open']; v=r['volume']
        if prev is None:
            tr=h-l; up_move=down_move=0.0; change=0.0
        else:
            tr=max(h-l,abs(h-prev['close']),abs(l-prev['close']))
            up_move=h-prev['high']; down_move=prev['low']-l
            change=c-prev['close']
        plus_dm=up_move if up_move>down_move and up_move>0 else 0.0
        minus_dm=down_move if down_move>up_move and down_move>0 else 0.0
        if tr_smooth is None:
            tr_smooth=tr; plus_smooth=plus_dm; minus_smooth=minus_dm
        else:
            tr_smooth=tr_smooth-(tr_smooth/14)+tr
            plus_smooth=plus_smooth-(plus_smooth/14)+plus_dm
            minus_smooth=minus_smooth-(minus_smooth/14)+minus_dm
        plus_di=100*plus_smooth/tr_smooth if tr_smooth else 0.0
        minus_di=100*minus_smooth/tr_smooth if tr_smooth else 0.0
        di_sum=plus_di+minus_di
        dx=100*abs(plus_di-minus_di)/di_sum if di_sum else 0.0
        dx_values.append(dx)
        if len(dx_values)==14: adx=sum(dx_values)/14
        elif len(dx_values)>14: adx=((adx*13)+dx)/14
        if prev is None:
            avg_gain=avg_loss=None
        elif avg_gain is None:
            # Seed Wilder RSI after 14 price changes.
            gains=[max(rows[j]['close']-rows[j-1]['close'],0) for j in range(1,min(i+1,15))]
            losses=[max(rows[j-1]['close']-rows[j]['close'],0) for j in range(1,min(i+1,15))]
            if len(gains)==14:
                avg_gain=sum(gains)/14; avg_loss=sum(losses)/14
        else:
            avg_gain=(avg_gain*13+max(change,0))/14
            avg_loss=(avg_loss*13+max(-change,0))/14
        rsi=None if avg_gain is None else (100.0 if avg_loss==0 else 100-100/(1+avg_gain/avg_loss))
        closes.append(c); volumes.append(v)
        for period in ema:
            alpha=2/(period+1); ema[period]=c if ema[period] is None else ema[period]+alpha*(c-ema[period])
        def mean_tail(seq,n): return sum(seq[-n:])/n if len(seq)>=n else None
        vol20=mean_tail(volumes,20); vol50=mean_tail(volumes,50)
        body=abs(c-o); candle_range=max(h-l,1e-15)
        returns={f'return_{n}':(c/closes[-n-1]-1)*100 if len(closes)>n else None for n in (1,3,6,12,24,42)}
        prior20=rows[max(0,i-20):i]; prior50=rows[max(0,i-50):i]
        high20=max((x['high'] for x in prior20),default=None); low20=min((x['low'] for x in prior20),default=None)
        high50=max((x['high'] for x in prior50),default=None); low50=min((x['low'] for x in prior50),default=None)
        atr14=tr_smooth/14 if i>=13 else None
        item=dict(r)
        item.update({**returns,'ema20':ema[20],'ema50':ema[50],'ema200':ema[200],
            'ema20_distance_pct':(c/ema[20]-1)*100,'ema50_distance_pct':(c/ema[50]-1)*100,
            'ema200_distance_pct':(c/ema[200]-1)*100,'atr14':atr14,
            'atr14_pct':atr14/c*100 if atr14 is not None else None,'rsi14':rsi,
            'adx14':adx,'plus_di14':plus_di if i>=13 else None,'minus_di14':minus_di if i>=13 else None,
            'volume_sma20':vol20,'volume_sma50':vol50,
            'relative_volume20':v/vol20 if vol20 else None,'relative_volume50':v/vol50 if vol50 else None,
            'candle_range_pct':candle_range/c*100,'body_pct_of_range':body/candle_range*100,
            'upper_wick_pct_of_range':(h-max(o,c))/candle_range*100,
            'lower_wick_pct_of_range':(min(o,c)-l)/candle_range*100,
            'prior_high20':high20,'prior_low20':low20,'prior_high50':high50,'prior_low50':low50,
            'breakout_up_20_pct':(c/high20-1)*100 if high20 else None,
            'breakout_down_20_pct':(c/low20-1)*100 if low20 else None})
        out.append(item); prev=r
    return out

def aggregate_from_5m(rows, bars_per_group):
    """Aggregate complete UTC-aligned 5m groups only."""
    seconds=300*bars_per_group; buckets={}
    for row in rows:
        bucket=(row['time']//seconds)*seconds
        buckets.setdefault(bucket,[]).append(row)
    out=[]
    for bucket,group in sorted(buckets.items()):
        group=sorted(group,key=lambda x:x['time'])
        if len(group)!=bars_per_group: continue
        if any(group[j]['time'] != bucket+j*300 for j in range(bars_per_group)): continue
        out.append({'time':bucket,'open':group[0]['open'],'high':max(x['high'] for x in group),
            'low':min(x['low'] for x in group),'close':group[-1]['close'],
            'volume':sum(x['volume'] for x in group),'quote_volume':sum(x['quote_volume'] for x in group)})
    return out

def write_gz_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(rows[0].keys())
    with gzip.open(path,'wt',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def coverage(rows,start,end,step):
    expected=max(0,(end-start)//step)
    actual=len(rows); times={r['time'] for r in rows}
    gaps=max(0,expected-actual)
    return {'expected_candles':expected,'actual_candles':actual,
            'coverage_pct':round(actual/expected*100,3) if expected else 0,
            'missing_candles':gaps,'gap_count':sum(1 for a,b in zip(sorted(times),sorted(times)[1:]) if b-a!=step),
            'first_candle_utc':utc(min(times)) if times else None,
            'last_candle_utc':utc(max(times)) if times else None}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--days',type=int,default=365)
    p.add_argument('--execution-symbols',type=int,default=20,help='Top N by 24h turnover also receive full 5m history; 0 disables 5m')
    p.add_argument('--min-coverage',type=float,default=98.0)
    p.add_argument('--delay',type=float,default=0.12)
    p.add_argument('--output',type=Path,default=Path('market_archive_1y'))
    p.add_argument('--start',default='')
    p.add_argument('--end',default='')
    args=p.parse_args()
    now=int(time.time()); end=int(datetime.strptime(args.end,'%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()) if args.end else now
    start=int(datetime.strptime(args.start,'%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()) if args.start else end-args.days*86400
    # End is floored to UTC 4h boundary; exclude currently forming candles.
    end=(end//14400)*14400
    start=(start//14400)*14400
    if end<=start: raise SystemExit('Invalid date range')
    session=requests.Session(); session.headers.update({'User-Agent':'Mozilla/5.0 (compatible; MarketArchiveBot/1.0)','Accept':'application/json'})
    args.output.mkdir(parents=True,exist_ok=True)
    symbols=discover_symbols(session)
    (args.output/'universe.json').write_text(json.dumps({'source':'MEXC USDT perpetual contract detail + ticker','retrieved_at_utc':utc(now),'contracts':symbols},indent=2),encoding='utf-8')
    print(f'Discovered {len(symbols)} active USDT perpetual contracts')
    summary=[]; errors=[]
    for n,contract in enumerate(symbols,1):
        sym=contract['symbol']; print(f'[{n}/{len(symbols)}] 4h {sym}',flush=True)
        try:
            rows,calls,quote_real=fetch_interval(session,sym,start,end,'4h',args.delay)
            feat=add_features(rows)
            cov=coverage(rows,start,end,14400)
            write_gz_csv(args.output/'candles_4h'/f'{sym}.csv.gz',rows)
            write_gz_csv(args.output/'features_4h'/f'{sym}.csv.gz',feat)
            item={'symbol':sym,'interval':'4h','source':'MEXC','api_calls':calls,'quote_volume_available':quote_real,**cov}
            item['status']='complete' if cov['coverage_pct']>=args.min_coverage else 'partial'
            summary.append(item)
        except Exception as e:
            errors.append({'symbol':sym,'interval':'4h','error':str(e)[:500]}); print(f'ERROR {sym}: {e}',flush=True)
    # 5m detail is deliberately limited to highest-turnover contracts to keep the archive practical.
    chosen=sorted(symbols,key=lambda x:x['turnover_24h'],reverse=True)[:max(0,args.execution_symbols)]
    for n,contract in enumerate(chosen,1):
        sym=contract['symbol']; print(f'[{n}/{len(chosen)}] 5m {sym}',flush=True)
        try:
            rows,calls,quote_real=fetch_interval(session,sym,start,end,'5m',args.delay)
            cov=coverage(rows,start,end,300)
            write_gz_csv(args.output/'candles_5m_execution'/f'{sym}.csv.gz',rows)
            rows15=aggregate_from_5m(rows,3); rows1h=aggregate_from_5m(rows,12)
            if rows15: write_gz_csv(args.output/'candles_15m_derived'/f'{sym}.csv.gz',rows15)
            if rows1h: write_gz_csv(args.output/'candles_1h_derived'/f'{sym}.csv.gz',rows1h)
            summary.append({'symbol':sym,'interval':'5m','source':'MEXC','api_calls':calls,
                            'quote_volume_available':quote_real,**cov,
                            'status':'complete' if cov['coverage_pct']>=args.min_coverage else 'partial'})
        except Exception as e:
            errors.append({'symbol':sym,'interval':'5m','error':str(e)[:500]}); print(f'ERROR 5m {sym}: {e}',flush=True)
    report={'created_at_utc':utc(int(time.time())),'source':'MEXC USDT perpetual public API',
        'start_utc':utc(start),'end_exclusive_utc':utc(end),'days_requested':args.days,
        'universe_count':len(symbols),'execution_5m_symbols':[x['symbol'] for x in chosen],
        'coverage_threshold_pct':args.min_coverage,'summary':summary,'errors':errors,
        'limitations':['4h candles are collected for every discovered active USDT perpetual contract.',
          '5m candles are collected only for top execution-symbol count by current 24h turnover.',
          'Historical contract universe is not reconstructed; current active contracts are used, so delisted contracts may be absent.',
          'Quote volume is marked available only when returned by provider; zero/estimated values must not be treated as verified quote volume.',
          'Indicator columns are causal calculations from available candle history; ADX/DI and funding/open-interest history are not fabricated.']}
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    complete4=sum(1 for x in summary if x['interval']=='4h' and x['status']=='complete')
    partial4=sum(1 for x in summary if x['interval']=='4h' and x['status']!='complete')
    print(f"4h complete={complete4}, partial={partial4}, errors={len(errors)}")
    if complete4==0 or partial4 or any(x['interval']=='4h' for x in errors):
        print('WARNING: archive is incomplete; inspect manifest.json. No full-data claim is made.')
    # Fail the workflow if no complete 4h data, but preserve partial files/artifact for diagnosis.
    if complete4==0: return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
