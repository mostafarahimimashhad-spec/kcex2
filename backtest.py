#!/usr/bin/env python3
"""Historical SHORT strategy test using MEXC public futures 5m candles.
Aggregates to 15m/1h/4h; fee model is intentionally zero per user request.
"""
from __future__ import annotations
import argparse, csv, json, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from statistics import mean
import requests
from strategy import find_setup

URL='https://contract.mexc.com/api/v1/contract/kline/'


def fetch(symbol, start, end, cache, session):
    cache.mkdir(parents=True,exist_ok=True); path=cache/f'{symbol}_{start}_{end}.csv'
    if path.exists():
        with path.open() as f: return list(csv.DictReader(f))
    sym=symbol[:-4]+'_USDT' if symbol.endswith('USDT') else symbol
    rows={}; cursor=start-(start%300); chunk=300*1800
    while cursor < end:
        stop=min(end,cursor+chunk)
        r=session.get(URL+sym,params={'interval':'Min5','start':cursor,'end':stop},timeout=35); r.raise_for_status(); d=r.json().get('data',{})
        if not isinstance(d,dict) or not isinstance(d.get('time'),list): raise RuntimeError(f'{symbol}: unexpected MEXC response {str(d)[:180]}')
        for j,t in enumerate(d['time']):
            try:
                ts=int(t); ts=ts//1000 if ts>10**10 else ts
                if start<=ts<end and ts+300<=end:
                    v=float((d.get('vol') or [0]*len(d['time']))[j]); amount=float((d.get('amount') or [0]*len(d['time']))[j])
                    rows[ts]={'time':ts,'open':float(d['open'][j]),'high':float(d['high'][j]),'low':float(d['low'][j]),'close':float(d['close'][j]),'volume':v,'quote_volume':amount}
            except (ValueError,TypeError,IndexError): pass
        cursor=stop+300; time.sleep(.12)
    out=[rows[k] for k in sorted(rows)]
    if out:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
    return out


def aggregate(rows,n):
    sec=300*n; out=[]; bucket=[]
    for r in rows:
        if not bucket or int(r['time'])//sec==int(bucket[0]['time'])//sec:
            bucket.append(r)
        else:
            if len(bucket)==n and int(bucket[0]['time'])%sec==0:
                out.append(pack(bucket))
            bucket=[r]
    if len(bucket)==n and int(bucket[0]['time'])%sec==0: out.append(pack(bucket))
    return out


def pack(g):
    return {'time':int(g[0]['time']),'open':float(g[0]['open']),'high':max(float(x['high']) for x in g),'low':min(float(x['low']) for x in g),'close':float(g[-1]['close']),'volume':sum(float(x['volume']) for x in g)}


def align_htf(bars, tf_seconds):
    # Most recent fully closed HTF candle at or before each 15m candle.
    result=[]; j=0
    for b in bars:
        t=int(b['time'])+900
        while j+1<len(htf) and int(htf[j+1]['time'])+tf_seconds<=t: j+=1
        result.append(htf[:j+1])
    return result


def run_symbol(symbol, rows):
    c15=aggregate(rows,3); c1=aggregate(rows,12); c4=aggregate(rows,48)
    if len(c15)<120 or len(c1)<60 or len(c4)<60: return [], {'status':'insufficient_history','bars_5m':len(rows)}
    trades=[]; active=None; signals=0
    # Build completed HTF prefixes per 15m timestamp (no look-ahead).
    j1=j4=0
    for i in range(60,len(c15)):
        now=int(c15[i]['time'])+900
        while j1+1<len(c1) and int(c1[j1+1]['time'])+3600<=now: j1+=1
        while j4+1<len(c4) and int(c4[j4+1]['time'])+14400<=now: j4+=1
        if active:
            b=c15[i]; outcome=None; price=None
            # Conservative intrabar assumption: if SL and TP both touched, SL wins.
            if b['high']>=active['sl']: outcome='SL';price=active['sl']
            elif b['low']<=active['tp']: outcome='TP';price=active['tp']
            if outcome:
                risk=active['sl']-active['entry']; r=(active['entry']-price)/risk
                trades.append({**active,'symbol':symbol,'entry_time':c15[active['entry_index']]['time'],'exit_time':b['time'],'exit':price,'result':outcome,'r':r})
                active=None
            continue
        setup=find_setup(c15,c1[:j1+1],c4[:j4+1],i)
        if setup:
            signals+=1; active=setup
    if active:
        b=c15[-1]; trades.append({**active,'symbol':symbol,'entry_time':c15[active['entry_index']]['time'],'exit_time':b['time'],'exit':b['close'],'result':'OPEN','r':(active['entry']-b['close'])/(active['sl']-active['entry'])})
    return trades, {'status':'ok','bars_5m':len(rows),'bars_15m':len(c15),'signals':signals}


def main():
    p=argparse.ArgumentParser();p.add_argument('--days',type=int,default=365);p.add_argument('--symbols',default='BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,DOGEUSDT,BNBUSDT,ADAUSDT,LINKUSDT,AVAXUSDT,TRXUSDT');p.add_argument('--cache',default='cache');p.add_argument('--out',default='results');a=p.parse_args()
    end=int(datetime.now(timezone.utc).timestamp()); start=end-a.days*86400; session=requests.Session();session.headers['User-Agent']='Mozilla/5.0 ShortVolumeBreakoutBacktest/1.0'
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True); alltr=[]; coverage={}
    syms=[x.strip().upper() for x in a.symbols.split(',') if x.strip()]
    for n,s in enumerate(syms,1):
        try:
            rows=fetch(s,start-35*86400,end,Path(a.cache),session); tr,meta=run_symbol(s,rows); alltr.extend([x for x in tr if int(x.get('entry_time',0))>=start]); coverage[s]=meta
            print(f'[{n}/{len(syms)}] {s}: {len(rows):,} 5m bars, {len(tr)} trades')
        except Exception as e: coverage[s]={'status':'error','error':str(e)};print(f'[{n}/{len(syms)}] {s}: ERROR {e}')
    closed=[t for t in alltr if t['result']!='OPEN']; wins=[t for t in closed if t['r']>0]; losses=[t for t in closed if t['r']<0]
    gp=sum(t['r'] for t in wins); gl=-sum(t['r'] for t in losses); net=sum(t['r'] for t in closed)
    report={'period_days':a.days,'symbols':syms,'fees_included':False,'slippage_included':False,'trades_closed':len(closed),'open_trades':len(alltr)-len(closed),'wins':len(wins),'losses':len(losses),'win_rate_pct':round(100*len(wins)/len(closed),2) if closed else 0,'net_r':round(net,3),'avg_r':round(net/len(closed),4) if closed else 0,'profit_factor':round(gp/gl,3) if gl else None,'gross_profit_r':round(gp,3),'gross_loss_r':round(gl,3),'coverage':coverage}
    with (out/'trades.csv').open('w',newline='') as f:
        fields=['symbol','direction','entry_time','entry_index','entry','sl','tp','level','volume_ratio','exit_time','exit','result','r'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(alltr)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'REPORT_FA.txt').write_text('\n'.join([f"بک‌تست {a.days} روزه SHORT فقط",f"تعداد معاملات بسته: {len(closed)}",f"درصد برد: {report['win_rate_pct']}%",f"مجموع R: {report['net_r']}",f"میانگین R: {report['avg_r']}",f"Profit Factor: {report['profit_factor']}",'کارمزد: صفر (طبق درخواست)','اسلیپیج: صفر (برای واقع‌بینی باید جداگانه بررسی شود)']),encoding='utf-8')
    print(json.dumps(report,indent=2)); return 0 if closed else 2
if __name__=='__main__': raise SystemExit(main())
