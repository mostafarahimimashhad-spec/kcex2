#!/usr/bin/env python3
"""Collect 5m MEXC USDT perpetual candles for liquid crypto contracts only."""
import argparse, csv, gzip, json, time
from datetime import datetime, timezone
from pathlib import Path
import requests

BASE='https://contract.mexc.com/api/v1'
STEP=300
CHUNK=1800
EXCLUDE=('STOCK','ETF','INDEX','OIL','SILVER','XAU','XAG','GOLD','NASDAQ','SP500','US500','DJI','DOW','S&P','KORU')

def unwrap(x):
    if isinstance(x,dict) and 'data' in x: return x['data']
    return x

def get(s,path,params=None):
    last=None
    for k in range(7):
        try:
            r=s.get(BASE+path,params=params,timeout=35)
            if r.status_code==429:
                time.sleep(float(r.headers.get('Retry-After',2+k*3))); continue
            r.raise_for_status(); obj=r.json()
            if isinstance(obj,dict) and obj.get('success') is False: raise RuntimeError(str(obj)[:300])
            return obj
        except Exception as e:
            last=e; time.sleep(min(25,1.2*2**k))
    raise RuntimeError(f'{path}: {last}')

def discover(s,limit):
    details=unwrap(get(s,'/contract/detail')); tickers=unwrap(get(s,'/contract/ticker'))
    if isinstance(details,dict): details=details.get('data',details.get('list',[]))
    if isinstance(tickers,dict): tickers=tickers.get('data',tickers.get('list',[]))
    tv={}
    for t in tickers:
        sym=str(t.get('symbol','')).upper()
        try: tv[sym]=float(t.get('amount24',t.get('turnover24',t.get('quoteVolume',0))) or 0)
        except: tv[sym]=0
    out=[]
    for d in details:
        sym=str(d.get('symbol','')).upper(); q=str(d.get('quoteCoin',d.get('quoteAsset',''))).upper(); settle=str(d.get('settleCoin','')).upper()
        try: state=int(d.get('state',0))
        except: state=-1
        if not (sym.endswith('_USDT') and (q=='USDT' or settle=='USDT') and state==0 and sym in tv): continue
        base=sym[:-5]
        if any(x in base for x in EXCLUDE): continue
        if tv[sym]<=0: continue
        out.append({'symbol':sym,'turnover_24h':tv[sym]})
    out.sort(key=lambda x:x['turnover_24h'],reverse=True)
    return out[:limit]

def fetch(s,sym,start,end,delay):
    got={}; cursor=start-(start%STEP); calls=0
    while cursor<end:
        ce=min(end,cursor+STEP*(CHUNK-1))
        obj=get(s,f'/contract/kline/{sym}',{'interval':'Min5','start':cursor,'end':ce})
        data=unwrap(obj)
        if isinstance(data,dict) and isinstance(data.get('data'),dict): data=data['data']
        if not isinstance(data,dict): raise RuntimeError(f'unexpected kline response {sym}')
        arr=[data.get(k) for k in ('time','open','high','low','close')]
        if not all(isinstance(a,list) for a in arr): raise RuntimeError(f'missing kline arrays {sym}')
        vol=data.get('vol',data.get('volume',[])) or []; amt=data.get('amount',data.get('quoteVolume',[])) or []
        for i in range(min(map(len,arr))):
            try:
                ts=int(float(arr[0][i])); ts=ts//1000 if ts>10_000_000_000 else ts
                row={'time':ts,'open':float(arr[1][i]),'high':float(arr[2][i]),'low':float(arr[3][i]),'close':float(arr[4][i]),'volume':float(vol[i]) if i<len(vol) and vol[i] not in ('',None) else 0.0,'quote_volume':float(amt[i]) if i<len(amt) and amt[i] not in ('',None) else 0.0}
                if start<=ts and ts+STEP<=end and min(row[k] for k in ('open','high','low','close'))>0: got[ts]=row
            except (ValueError,TypeError,IndexError): pass
        calls+=1; cursor=ce+STEP
        time.sleep(delay)
    return [got[t] for t in sorted(got)],calls

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--days',type=int,default=365); ap.add_argument('--symbols',type=int,default=30); ap.add_argument('--delay',type=float,default=.12); ap.add_argument('--out',default='crypto_5m_archive'); a=ap.parse_args()
    now=int(time.time()); end=(now//STEP)*STEP; start=end-a.days*86400
    s=requests.Session(); s.headers.update({'User-Agent':'Mozilla/5.0 Crypto5mArchive/1.0','Accept':'application/json'})
    selected=discover(s,a.symbols); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    manifest={'source':'MEXC USDT perpetual public API','start_utc':datetime.fromtimestamp(start,timezone.utc).isoformat(),'end_exclusive_utc':datetime.fromtimestamp(end,timezone.utc).isoformat(),'days':a.days,'requested_symbols':a.symbols,'selected_symbols':selected,'results':[],'errors':[],'limitations':['Current active contracts only; delisted historical contracts are not reconstructed.','Equity-like, index, commodity and ETF-style names are filtered by symbol-name rules; manual review of selected_symbols is still required.','This is public MEXC data, not KCEX execution data.']}
    for i,c in enumerate(selected,1):
        sym=c['symbol']; print(f'[{i}/{len(selected)}] {sym}',flush=True)
        try:
            rows,calls=fetch(s,sym,start,end,a.delay)
            if not rows: raise RuntimeError('no candles returned')
            path=out/f'{sym}.csv.gz'
            with gzip.open(path,'wt',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            expected=(end-start)//STEP; manifest['results'].append({'symbol':sym,'candles':len(rows),'expected':expected,'coverage_pct':round(100*len(rows)/expected,3),'first_utc':datetime.fromtimestamp(rows[0]['time'],timezone.utc).isoformat(),'last_utc':datetime.fromtimestamp(rows[-1]['time'],timezone.utc).isoformat(),'api_calls':calls,'file':path.name})
        except Exception as e:
            manifest['errors'].append({'symbol':sym,'error':str(e)[:500]}); print(f'ERROR {sym}: {e}',flush=True)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f"DONE symbols={len(manifest['results'])} errors={len(manifest['errors'])}",flush=True)
    if not manifest['results']: raise SystemExit(2)
if __name__=='__main__': main()
