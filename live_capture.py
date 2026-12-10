#!/usr/bin/env python3
"""Prospective live snapshots for factors without historical archives.
Read-only public Binance Futures REST snapshots; no trading or credentials."""
import argparse,csv,gzip,time
from datetime import datetime,timezone
from pathlib import Path
import requests
BASE='https://fapi.binance.com'
def main():
 p=argparse.ArgumentParser(); p.add_argument('--symbols',default='BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,DOGEUSDT'); p.add_argument('--interval',type=int,default=60); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results'/'orderbook_live_capture.csv.gz'); a=p.parse_args()
 a.output.parent.mkdir(parents=True,exist_ok=True); fields=['timestamp','symbol','source','best_bid','best_ask','spread_pct','bid_notional_5','ask_notional_5','depth_imbalance_5','bid_notional_20','ask_notional_20','depth_imbalance_20','vote_orderbook_imbalance','error']
 exists=a.output.exists() and a.output.stat().st_size>0
 while True:
  with gzip.open(a.output,'at',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=fields)
   if not exists:w.writeheader();exists=True
   for symbol in [x.strip().upper() for x in a.symbols.split(',') if x.strip()]:
    row={'timestamp':datetime.now(timezone.utc).isoformat(),'symbol':symbol,'source':'Binance USD-M depth snapshot'}
    try:
     data=requests.get(BASE+'/fapi/v1/depth',params={'symbol':symbol,'limit':100},timeout=10).json(); bids=data.get('bids',[]); asks=data.get('asks',[])
     if bids and asks:
      bid=float(bids[0][0]);ask=float(asks[0][0]);mid=(bid+ask)/2;row.update(best_bid=bid,best_ask=ask,spread_pct=(ask-bid)/mid*100)
      for n in (5,20):
       bv=sum(float(p)*float(q) for p,q in bids[:n]);av=sum(float(p)*float(q) for p,q in asks[:n]);tot=bv+av
       row[f'bid_notional_{n}']=bv;row[f'ask_notional_{n}']=av;row[f'depth_imbalance_{n}']=(bv-av)/tot if tot else None
      imbalance=row['depth_imbalance_20']
      row['vote_orderbook_imbalance']=1 if imbalance is not None and imbalance>0.12 else -1 if imbalance is not None and imbalance< -0.12 else 0
    except Exception as e: row['error']=str(e)[:160]
    w.writerow(row)
  time.sleep(max(5,a.interval))
if __name__=='__main__':main()
