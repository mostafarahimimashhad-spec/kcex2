#!/usr/bin/env python3
"""Capture Binance USD-M forced-liquidation events prospectively (no backfill)."""
import argparse,csv,gzip,json,time
from pathlib import Path
from datetime import datetime,timezone
try:
 import websocket
except ImportError as exc:
 raise SystemExit('Install requirements first: pip install -r requirements.txt') from exc

def main():
 p=argparse.ArgumentParser();p.add_argument('--symbols',default='BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,DOGEUSDT');p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results'/'liquidation_events.csv.gz');a=p.parse_args()
 streams='/'.join(f'{s.strip().lower()}@forceOrder' for s in a.symbols.split(',') if s.strip())
 url='wss://fstream.binance.com/stream?streams='+streams
 a.output.parent.mkdir(parents=True,exist_ok=True);fields=['received_at_utc','event_time_ms','symbol','side','price','quantity','notional_usdt','signed_liquidation_notional','trade_time_ms','source']
 def on_message(ws,message):
  try:
   obj=json.loads(message);d=obj.get('data',{}).get('o',{});price=float(d.get('ap') or d.get('p') or 0);qty=float(d.get('q') or 0)
   row={'received_at_utc':datetime.now(timezone.utc).isoformat(),'event_time_ms':obj.get('data',{}).get('E'),'symbol':d.get('s'),'side':d.get('S'),'price':price,'quantity':qty,'notional_usdt':price*qty,'signed_liquidation_notional':(price*qty if d.get('S')=='BUY' else -price*qty if d.get('S')=='SELL' else 0),'trade_time_ms':d.get('T'),'source':'Binance USD-M forceOrder websocket'}
   need_header=(not a.output.exists()) or a.output.stat().st_size==0
   with gzip.open(a.output,'at',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=fields)
    if need_header:w.writeheader()
    w.writerow(row)
  except Exception: pass
 def on_error(ws,error): print('WebSocket error:',error)
 def on_close(ws,*args): print('Liquidation stream closed; reconnecting...')
 while True:
  ws=websocket.WebSocketApp(url,on_message=on_message,on_error=on_error,on_close=on_close)
  ws.run_forever(ping_interval=20,ping_timeout=10)
  time.sleep(3)
if __name__=='__main__':main()
