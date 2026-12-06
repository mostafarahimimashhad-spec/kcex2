"""Research-only KCEX strategy comparison on 1h regime + 15m entries.

No orders are sent. Signals are formed from fully closed candles and entered at
next 15m open. Stops win when SL and TP occur in the same 15m candle.
"""
from __future__ import annotations
import argparse, bisect, csv, json, os, statistics, time
from datetime import datetime, timezone
from typing import Any

import config
from kcex_client import normalize_ticker
from backtest import ThrottledKcexClient

STEP15, STEP60 = 900, 3600
STRATEGIES = [
    "h1_trend_15m_cross", "ema_pullback", "donchian_breakout", "adx_trend_pullback",
    "daily_vwap_reclaim", "fib_confluence", "range_mean_reversion",
]


def ema(values: list[float], period: int) -> list[float]:
    if len(values) < period: return []
    a = 2.0 / (period + 1.0); cur = sum(values[:period]) / period
    out = [float("nan")] * (period - 1) + [cur]
    for x in values[period:]:
        cur = a * x + (1-a) * cur; out.append(cur)
    return out


def rsi(values: list[float], period: int = 14) -> float:
    if len(values) < period + 1: return 50.0
    diffs = [values[i]-values[i-1] for i in range(len(values)-period, len(values))]
    gains = sum(max(x,0) for x in diffs)/period
    losses = sum(max(-x,0) for x in diffs)/period
    return 100.0 if losses == 0 and gains else 50.0 if losses == 0 else 100-(100/(1+gains/losses))


def atr(candles: list[dict[str,float]], period: int = 14) -> float:
    if len(candles) < period+1: return 0.0
    trs=[]
    for i in range(len(candles)-period, len(candles)):
        c, p = candles[i], candles[i-1]
        trs.append(max(c['high']-c['low'], abs(c['high']-p['close']), abs(c['low']-p['close'])))
    return sum(trs)/len(trs)


_ADX_CACHE: dict[int, float] = {}
_TREND_CACHE: dict[int, tuple[int, float]] = {}
_H1_TAIL_CACHE: dict[int, list[dict[str,float]]] = {}

def adx_approx(candles: list[dict[str,float]], period: int=14) -> float:
    if len(candles)<2*period+2: return 0.0
    key=id(candles[-1])
    if key in _ADX_CACHE: return _ADX_CACHE[key]
    dx_values=[]
    # ADX approximation: average of the latest DX observations built from
    # rolling +DM/-DM/TR sums (Wilder-style directional movement inputs).
    for end in range(len(candles)-period, len(candles)):
        plus=minus=tr=0.0
        for i in range(end-period+1,end+1):
            c,p=candles[i],candles[i-1]
            up=c['high']-p['high']; dn=p['low']-c['low']
            plus += up if up>dn and up>0 else 0
            minus += dn if dn>up and dn>0 else 0
            tr += max(c['high']-c['low'],abs(c['high']-p['close']),abs(c['low']-p['close']))
        if tr>0:
            pdi,mdi=100*plus/tr,100*minus/tr
            dx_values.append(100*abs(pdi-mdi)/max(pdi+mdi,1e-9))
    value=sum(dx_values)/len(dx_values) if dx_values else 0.0
    _ADX_CACHE[key]=value
    return value


def vwap_day(candles: list[dict[str,float]], idx: int) -> float:
    day = int(candles[idx]['time']//86400)
    j=idx
    while j>0 and int(candles[j-1]['time']//86400)==day: j-=1
    pv=vol=0.0
    for c in candles[j:idx+1]:
        tp=(c['high']+c['low']+c['close'])/3
        v=max(c.get('volume',0.0),0.0); pv+=tp*v; vol+=v
    return pv/vol if vol>0 else candles[idx]['close']


def trend_state(h1: list[dict[str,float]]) -> tuple[int,float]:
    if not h1: return 0,0.0
    key=id(h1[-1])
    if key in _TREND_CACHE: return _TREND_CACHE[key]
    # Only the most recent 240 bars are needed for EMA200 and its slope.
    tail=h1[-600:]; closes=[c['close'] for c in tail]
    e50,e200=ema(closes,50),ema(closes,200)
    if not e200 or len(closes)<225: return 0,0.0
    slope=e200[-1]-e200[-25]
    direction=1 if closes[-1]>e200[-1] and e50[-1]>e200[-1] and slope>0 else -1 if closes[-1]<e200[-1] and e50[-1]<e200[-1] and slope<0 else 0
    mom=closes[-1]/closes[-25]-1 if len(closes)>=25 else 0.0
    _TREND_CACHE[key]=(direction,mom)
    return direction,mom


def make_signal(name: str, c15: list[dict[str,float]], c1h: list[dict[str,float]], idx: int, h1_count: int) -> int:
    """Return +1/-1/0. All slices end at the latest completed 15m bar."""
    if idx < 60 or h1_count<225: return 0
    w=c15[max(0,idx-60):idx+1]; last=w[-1]; prev=w[-2]
    closes=[x['close'] for x in w]; e20=ema(closes,20); e50=ema(closes,50)
    if not e20 or not e50: return 0
    a=atr(w,14)
    if a<=0: return 0
    # Cache the most recent fully closed H1 context. Four 15m bars share the
    # same hourly context, and the six strategy passes reuse the same cache.
    hkey=id(c1h[h1_count-1])
    h1=_H1_TAIL_CACHE.get(hkey)
    if h1 is None:
        h1=c1h[max(0,h1_count-600):h1_count]
        _H1_TAIL_CACHE[hkey]=h1
    if len(h1)<225: return 0
    td,mom=trend_state(h1); r=rsi(closes)
    if name=="h1_trend_15m_cross":
        mom_ok=(mom>0.015 if td==1 else mom<-0.015) if td else False
        cross=(closes[-2]<=e20[-2] and closes[-1]>e20[-1]) if td==1 else (closes[-2]>=e20[-2] and closes[-1]<e20[-1])
        return td if td and mom_ok and cross else 0
    # EMA pullback: 1h directional regime; 15m tests/reclaims EMA20.
    if name=="ema_pullback":
        touched=prev['low'] <= e20[-2]+0.25*a if td==1 else prev['high'] >= e20[-2]-0.25*a
        reclaim=last['close']>e20[-1] and last['close']>last['open'] if td==1 else last['close']<e20[-1] and last['close']<last['open']
        return td if td and touched and reclaim and (r>50 if td==1 else r<50) else 0
    # Donchian breakout on 15m, only in direction of 1h trend.
    if name=="donchian_breakout":
        prior=w[-21:-1]
        if len(prior)<20: return 0
        volbase=statistics.mean(x.get('volume',0) for x in w[-21:-1])
        vr=last.get('volume',0)/max(volbase,1e-9)
        if td==1 and last['close']>max(x['high'] for x in prior) and vr>=1.15: return 1
        if td==-1 and last['close']<min(x['low'] for x in prior) and vr>=1.15: return -1
        return 0
    # ADX trend strength plus EMA pullback.
    if name=="adx_trend_pullback":
        strength=adx_approx(h1)
        touched=prev['low']<=e20[-2]+0.2*a if td==1 else prev['high']>=e20[-2]-0.2*a
        reclaim=last['close']>e20[-1] and last['close']>last['open'] if td==1 else last['close']<e20[-1] and last['close']<last['open']
        return td if td and strength>=20 and touched and reclaim else 0
    # Daily VWAP reclaim, gated by 1h trend.
    if name=="daily_vwap_reclaim":
        v=vwap_day(c15,idx); vp=vwap_day(c15,idx-1)
        cross=prev['close']<=vp and last['close']>v if td==1 else prev['close']>=vp and last['close']<v
        return td if td and cross else 0
    # Fibonacci 50/61.8% retracement zone from prior 96 completed H1 bars.
    # Treated as an experimental confluence, never as a standalone claim.
    if name=="fib_confluence":
        hs=h1[-97:-1]
        if len(hs)<96 or td==0: return 0
        hi=max(x['high'] for x in hs); lo=min(x['low'] for x in hs); span=hi-lo
        if span<=0: return 0
        z1=hi-span*0.382 if td==1 else lo+span*0.382
        z2=hi-span*0.618 if td==1 else lo+span*0.618
        lowz,highz=sorted((z1,z2)); near=last['low']<=highz+0.15*a and last['high']>=lowz-0.15*a
        reject=last['close']>last['open'] and last['close']>lowz if td==1 else last['close']<last['open'] and last['close']<highz
        return td if near and reject else 0
    # Mean reversion only in non-trending/range-like hourly conditions.
    if name=="range_mean_reversion":
        if adx_approx(h1)>=18: return 0
        tail=closes[-20:]; mid=sum(tail)/20
        sd=(sum((x-mid)**2 for x in tail)/20)**0.5
        if sd<=0: return 0
        if last['close']<mid-2*sd and r<30: return 1
        if last['close']>mid+2*sd and r>70: return -1
        return 0
    return 0


def simulate(symbol: str, strategy: str, candles: list[dict[str,float]], h1: list[dict[str,float]], start_ts: int, end_ts: int, rr: float, fee_pct: float, slip_pct: float) -> list[dict[str,Any]]:
    out=[]; i=60
    times=[c['time'] for c in h1]
    while i < len(candles)-2:
        c=candles[i]
        if c['time']<start_ts or c['time']>=end_ts: i+=1; continue
        # Index H1 only through bars fully closed at the 15m close.
        hidx=bisect.bisect_right(times,c['time']+STEP15-STEP60)
        side=make_signal(strategy,candles,h1,i,hidx) if hidx else 0
        if not side: i+=1; continue
        entrybar=candles[i+1]
        if entrybar['time']>=end_ts: break
        entry=entrybar['open']
        a=atr(candles[max(0,i-30):i+1],14)
        if a<=0 or entry<=0: i+=1; continue
        stop_dist=1.5*a
        stop=entry-side*stop_dist; target=entry+side*rr*stop_dist
        # Entry at next candle open, then walk forward; conservative same-bar handling.
        exit_price=None; outcome='EXP'; exit_idx=min(len(candles)-1,i+1+96)
        for j in range(i+1,exit_idx+1):
            b=candles[j]
            sl_hit=(b['low']<=stop if side==1 else b['high']>=stop)
            tp_hit=(b['high']>=target if side==1 else b['low']<=target)
            if sl_hit: exit_price=stop; outcome='SL'; exit_idx=j; break
            if tp_hit: exit_price=target; outcome='TP'; exit_idx=j; break
        if exit_price is None: exit_price=candles[exit_idx]['close']
        gross=side*(exit_price-entry)/stop_dist
        # Round-trip taker fee + assumed slippage; no spread/funding available historically.
        cost_pct=2*fee_pct+slip_pct
        cost_r=cost_pct/max(stop_dist/entry*100,1e-9)
        net=gross-cost_r
        out.append({'symbol':symbol,'strategy':strategy,'side':'LONG' if side==1 else 'SHORT','entry_time':int(entrybar['time']),'exit_time':int(candles[exit_idx]['time']),'entry':entry,'exit':exit_price,'outcome':outcome,'gross_r':gross,'cost_r':cost_r,'net_r':net})
        i=exit_idx+1
    return out


def stats(trades: list[dict[str,Any]]) -> dict[str,Any]:
    trades=sorted(trades,key=lambda t:t['entry_time'])
    vals=[x['net_r'] for x in trades]; wins=[x for x in vals if x>0]; losses=[x for x in vals if x<0]
    eq=peak=dd=0.0
    for x in vals:
        eq+=x; peak=max(peak,eq); dd=max(dd,peak-eq)
    return {'trades':len(vals),'win_pct':100*sum(x>0 for x in vals)/len(vals) if vals else 0,
            'avg_r':statistics.mean(vals) if vals else 0,'total_r':sum(vals),
            'pf':sum(wins)/abs(sum(losses)) if losses and sum(losses)!=0 else (999.0 if wins else 0),
            'max_dd_r':dd,'tp':sum(t['outcome']=='TP' for t in trades),'sl':sum(t['outcome']=='SL' for t in trades),'expired':sum(t['outcome']=='EXP' for t in trades)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--start',default='2024-07-01',help='UTC inclusive YYYY-MM-DD')
    ap.add_argument('--end',default='2025-01-01',help='UTC exclusive YYYY-MM-DD')
    ap.add_argument('--symbols',type=int,default=40)
    ap.add_argument('--rr',type=float,default=1.5)
    ap.add_argument('--fee-pct',type=float,default=config.TAKER_FEE_PCT)
    ap.add_argument('--slippage-pct',type=float,default=config.ASSUMED_SLIPPAGE_PCT)
    ap.add_argument('--out',default='research_out')
    args=ap.parse_args()
    start=int(datetime.strptime(args.start,'%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())
    end=int(datetime.strptime(args.end,'%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())
    if end<=start: raise SystemExit('end must be after start')
    warm=start-35*86400
    data_end=end+25*3600  # allow trades opened near period end a full 24h exit window
    client=ThrottledKcexClient()
    contracts,_=__import__('bot').eligible_contracts(client.get_contracts())
    tickers={}
    for raw in client.get_tickers():
        n=normalize_ticker(raw)
        if n: tickers[n['symbol']]=n
    ranked=sorted((s for s in contracts if s in tickers and (tickers[s].get('turnover_usdt') or 0)>=config.MIN_24H_TURNOVER_USDT),key=lambda s:tickers[s]['turnover_usdt'],reverse=True)
    selected=ranked[:args.symbols]
    os.makedirs(args.out,exist_ok=True)
    all_trades=[]; coverage=[]
    for n,symbol in enumerate(selected,1):
        api_symbol=str(contracts[symbol]['_api_symbol'])
        try:
            # 15m history drives entries/exits; 1h history supplies regime filter.
            c15=client.get_klines_range(api_symbol,'Min15',warm,data_end,chunk=400)
            c1h=client.get_klines_range(api_symbol,'Min60',warm,data_end,chunk=400)
            if len(c15)<500 or len(c1h)<210:
                print(f'SKIP {symbol}: insufficient history 15m={len(c15)} 1h={len(c1h)}'); continue
            coverage.append(symbol)
            _TREND_CACHE.clear(); _ADX_CACHE.clear(); _H1_TAIL_CACHE.clear()
            for strategy in STRATEGIES:
                trades=simulate(symbol,strategy,c15,c1h,start,end,args.rr,args.fee_pct,args.slippage_pct)
                all_trades.extend(trades)
            print(f'[{n}/{len(selected)}] {symbol}: 15m={len(c15)} 1h={len(c1h)}')
            time.sleep(0.25)
        except Exception as exc:
            print(f'FAILED {symbol}: {type(exc).__name__}: {exc}')
    fields=['symbol','strategy','side','entry_time','exit_time','entry','exit','outcome','gross_r','cost_r','net_r']
    with open(os.path.join(args.out,'trades.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(all_trades)
    report={'start_utc':args.start,'end_utc_exclusive':args.end,'requested_symbols':args.symbols,'symbols_with_data':coverage,
            'timeframes':'1h regime + 15m signal/entry/exit','rr':args.rr,'fee_pct_each_side':args.fee_pct,'slippage_pct_round_trip':args.slippage_pct,
            'strategies':{s:stats([t for t in all_trades if t['strategy']==s]) for s in STRATEGIES},
            'split':{}}
    # Chronological 60/40 split, parameters frozen (not optimized on the holdout).
    cut=start+int((end-start)*0.60)
    for label,lo,hi in [('first_60pct',start,cut),('last_40pct_holdout',cut,end)]:
        if label=='first_60pct':
            # Exclude trades whose outcome would cross into the holdout window.
            report['split'][label]={s:stats([t for t in all_trades if t['strategy']==s and lo<=t['entry_time']<hi and t['exit_time']<hi]) for s in STRATEGIES}
        else:
            report['split'][label]={s:stats([t for t in all_trades if t['strategy']==s and lo<=t['entry_time']<hi]) for s in STRATEGIES}
    with open(os.path.join(args.out,'report.json'),'w',encoding='utf-8') as f: json.dump(report,f,ensure_ascii=False,indent=2)
    with open(os.path.join(args.out,'SUMMARY.txt'),'w',encoding='utf-8') as f:
        f.write(f"KCEX strategy lab | {args.start} to {args.end} UTC (end exclusive)\n")
        f.write(f"symbols with data: {len(coverage)}/{len(selected)} | 1h regime + 15m entry/exit | RR 1:{args.rr}\n")
        f.write("IMPORTANT: today's top-turnover universe; no historical universe, spread, funding or orderbook.\n")
        f.write('Signals use closed bars and next 15m open; same-bar SL/TP assumes SL.\n\n')
        for s in STRATEGIES:
            x=report['strategies'][s]; y=report['split']['last_40pct_holdout'][s]
            f.write(f"{s}: n={x['trades']} win={x['win_pct']:.1f}% avg={x['avg_r']:+.3f}R total={x['total_r']:+.1f}R PF={x['pf']:.2f} DD={x['max_dd_r']:.1f}R | holdout n={y['trades']} avg={y['avg_r']:+.3f}R total={y['total_r']:+.1f}R PF={y['pf']:.2f}\n")
    print(open(os.path.join(args.out,'SUMMARY.txt'),encoding='utf-8').read())

if __name__=='__main__': main()
