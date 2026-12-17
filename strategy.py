"""Daily trend regime + 4h Donchian breakout and ATR trailing stop."""
from __future__ import annotations
from bisect import bisect_right

def ema(values, period):
    out=[None]*len(values)
    if len(values)<period: return out
    alpha=2/(period+1)
    out[period-1]=sum(values[:period])/period
    for i in range(period,len(values)):
        out[i]=alpha*values[i]+(1-alpha)*out[i-1]
    return out

def atr(rows, period=20):
    tr=[]
    for i,r in enumerate(rows):
        if i==0: tr.append(r["high"]-r["low"])
        else:
            p=rows[i-1]["close"]
            tr.append(max(r["high"]-r["low"],abs(r["high"]-p),abs(r["low"]-p)))
    return ema(tr,period)

def aggregate_daily(rows4h):
    buckets={}
    for r in rows4h:
        day=int(r["time"]//86400)*86400
        buckets.setdefault(day,[]).append(r)
    out=[]
    for t,rs in sorted(buckets.items()):
        rs=sorted(rs,key=lambda x:x["time"])
        if len(rs)!=6: continue
        out.append({"time":t,"open":rs[0]["open"],"high":max(x["high"] for x in rs),
                    "low":min(x["low"] for x in rs),"close":rs[-1]["close"],
                    "volume":sum(x["volume"] for x in rs)})
    return out

def daily_bias(daily_rows, at_time):
    eligible=[r for r in daily_rows if r["time"]+86400<=at_time]
    closes=[r["close"] for r in eligible]
    e50,e200=ema(closes,50),ema(closes,200)
    if not closes or e200[-1] is None: return 0
    if closes[-1]>e200[-1] and e50[-1]>e200[-1]: return 1
    if closes[-1]<e200[-1] and e50[-1]<e200[-1]: return -1
    return 0

def daily_bias_series(daily_rows, rows4h):
    closes=[r["close"] for r in daily_rows]
    e50,e200=ema(closes,50),ema(closes,200)
    d_times=[r["time"] for r in daily_rows]
    out=[]
    for r in rows4h:
        j=bisect_right(d_times,r["time"]-86400)-1
        if j<0 or e200[j] is None:
            out.append(0)
        elif closes[j]>e200[j] and e50[j]>e200[j]:
            out.append(1)
        elif closes[j]<e200[j] and e50[j]<e200[j]:
            out.append(-1)
        else:
            out.append(0)
    return out

def signal_at(rows4h, daily_rows, i, channel=20, atr_period=20, atr_mult=3.0,
              atr_value=None, bias=None):
    """Signal on closed 4h candle i; entry is next candle open."""
    if i<max(channel,atr_period)+1: return None
    r=rows4h[i]
    bias=daily_bias(daily_rows,r["time"]) if bias is None else bias
    if not bias: return None
    a=atr(rows4h[:i+1],atr_period)[-1] if atr_value is None else atr_value
    if not a or a<=0: return None
    prev=rows4h[i-channel:i]
    upper=max(x["high"] for x in prev)
    lower=min(x["low"] for x in prev)
    if bias==1 and r["close"]>upper:
        return {"side":"LONG","signal_time":r["time"],"entry_ref":r["close"],
                "stop":r["close"]-atr_mult*a,"atr":a,"channel":upper}
    if bias==-1 and r["close"]<lower:
        return {"side":"SHORT","signal_time":r["time"],"entry_ref":r["close"],
                "stop":r["close"]+atr_mult*a,"atr":a,"channel":lower}
    return None

def update_trailing_stop(side,current_stop,highest_close,lowest_close,atr_value,mult=3.0):
    if side=="LONG": return max(current_stop,highest_close-mult*atr_value)
    return min(current_stop,lowest_close+mult*atr_value)
