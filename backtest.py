"""One-year, same-signal backtest with next-open entries, fees and slippage."""
import argparse, csv, json, math, os, statistics, time
from datetime import datetime, timezone
from kcex_client import KCEXClient
from market_data import fetch_universe, fetch_4h_history
from strategy import aggregate_daily, signal_at, atr, daily_bias_series
from config import FEE_RATE, SLIPPAGE_RATE, INITIAL_EQUITY, MAX_SYMBOLS, MIN_24H_TURNOVER_USDT, RISK_PER_TRADE

def run_symbol(symbol, rows, fee=FEE_RATE, slip=SLIPPAGE_RATE, risk=RISK_PER_TRADE):
    daily=aggregate_daily(rows)
    atr_values=atr(rows,20)
    biases=daily_bias_series(daily,rows)
    trades=[]; pos=None
    for i in range(220, len(rows)-1):
        r=rows[i]; nxt=rows[i+1]
        av=atr_values[i]
        if av is None: continue
        if pos:
            # Update chandelier stop using completed candle data; stop applies from next bar.
            # Test the stop that was already active before this candle.
            if pos["side"]=="LONG":
                hit=r["low"]<=pos["stop"]
            else:
                hit=r["high"]>=pos["stop"]
            if hit:
                exit_px=pos["stop"]*(1-slip if pos["side"]=="LONG" else 1+slip)
                gross=(exit_px-pos["entry"])/pos["entry"] if pos["side"]=="LONG" else (pos["entry"]-exit_px)/pos["entry"]
                net=gross-2*fee
                trades.append({"symbol":symbol,"side":pos["side"],"entry_time":pos["time"],
                               "exit_time":r["time"],"entry":pos["entry"],"exit":exit_px,
                               "net_return":net,"r_multiple":net/pos["risk_pct"] if pos["risk_pct"] else 0})
                pos=None
            else:
                # A stop tightened using this candle's close becomes active next candle.
                if pos["side"]=="LONG":
                    pos["peak"]=max(pos["peak"],r["close"])
                    pos["stop"]=max(pos["stop"],pos["peak"]-3*av)
                else:
                    pos["trough"]=min(pos["trough"],r["close"])
                    pos["stop"]=min(pos["stop"],pos["trough"]+3*av)
        if pos is None:
            sig=signal_at(rows,daily,i,atr_value=av,bias=biases[i])
            if sig:
                entry=nxt["open"]*(1+slip if sig["side"]=="LONG" else 1-slip)
                stop=sig["stop"]
                risk_pct=abs(entry-stop)/entry
                if 0.001<risk_pct<0.08:
                    pos={"side":sig["side"],"entry":entry,"stop":stop,"time":nxt["time"],
                         "peak":entry,"trough":entry,"risk_pct":risk_pct}
    if pos:
        r=rows[-1]; exit_px=r["close"]*(1-slip if pos["side"]=="LONG" else 1+slip)
        gross=(exit_px-pos["entry"])/pos["entry"] if pos["side"]=="LONG" else (pos["entry"]-exit_px)/pos["entry"]
        net=gross-2*fee
        trades.append({"symbol":symbol,"side":pos["side"],"entry_time":pos["time"],"exit_time":r["time"],
                       "entry":pos["entry"],"exit":exit_px,"net_return":net,
                       "r_multiple":net/pos["risk_pct"] if pos["risk_pct"] else 0,"open_at_end":True})
    return trades

def summarize(trades):
    if not trades:
        return {"trades":0,"win_rate_pct":0,"profit_factor":0,"total_R":0,"average_R":0}
    ordered=sorted(trades,key=lambda t:t["entry_time"])
    rs=[t["r_multiple"] for t in ordered]
    wins=sum(x for x in rs if x>0); losses=-sum(x for x in rs if x<0)
    return {"trades":len(rs),
            "win_rate_pct":round(sum(x>0 for x in rs)/len(rs)*100,2),
            "profit_factor":round(wins/losses,3) if losses else None,
            "total_R":round(sum(rs),2),
            "average_R":round(statistics.mean(rs),3),
            "estimated_sum_of_trade_returns_at_1pct_risk_pct":round(sum(rs)*RISK_PER_TRADE*100,2)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--days",type=int,default=365)
    ap.add_argument("--symbols",type=int,default=MAX_SYMBOLS)
    ap.add_argument("--min-turnover",type=float,default=MIN_24H_TURNOVER_USDT)
    ap.add_argument("--output",default="reports")
    a=ap.parse_args()
    os.makedirs(a.output,exist_ok=True)
    client=KCEXClient(); universe=fetch_universe(client,a.symbols,a.min_turnover)
    alltr=[]
    end=int(time.time()); start=end-(a.days+240)*86400
    for n,item in enumerate(universe,1):
        sym=item["api_symbol"]
        try:
            rows=fetch_4h_history(client,sym,a.days+240)
            rows=[r for r in rows if r["time"]>=start]
            if len(rows)<6*210: print(f"[{n}/{len(universe)}] {sym}: insufficient history"); continue
            # Warm-up included, but trades counted only in requested evaluation window.
            tr=run_symbol(sym,rows)
            cutoff=end-a.days*86400
            tr=[t for t in tr if t["entry_time"]>=cutoff]
            alltr.extend(tr)
            print(f"[{n}/{len(universe)}] {sym}: {len(tr)} trades")
        except Exception as e: print(f"[{n}/{len(universe)}] {sym}: ERROR {e}")
    report={"period_days":a.days,"symbols_requested":a.symbols,"symbols_scanned":len(universe),
            "strategy":"Daily EMA50/EMA200 regime + 4h Donchian20 breakout + 3xATR trailing stop",
            "fees_per_side":FEE_RATE,"slippage_per_side":SLIPPAGE_RATE,"risk_per_trade":RISK_PER_TRADE,
            "results":summarize(alltr),"warning":"Trade-level statistics only. Cross-symbol overlapping positions, capital allocation, and portfolio equity curve are not simulated; 1% risk is a per-trade normalization, not an account-return forecast."}
    with open(os.path.join(a.output,f"report_{a.days}d.json"),"w") as f: json.dump(report,f,indent=2)
    with open(os.path.join(a.output,f"trades_{a.days}d.csv"),"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for t in alltr for k in t})); w.writeheader(); w.writerows(alltr)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
