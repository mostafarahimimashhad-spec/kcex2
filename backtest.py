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

def diagnose_symbol(rows):
    """Explain whether zero trades came from missing history, daily regime, or breakout rules."""
    daily = aggregate_daily(rows)
    atr_values = atr(rows, 20)
    biases = daily_bias_series(daily, rows)
    counts = {
        "four_hour_rows": len(rows),
        "complete_daily_rows": len(daily),
        "daily_long_bias_bars": sum(x == 1 for x in biases),
        "daily_short_bias_bars": sum(x == -1 for x in biases),
        "daily_neutral_bias_bars": sum(x == 0 for x in biases),
        "long_donchian_breakouts": 0,
        "short_donchian_breakouts": 0,
        "eligible_long_signals": 0,
        "eligible_short_signals": 0,
    }
    if rows:
        counts["first_candle_time"] = int(rows[0]["time"])
        counts["last_candle_time"] = int(rows[-1]["time"])
    for i in range(220, len(rows) - 1):
        a = atr_values[i]
        if a is None or a <= 0:
            continue
        previous = rows[i - 20:i]
        if len(previous) != 20:
            continue
        upper = max(x["high"] for x in previous)
        lower = min(x["low"] for x in previous)
        r = rows[i]
        long_break = r["close"] > upper
        short_break = r["close"] < lower
        counts["long_donchian_breakouts"] += int(long_break)
        counts["short_donchian_breakouts"] += int(short_break)
        if biases[i] == 1 and long_break:
            counts["eligible_long_signals"] += 1
        elif biases[i] == -1 and short_break:
            counts["eligible_short_signals"] += 1
    if counts["complete_daily_rows"] < 200:
        counts["zero_trade_diagnosis"] = "fewer_than_200_complete_daily_candles_for_EMA200"
    elif counts["daily_long_bias_bars"] + counts["daily_short_bias_bars"] == 0:
        counts["zero_trade_diagnosis"] = "daily_EMA_regime_never_became_directional"
    elif counts["long_donchian_breakouts"] + counts["short_donchian_breakouts"] == 0:
        counts["zero_trade_diagnosis"] = "no_4h_Donchian20_breakouts_in_history"
    elif counts["eligible_long_signals"] + counts["eligible_short_signals"] == 0:
        counts["zero_trade_diagnosis"] = "breakouts_occurred_but_not_in_daily_trend_direction"
    else:
        counts["zero_trade_diagnosis"] = "signals_exist_check_entry_risk_filter_or_trade_execution"
    return counts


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
    diagnostics=[]
    end=int(time.time()); start=end-(a.days+240)*86400
    for n,item in enumerate(universe,1):
        sym=item["api_symbol"]
        try:
            rows=fetch_4h_history(client,sym,a.days+240)
            rows=[r for r in rows if r["time"]>=start]
            if len(rows)<6*210: print(f"[{n}/{len(universe)}] {sym}: insufficient history"); continue
            # Warm-up included, but trades counted only in requested evaluation window.
            diag=diagnose_symbol(rows)
            diag["symbol"]=sym
            diag["price_source"]=item.get("price_source", "unknown")
            diagnostics.append(diag)
            tr=run_symbol(sym,rows)
            cutoff=end-a.days*86400
            tr=[t for t in tr if t["entry_time"]>=cutoff]
            alltr.extend(tr)
            print(f"[{n}/{len(universe)}] {sym}: {len(tr)} trades | daily={diag['complete_daily_rows']} | long_bias={diag['daily_long_bias_bars']} | short_bias={diag['daily_short_bias_bars']} | Lbreak={diag['long_donchian_breakouts']} | Sbreak={diag['short_donchian_breakouts']} | diagnosis={diag['zero_trade_diagnosis']}")
        except Exception as e:
            diagnostics.append({"symbol":sym,"error":str(e)})
            print(f"[{n}/{len(universe)}] {sym}: ERROR {e}")
    report={"period_days":a.days,"symbols_requested":a.symbols,"symbols_scanned":len(universe),
            "strategy":"Daily EMA50/EMA200 regime + 4h Donchian20 breakout + 3xATR trailing stop",
            "fees_per_side":FEE_RATE,"slippage_per_side":SLIPPAGE_RATE,"risk_per_trade":RISK_PER_TRADE,
            "results":summarize(alltr),"diagnostics_by_symbol":diagnostics,
            "diagnostic_totals":{
                "four_hour_rows":sum(x.get("four_hour_rows",0) for x in diagnostics),
                "complete_daily_rows":sum(x.get("complete_daily_rows",0) for x in diagnostics),
                "daily_long_bias_bars":sum(x.get("daily_long_bias_bars",0) for x in diagnostics),
                "daily_short_bias_bars":sum(x.get("daily_short_bias_bars",0) for x in diagnostics),
                "long_donchian_breakouts":sum(x.get("long_donchian_breakouts",0) for x in diagnostics),
                "short_donchian_breakouts":sum(x.get("short_donchian_breakouts",0) for x in diagnostics),
                "eligible_long_signals":sum(x.get("eligible_long_signals",0) for x in diagnostics),
                "eligible_short_signals":sum(x.get("eligible_short_signals",0) for x in diagnostics),
            },
            "warning":"Trade-level statistics only. Cross-symbol overlapping positions, capital allocation, and portfolio equity curve are not simulated; 1% risk is a per-trade normalization, not an account-return forecast."}
    with open(os.path.join(a.output,f"report_{a.days}d.json"),"w") as f: json.dump(report,f,indent=2)
    with open(os.path.join(a.output,f"trades_{a.days}d.csv"),"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for t in alltr for k in t})); w.writeheader(); w.writerows(alltr)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
