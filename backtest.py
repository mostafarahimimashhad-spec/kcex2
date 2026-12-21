import argparse, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from mexc_data import download_symbol, MEXCError

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

def zscore(s, window=42, minp=18):
    m = s.rolling(window, min_periods=minp).mean()
    sd = s.rolling(window, min_periods=minp).std(ddof=0).replace(0, np.nan)
    return (s-m)/sd

def build_panel(raw):
    parts=[]
    for sym, g in raw.groupby("symbol"):
        g=g.sort_values("time").copy()
        g["ret_6"] = g["f_close"].pct_change(6)
        g["basis_z"] = zscore(g["basis_bps"], 42, 18)
        # Funding is a settlement rate, not a per-candle rate. Smooth recent known observations.
        g["funding_3"] = g["funding_rate"].rolling(3, min_periods=1).mean()
        g["funding_z"] = zscore(g["funding_3"], 30, 12)
        g["rs_raw"] = g["ret_6"]
        parts.append(g)
    p=pd.concat(parts, ignore_index=True)
    if "funding_event_rate" not in p.columns:
        p["funding_event_rate"] = 0.0
    # Cross-sectional ranks are calculated only within the same timestamp.
    p["basis_rank"] = p.groupby("time")["basis_z"].rank(pct=True)
    p["funding_rank"] = p.groupby("time")["funding_z"].rank(pct=True)
    p["rs_rank"] = p.groupby("time")["rs_raw"].rank(pct=True)
    # Scores oriented so high = long preference, low = short preference.
    p["score_basis"] = -p["basis_z"]
    p["score_funding"] = -p["funding_z"]
    p["score_rs_basis"] = (p["rs_rank"]-0.5) - 0.50*(p["basis_rank"]-0.5)*2
    p["score_combo"] = (
        0.40 * p.groupby("time")["score_basis"].transform(lambda x: x.rank(pct=True)-0.5) * 2
        + 0.30 * p.groupby("time")["score_funding"].transform(lambda x: x.rank(pct=True)-0.5) * 2
        + 0.30 * (p["rs_rank"]-0.5) * 2
    )
    return p

def make_signals(panel, min_cross=8, frac=.20):
    p=panel.copy()
    p["signal"] = 0
    p["strategy"] = ""
    frames=[]
    for strat, score in [
        ("basis_mean_reversion","score_basis"),
        ("funding_contrarian","score_funding"),
        ("relative_strength_plus_basis","score_rs_basis"),
        ("basis_funding_relative_strength","score_combo")
    ]:
        q=p[["time","symbol","f_open","f_close","funding_rate","funding_event_rate",score]].copy()
        q=q.rename(columns={score:"score"})
        q["strategy"]=strat
        q["signal"]=0
        for t, idx in q.groupby("time").groups.items():
            x=q.loc[idx]
            x=x.dropna(subset=["score"])
            if len(x)<min_cross: continue
            n=max(1,int(math.floor(len(x)*frac)))
            order=x.sort_values("score")
            q.loc[order.head(n).index,"signal"]=-1
            q.loc[order.tail(n).index,"signal"]=1
        frames.append(q)
    return pd.concat(frames,ignore_index=True)

def run_one_strategy(sig, raw_panel, holding_bars=6, fee_side_bps=0.0, slip_side_bps=0.0, start_equity=10000):
    # One active position per symbol; signals while in a trade are ignored.
    # Entry is next candle OPEN; exit is CLOSE after holding_bars complete candles.
    trades=[]
    for symbol, g in sig.groupby("symbol"):
        g=g.sort_values("time").reset_index(drop=True)
        active_until=-1
        for i,row in g.iterrows():
            if i <= active_until or int(row.signal)==0: continue
            entry_i=i+1
            exit_i=i+holding_bars
            if exit_i>=len(g) or entry_i>=len(g): continue
            entry=g.iloc[entry_i]; exitrow=g.iloc[exit_i]
            if pd.isna(entry.f_open) or pd.isna(exitrow.f_close) or entry.f_open<=0: continue
            side=int(row.signal)
            gross=(float(exitrow.f_close)/float(entry.f_open)-1.0)*side
            # Funding cashflow during holding period; rate paid by longs when positive.
            # Charge funding only on actual settlement events, never on each forward-filled bar.
            rates=g.loc[entry_i:exit_i,"funding_event_rate"].fillna(0.0).astype(float)
            funding_pnl=float((-side*rates).sum())
            costs=2.0*(fee_side_bps+slip_side_bps)/10000.0
            net=gross+funding_pnl-costs
            trades.append({
                "strategy":row.strategy,"symbol":symbol,"side":"LONG" if side>0 else "SHORT",
                "signal_time":row.time,"entry_time":entry.time,"exit_time":exitrow.time,
                "entry_price":float(entry.f_open),"exit_price":float(exitrow.f_close),
                "gross_return_pct":gross*100,"funding_pnl_pct":funding_pnl*100,
                "cost_pct":costs*100,"net_return_pct":net*100,
                "holding_bars":holding_bars
            })
            active_until=exit_i
    return pd.DataFrame(trades)

def metrics(trades, strategy, start_equity=10000):
    t=trades[trades.strategy==strategy].copy()
    if t.empty:
        return {"strategy":strategy,"trades":0,"win_rate_pct":0,"avg_net_pct":0,"median_net_pct":0,
                "profit_factor":0,"total_return_pct":0,"max_drawdown_pct":0,"best_trade_pct":0,
                "worst_trade_pct":0,"long_trades":0,"short_trades":0}
    r=t.net_return_pct.astype(float)/100
    wins=r[r>0].sum(); losses=-r[r<0].sum()
    # Trade-sequence compounding is diagnostic only; it is not portfolio return
    # because trades on different symbols may overlap in calendar time.
    seq_eq=(1+r).cumprod()
    return {"strategy":strategy,"trades":len(t),"win_rate_pct":round((r>0).mean()*100,3),
            "avg_net_pct":round(r.mean()*100,5),"median_net_pct":round(r.median()*100,5),
            "profit_factor":round(wins/losses,4) if losses>0 else float("inf"),
            "trade_sequence_compounded_pct":round((seq_eq.iloc[-1]-1)*100,3),
            "max_drawdown_pct":None,
            "best_trade_pct":round(r.max()*100,3),"worst_trade_pct":round(r.min()*100,3),
            "long_trades":int((t.side=="LONG").sum()),"short_trades":int((t.side=="SHORT").sum())}

def portfolio_curve(trades, symbols, start_equity=10000):
    # Event-time portfolio: equal fixed capital slice per configured symbol; no leverage.
    # Position return is realized at exit; this conservative cash accounting keeps simultaneous
    # positions from being incorrectly compounded as if sequential.
    if trades.empty:
        return pd.DataFrame(columns=["time","equity","return_pct","active_trades"])
    all_times=sorted(set(pd.to_datetime(trades.entry_time,utc=True))|set(pd.to_datetime(trades.exit_time,utc=True)))
    equity=float(start_equity); out=[]
    for tm in all_times:
        done=trades[pd.to_datetime(trades.exit_time,utc=True)==tm]
        # each symbol receives 1/N fixed notional; multiple same-time exits aggregate
        pnl=0.0
        for _,r in done.iterrows():
            pnl += (float(r.net_return_pct)/100.0) / max(1,len(symbols))
        equity *= (1.0+pnl)
        active=int(((pd.to_datetime(trades.entry_time,utc=True)<=tm)&(pd.to_datetime(trades.exit_time,utc=True)>tm)).sum())
        out.append({"time":tm,"equity":equity,"return_pct":pnl*100,"active_trades":active})
    return pd.DataFrame(out)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="config.json")
    ap.add_argument("--days",type=int,default=None)
    args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    days=args.days or int(cfg["days"])
    symbols=cfg["symbols"][:int(cfg.get("max_symbols",len(cfg["symbols"]))) ]
    now=pd.Timestamp.now(tz="UTC").floor("4h")
    start=now-pd.Timedelta(days=days+int(cfg.get("warmup_bars",180))*4/24)
    start_ms=int(start.timestamp()*1000); end_ms=int(now.timestamp()*1000)
    OUT.mkdir(exist_ok=True)
    (OUT/"logs").mkdir(exist_ok=True)
    downloaded=[]; errors=[]
    for n,symbol in enumerate(symbols,1):
        try:
            print(f"[{n}/{len(symbols)}] Download {symbol}",flush=True)
            d=download_symbol(symbol,start_ms,end_ms,cfg.get("interval","Hour4"))
            downloaded.append(d)
            d.to_csv(OUT/f"data_{symbol.replace('_','-')}.csv",index=False)
            print(f"  OK {len(d)} rows {d.time.min()} -> {d.time.max()}",flush=True)
        except Exception as e:
            errors.append({"symbol":symbol,"error":str(e)})
            print(f"  ERROR {symbol}: {e}",flush=True)
        time.sleep(float(cfg.get("request_pause_seconds",0.12)))
    if not downloaded:
        raise SystemExit("No symbol data downloaded. See data_errors.csv.")
    raw=pd.concat(downloaded,ignore_index=True)
    raw=raw.sort_values(["symbol","time"])
    panel=build_panel(raw)
    panel.to_csv(OUT/"feature_panel.csv.gz",index=False,compression="gzip")
    # Warm-up bars build rolling features only; they are excluded from scored trades.
    scored_start = now - pd.Timedelta(days=days)
    scored_panel = panel[panel.time >= scored_start].copy()
    signals=make_signals(scored_panel,int(cfg.get("min_cross_section",8)),float(cfg.get("top_bottom_fraction",.20)))
    all_trades=[]
    for strat,g in signals.groupby("strategy"):
        tr=run_one_strategy(g,panel,int(cfg["holding_bars"]),
                            float(cfg.get("fee_bps_per_side",0)),
                            float(cfg.get("slippage_bps_per_side",0)),
                            float(cfg.get("starting_equity",10000)))
        if not tr.empty: all_trades.append(tr)
    trades=pd.concat(all_trades,ignore_index=True) if all_trades else pd.DataFrame()
    if not trades.empty:
        trades.to_csv(OUT/"trades.csv",index=False)
    strategies=["basis_mean_reversion","funding_contrarian","relative_strength_plus_basis","basis_funding_relative_strength"]
    summary=[]
    for strat in strategies:
        summary.append(metrics(trades,strat,float(cfg.get("starting_equity",10000))))
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    # Cost sensitivity: identical entries/exits, add 8 bps round trip by default.
    if not trades.empty:
        sens=trades.copy()
        extra=float(cfg.get("sensitivity_cost_bps_round_trip",8.0))/10000
        sens["net_return_pct"] -= extra*100
        sens_rows=[metrics(sens,s,float(cfg.get("starting_equity",10000))) for s in strategies]
        pd.DataFrame(sens_rows).to_csv(OUT/"summary_with_8bps_roundtrip.csv",index=False)
        curves=[]
        for strat in strategies:
            c=portfolio_curve(trades[trades.strategy==strat],symbols,float(cfg.get("starting_equity",10000)))
            if not c.empty:
                c.insert(0,"strategy",strat); curves.append(c)
        if curves:
            curve_df=pd.concat(curves,ignore_index=True)
            curve_df.to_csv(OUT/"portfolio_equity.csv",index=False)
            port_rows=[]
            for strat, c in curve_df.groupby("strategy"):
                c=c.sort_values("time")
                peak=c.equity.cummax()
                dd=(c.equity/peak-1.0)*100
                port_rows.append({"strategy":strat,
                                  "portfolio_return_pct":round((c.equity.iloc[-1]/float(cfg.get("starting_equity",10000))-1)*100,3),
                                  "portfolio_max_drawdown_pct":round(dd.min(),3),
                                  "final_equity":round(float(c.equity.iloc[-1]),2),
                                  "active_exit_events":len(c)})
            pd.DataFrame(port_rows).to_csv(OUT/"portfolio_summary.csv",index=False)
        # Chronological 60/20/20 split on signal timestamps. Trades crossing a split
        # boundary are purged rather than assigned to either side.
        t=trades.copy()
        t["signal_time"]=pd.to_datetime(t.signal_time,utc=True)
        t["exit_time"]=pd.to_datetime(t.exit_time,utc=True)
        timeline=pd.Series(pd.to_datetime(scored_panel.time,utc=True).drop_duplicates().sort_values())
        cut1=timeline.quantile(.60); cut2=timeline.quantile(.80)
        splits=[]
        split_masks=[
            ("train",(t.signal_time<=cut1)&(t.exit_time<=cut1)),
            ("validation",(t.signal_time>cut1)&(t.signal_time<=cut2)&(t.exit_time<=cut2)),
            ("test",t.signal_time>cut2)
        ]
        for name,mask in split_masks:
            for strat in strategies:
                x=t[mask]
                splits.append({"split":name,**metrics(x,strat)})
        pd.DataFrame(splits).to_csv(OUT/"time_split_metrics.csv",index=False)
        # Month-by-month robustness.
        t["month"]=t.exit_time.dt.strftime("%Y-%m")
        monthly=[]
        for (strat,month),x in t.groupby(["strategy","month"]):
            m=metrics(x,strat); monthly.append({"strategy":strat,"month":month,"trades":m["trades"],
                                                "win_rate_pct":m["win_rate_pct"],"avg_net_pct":m["avg_net_pct"],
                                                "profit_factor":m["profit_factor"]})
        pd.DataFrame(monthly).to_csv(OUT/"monthly_metrics.csv",index=False)
    pd.DataFrame(errors).to_csv(OUT/"data_errors.csv",index=False)
    coverage=raw.groupby("symbol").agg(rows=("time","count"),first=("time","min"),last=("time","max")).reset_index()
    coverage.to_csv(OUT/"data_coverage.csv",index=False)
    report=[
      "# گزارش بک‌تست چهار ایده مشتقه MEXC",
      "",
      f"- بازه درخواستی: {days} روز؛ تایم‌فریم: 4h؛ نمادهای پیکربندی‌شده: {len(symbols)}",
      f"- نمادهای دریافت‌شده: {raw.symbol.nunique()} از {len(symbols)}",
      f"- تعداد کندل‌های ترکیبی spot/futures: {len(raw)}",
      f"- دوره نگهداری: {cfg['holding_bars']} کندل (24 ساعت در تایم‌فریم 4h)",
      f"- کارمزد و لغزش در نتیجه اصلی: {cfg.get('fee_bps_per_side',0)} bps هر سمت؛ سناریوی حساسیت: {cfg.get('sensitivity_cost_bps_round_trip',8)} bps رفت‌وبرگشت",
      "- ورود در Open کندل بعد از سیگنال؛ خروج در Close کندل ششم؛ یک پوزیشن فعال برای هر نماد در هر استراتژی.",
      "- Funding با داده تسویه تاریخی و با تأخیر محافظه‌کارانه وارد شده تا نرخ تسویه هم‌زمان به‌عنوان داده از پیش معلوم مصرف نشود.",
      "- چهار استراتژی به‌صورت جداگانه تست شده‌اند؛ استراتژی زنده تغییر نمی‌کند.",
      "",
      "## خلاصه",
      "",
      pd.DataFrame(summary).to_markdown(index=False) if summary else "No results",
      "",
      "## فایل‌های اصلی",
      "- `summary.csv`: آمار معامله‌ای اصلی بدون کارمزد (طبق تنظیم پیش‌فرض)",
      "- `portfolio_summary.csv`: بازده و افت سرمایه پرتفوی با وزن ثابت 1/تعداد نمادها",
      "- `summary_with_8bps_roundtrip.csv`: حساسیت معامله‌ای به هزینه",
      "- `trades.csv`: تمام معاملات و جزئیات ورود/خروج",
      "- `time_split_metrics.csv`: تقسیم زمانی 60/20/20",
      "- `monthly_metrics.csv`: پایداری ماهانه",
      "- `feature_panel.csv.gz`: ویژگی‌های قابل ممیزی",
      "- `data_coverage.csv` و `data_errors.csv`: کیفیت داده",
      "",
      "## محدودیت‌ها",
      "- نمادها ثابت و از پیش تعیین شده‌اند؛ سوگیری بقا/لیست‌شدن ممکن است وجود داشته باشد.",
      "- نرخ Funding فقط در نقاط تسویه تاریخی در دسترس است؛ داده بین تسویه‌ها به‌صورت آخرین نرخ معلوم نگه داشته شده.",
      "- این بک‌تست شبیه‌سازی تحقیقاتی است، نه تضمین اجرای واقعی؛ spread، market impact و محدودیت نقدشوندگی کامل مدل نشده‌اند.",
      "- نتیجه مثبت در Test باید با آزمون دوره دیگر و universe دیگر تکرار شود."
    ]
    (OUT/"REPORT_FA.md").write_text("\n".join(report),encoding="utf-8")
    meta={"as_of_utc":str(now),"start_utc":str(start),"days":days,"symbols_requested":symbols,
          "symbols_downloaded":sorted(raw.symbol.unique().tolist()),"rows":len(raw),
          "errors":errors,"config":cfg}
    (OUT/"run_meta.json").write_text(json.dumps(meta,indent=2,default=str),encoding="utf-8")
    print("\nSUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nOutputs: {OUT}")

if __name__=="__main__":
    main()
